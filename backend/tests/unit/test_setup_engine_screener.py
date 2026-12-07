"""Tests for SetupEngineScanner — the runtime entrypoint for the Setup Engine pipeline.

Covers:
- Registration in screener_registry
- Data requirements declaration
- Insufficient data paths (short bars, policy rejection)
- Full pipeline scan with synthetic data
- Error handling
- Rating calculation thresholds
- Weekly OHLCV propagation to detectors
- Scanner-level timing observability (SE-E9)
- Per-detector elapsed_ms in DetectorExecutionTrace (SE-E9)
"""

from __future__ import annotations

import logging
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from app.analysis.patterns import normalization
from app.analysis.patterns.aggregator import DetectorExecutionTrace
from app.analysis.patterns.models import validate_setup_engine_payload
from app.scanners.base_screener import DataRequirements, ScreenerResult, StockData
from app.scanners.screener_registry import screener_registry
from app.scanners.setup_engine_screener import (
    SetupEngineScanner,
    _count_current_week_sessions,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_price_data(num_days: int, start_price: float = 50.0) -> pd.DataFrame:
    """Generate synthetic OHLCV data with a mild uptrend."""
    dates = pd.bdate_range(end=pd.Timestamp("2025-12-19"), periods=num_days)
    np.random.seed(42)
    close = start_price + np.cumsum(np.random.randn(num_days) * 0.5 + 0.05)
    close = np.maximum(close, 1.0)  # keep prices positive
    return pd.DataFrame(
        {
            "Open": close * (1 - np.random.uniform(0, 0.02, num_days)),
            "High": close * (1 + np.random.uniform(0, 0.03, num_days)),
            "Low": close * (1 - np.random.uniform(0, 0.03, num_days)),
            "Close": close,
            "Volume": np.random.randint(100_000, 5_000_000, size=num_days).astype(float),
        },
        index=dates,
    )


def _make_stock_data(
    symbol: str = "TEST",
    num_days: int = 350,
    with_benchmark: bool = True,
) -> StockData:
    """Build a StockData object with synthetic price and benchmark data."""
    price_data = _make_price_data(num_days)
    benchmark_data = _make_price_data(num_days, start_price=400.0) if with_benchmark else pd.DataFrame()
    return StockData(
        symbol=symbol,
        price_data=price_data,
        benchmark_data=benchmark_data,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRegistration:
    """SetupEngineScanner must be discoverable via the global registry."""

    def test_is_registered(self):
        assert screener_registry.is_registered("setup_engine")

    def test_get_returns_instance(self):
        instance = screener_registry.get("setup_engine")
        assert instance is not None
        assert isinstance(instance, SetupEngineScanner)

    def test_screener_name(self):
        scanner = SetupEngineScanner()
        assert scanner.screener_name == "setup_engine"


class TestDataRequirements:
    """Data requirements should request 2y price data and benchmark."""

    def test_requirements(self):
        scanner = SetupEngineScanner()
        reqs = scanner.get_data_requirements()
        assert isinstance(reqs, DataRequirements)
        assert reqs.price_period == "2y"
        assert reqs.needs_benchmark is True
        assert reqs.needs_fundamentals is False
        assert reqs.needs_quarterly_growth is False
        assert reqs.needs_earnings_history is False


class TestInsufficientData:
    """Early-return paths for stocks with too little history."""

    def test_short_bars_returns_insufficient(self):
        """<100 daily bars should short-circuit before the policy check."""
        data = _make_stock_data(num_days=50)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("SHORT", data)

        assert isinstance(result, ScreenerResult)
        assert result.score == 0.0
        assert result.passes is False
        assert result.rating == "Insufficient Data"
        assert result.screener_name == "setup_engine"
        # No payload — just a reason string
        assert "reason" in result.details

    def test_policy_insufficient_returns_payload(self):
        """200 bars pass the quick guard (>=100) but fail the 252-bar policy.

        This path should build a real payload documenting the insufficiency.
        """
        data = _make_stock_data(num_days=200)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("POLICY_FAIL", data)

        assert result.score == 0.0
        assert result.passes is False
        assert result.rating == "Insufficient Data"
        # Payload exists with null scores
        assert "setup_engine" in result.details
        payload = result.details["setup_engine"]
        assert payload["setup_score"] is None
        assert payload["quality_score"] is None
        assert payload["readiness_score"] is None
        # Explain should document the failure
        assert "explain" in payload
        assert len(payload["explain"]["failed_checks"]) > 0


class TestScanWithSyntheticData:
    """Full pipeline scan with enough synthetic data to run all stages."""

    def test_valid_screener_result(self):
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("SYNTH", data)

        assert isinstance(result, ScreenerResult)
        assert 0 <= result.score <= 100
        assert result.screener_name == "setup_engine"
        assert result.rating in ("Strong Buy", "Buy", "Watch", "Pass")

    def test_payload_exists_and_validates(self):
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("SYNTH", data)

        assert "setup_engine" in result.details
        payload = result.details["setup_engine"]
        errors = validate_setup_engine_payload(payload)
        assert errors == [], f"Payload validation errors: {errors}"

    def test_passes_matches_setup_ready(self):
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("SYNTH", data)

        assert result.passes == result.details["setup_engine"]["setup_ready"]

    def test_candidates_is_list(self):
        """Verifies weekly OHLCV was passed — detectors that need weekly data
        return insufficient_data without it, producing no candidates list.
        """
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()
        result = scanner.scan_stock("SYNTH", data)

        payload = result.details["setup_engine"]
        assert isinstance(payload["candidates"], list)

    def test_detectors_share_one_normalized_frame_per_timeframe(self, monkeypatch):
        data = _make_stock_data(num_days=350)
        normalized = []

        def recording_normalize(frame, **kwargs):
            result = real_normalize(frame, **kwargs)
            normalized.append(result)
            return result

        real_normalize = normalization.normalize_ohlcv_frame
        monkeypatch.setattr(normalization, "normalize_ohlcv_frame", recording_normalize)

        SetupEngineScanner().scan_stock("SYNTH", data)

        frames = {
            timeframe: {id(r.frame): r.frame for r in normalized if r.timeframe == timeframe}
            for timeframe in ("daily", "weekly")
        }
        assert len(frames["daily"]) == 1
        assert len(frames["weekly"]) == 1
        (shared_daily,) = frames["daily"].values()
        pd.testing.assert_frame_equal(
            shared_daily,
            real_normalize(data.price_data, timeframe="daily", min_bars=0).frame,
        )


def _make_nr7_setup_data(last_bar_volume: float) -> StockData:
    """Steady Stage 2 uptrend ending in an NR7 + inside-day trigger bar."""
    n = 350
    index = pd.bdate_range(end=pd.Timestamp("2023-06-16"), periods=n)
    close = np.linspace(60.0, 120.0, n)
    high = close * 1.015
    low = close * 0.985
    for i in range(340, 349):
        spread = 0.5 + (i - 340) * 0.3
        high[i] = close[i] + spread
        low[i] = close[i] - spread
    high[348] = close[348] + 3.0
    low[348] = close[348] - 3.0
    high[349] = close[349] + 0.15
    low[349] = close[349] - 0.15
    volume = np.full(n, 1_000_000.0)
    volume[-1] = last_bar_volume
    benchmark_close = np.linspace(400.0, 530.0, n)
    return StockData(
        symbol="NR7",
        price_data=pd.DataFrame(
            {"Open": close * 0.995, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=index,
        ),
        benchmark_data=pd.DataFrame(
            {
                "Open": benchmark_close * 0.995,
                "High": benchmark_close * 1.01,
                "Low": benchmark_close * 0.99,
                "Close": benchmark_close,
                "Volume": np.full(n, 1_000_000.0),
            },
            index=index,
        ),
    )


class TestSetupReadyWithDefaultDetectors:
    """Detectors that find nothing must not veto a primary pattern that passes every gate."""

    def test_ready_setup_passes(self):
        result = SetupEngineScanner().scan_stock("NR7", _make_nr7_setup_data(last_bar_volume=500_000.0))

        payload = result.details["setup_engine"]
        assert payload["pattern_primary"] == "nr7_inside_day"
        assert payload["explain"]["failed_checks"] == []
        assert payload["setup_ready"] is True
        assert result.passes is True
        assert result.rating in ("Buy", "Strong Buy")

    def test_gate_failure_blocks_ready(self):
        result = SetupEngineScanner().scan_stock("NR7", _make_nr7_setup_data(last_bar_volume=1_000_000.0))

        payload = result.details["setup_engine"]
        assert payload["pattern_primary"] == "nr7_inside_day"
        assert "volume_below_minimum" in payload["explain"]["failed_checks"]
        assert payload["setup_ready"] is False
        assert result.passes is False

    def test_no_primary_pattern_blocks_ready(self):
        n = 350
        index = pd.bdate_range(end=pd.Timestamp("2023-06-16"), periods=n)
        close = 50.0 * (1.006 ** np.arange(n))
        frame = pd.DataFrame(
            {"Open": close * 0.995, "High": close * 1.01, "Low": close * 0.99, "Close": close,
             "Volume": np.full(n, 1_000_000.0)},
            index=index,
        )
        data = StockData(symbol="EXP", price_data=frame, benchmark_data=_make_nr7_setup_data(1.0).benchmark_data)

        result = SetupEngineScanner().scan_stock("EXP", data)

        payload = result.details["setup_engine"]
        assert payload["pattern_primary"] is None
        assert "no_primary_pattern" in payload["explain"]["failed_checks"]
        assert payload["setup_ready"] is False
        assert result.passes is False


class TestErrorHandling:
    """scan_stock must catch exceptions and return Error result."""

    def test_exception_returns_error_result(self):
        scanner = SetupEngineScanner()
        data = _make_stock_data(num_days=350)

        with patch.object(
            scanner._aggregator,
            "aggregate",
            side_effect=RuntimeError("detector exploded"),
        ):
            result = scanner.scan_stock("BOOM", data)

        assert result.score == 0.0
        assert result.passes is False
        assert result.rating == "Error"
        assert "error" in result.details


class TestCalculateRating:
    """Rating thresholds: score=0 should be 'Pass', never 'Insufficient Data'."""

    def test_strong_buy(self):
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": True}}
        assert scanner.calculate_rating(85.0, details) == "Strong Buy"

    def test_buy(self):
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": True}}
        assert scanner.calculate_rating(70.0, details) == "Buy"

    def test_watch(self):
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": False}}
        assert scanner.calculate_rating(55.0, details) == "Watch"

    def test_pass_low_score(self):
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": False}}
        assert scanner.calculate_rating(30.0, details) == "Pass"

    def test_zero_score_is_pass_not_insufficient(self):
        """Score=0 via calculate_rating must return 'Pass', not 'Insufficient Data'."""
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": False}}
        assert scanner.calculate_rating(0.0, details) == "Pass"

    def test_high_score_not_ready_is_watch(self):
        """Score >= 80 but setup_ready=False should be Watch, not Strong Buy."""
        scanner = SetupEngineScanner()
        details = {"setup_engine": {"setup_ready": False}}
        assert scanner.calculate_rating(85.0, details) == "Watch"


class TestCountCurrentWeekSessions:
    """Unit tests for the _count_current_week_sessions helper."""

    def test_empty_dataframe(self):
        assert _count_current_week_sessions(pd.DataFrame()) == 0

    def test_single_day(self):
        dates = pd.DatetimeIndex([pd.Timestamp("2025-12-19")])
        df = pd.DataFrame({"Close": [100.0]}, index=dates)
        assert _count_current_week_sessions(df) == 1

    def test_full_week(self):
        dates = pd.bdate_range("2025-12-15", "2025-12-19")  # Mon-Fri
        df = pd.DataFrame({"Close": range(len(dates))}, index=dates)
        assert _count_current_week_sessions(df) == 5


class TestTimingObservability:
    """SE-E9: Scanner-level timing and per-detector elapsed_ms."""

    def test_scanner_emits_timing_log(self, caplog):
        """INFO-level timing line should appear for a valid scan."""
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()

        with caplog.at_level(logging.INFO, logger="app.scanners.setup_engine_screener"):
            scanner.scan_stock("TIMING", data)

        timing_lines = [r for r in caplog.records if "SE timing TIMING" in r.message]
        assert len(timing_lines) == 1
        msg = timing_lines[0].message
        assert "prep=" in msg
        assert "detectors=" in msg
        assert "readiness=" in msg
        assert "total=" in msg
        assert "score=" in msg

    def test_detector_traces_have_elapsed_ms(self):
        """Every DetectorExecutionTrace should have a non-negative elapsed_ms."""
        from app.analysis.patterns.aggregator import SetupEngineAggregator
        from app.analysis.patterns.config import DEFAULT_SETUP_ENGINE_PARAMETERS
        from app.analysis.patterns.detectors import PatternDetectorInput

        price_data = _make_price_data(350)
        from app.analysis.patterns.technicals import resample_ohlcv
        weekly_data = resample_ohlcv(price_data, exclude_incomplete_last_period=True)

        detector_input = PatternDetectorInput(
            symbol="TRACE",
            timeframe="daily",
            daily_bars=len(price_data),
            weekly_bars=len(weekly_data),
            features={
                "daily_ohlcv": price_data,
                "weekly_ohlcv": weekly_data,
            },
        )

        aggregator = SetupEngineAggregator()
        output = aggregator.aggregate(detector_input, parameters=DEFAULT_SETUP_ENGINE_PARAMETERS)

        assert len(output.detector_traces) > 0
        for trace in output.detector_traces:
            assert isinstance(trace, DetectorExecutionTrace)
            assert trace.elapsed_ms >= 0.0

    def test_per_detector_debug_logs(self, caplog):
        """DEBUG-level per-detector lines should appear for each detector."""
        data = _make_stock_data(num_days=350)
        scanner = SetupEngineScanner()

        with caplog.at_level(logging.DEBUG, logger="app.scanners.setup_engine_screener"):
            scanner.scan_stock("DETLOG", data)

        debug_lines = [r for r in caplog.records if "SE detector" in r.message and "DETLOG" in r.message]
        assert len(debug_lines) > 0
        for line in debug_lines:
            assert "elapsed=" in line.message
            assert "outcome=" in line.message

    def test_slow_detector_summary_logs_at_info(self, caplog):
        """Slow detector phases should expose top detector timings at INFO."""
        from app.scanners.setup_engine_screener import _log_slow_detector_summary

        traces = (
            DetectorExecutionTrace(
                execution_index=0,
                detector_name="fast",
                outcome="success",
                candidate_count=0,
                passed_checks=(),
                failed_checks=(),
                warnings=(),
                error_detail=None,
                elapsed_ms=12.3,
            ),
            DetectorExecutionTrace(
                execution_index=1,
                detector_name="slow",
                outcome="success",
                candidate_count=2,
                passed_checks=(),
                failed_checks=(),
                warnings=(),
                error_detail=None,
                elapsed_ms=812.4,
            ),
        )

        with caplog.at_level(logging.INFO, logger="app.scanners.setup_engine_screener"):
            _log_slow_detector_summary(
                "SLOW",
                traces,
                detectors_ms=930.0,
                threshold_ms=500.0,
            )

        messages = [r.message for r in caplog.records]
        assert any("SE slow detectors SLOW" in msg for msg in messages)
        assert any("slow=812.4ms/2/success" in msg for msg in messages)
        assert all("fast=12.3ms" not in msg for msg in messages)


class TestOperationalFlagsIntegration:
    """SE-E7: Operational invalidation flags wired through full pipeline."""

    def test_iso_earnings_date_triggers_event_flag(self):
        """A persisted ISO earnings date is evaluated against the latest price bar."""
        data = _make_stock_data(num_days=350)
        data.next_earnings_date = date(2026, 8, 25)
        data.event_calendar_available = True
        data.price_data.index = data.price_data.index[:-1].append(
            pd.DatetimeIndex(["2026-08-21"])
        )
        scanner = SetupEngineScanner()

        result = scanner.scan_stock("TEST", data, {})

        flags = result.details["setup_engine"]["explain"]["invalidation_flags"]
        assert next(flag for flag in flags if flag["code"] == "earnings_soon")["is_hard"] is False

    def test_low_liquidity_flag_in_full_pipeline(self):
        """Synthetic stock with tiny volume should trigger low_liquidity flag."""
        num_days = 350
        dates = pd.bdate_range(end=pd.Timestamp("2025-12-19"), periods=num_days)
        np.random.seed(42)
        close = 50.0 + np.cumsum(np.random.randn(num_days) * 0.5 + 0.05)
        close = np.maximum(close, 1.0)
        price_data = pd.DataFrame(
            {
                "Open": close * 0.99,
                "High": close * 1.02,
                "Low": close * 0.98,
                "Close": close,
                "Volume": np.full(num_days, 100.0),  # Tiny volume → tiny ADTV
            },
            index=dates,
        )
        benchmark_data = _make_price_data(num_days, start_price=400.0)
        data = StockData(
            symbol="ILLIQUID",
            price_data=price_data,
            benchmark_data=benchmark_data,
        )

        scanner = SetupEngineScanner()
        result = scanner.scan_stock("ILLIQUID", data)

        assert "setup_engine" in result.details
        payload = result.details["setup_engine"]
        flags = payload["explain"]["invalidation_flags"]
        flag_codes = {flag["code"] for flag in flags}
        assert "low_liquidity" in flag_codes

    def test_breaks_50d_flag_in_full_pipeline(self):
        """Last bar collapsed below 50d MA should trigger breaks_50d_support."""
        num_days = 350
        dates = pd.bdate_range(end=pd.Timestamp("2025-12-19"), periods=num_days)
        np.random.seed(42)
        close = 50.0 + np.cumsum(np.random.randn(num_days) * 0.5 + 0.05)
        close = np.maximum(close, 1.0)
        # Crash the last bar way below the 50d MA
        close[-1] = close[-50:].mean() * 0.80
        price_data = pd.DataFrame(
            {
                "Open": close * 0.99,
                "High": close * 1.02,
                "Low": close * 0.98,
                "Close": close,
                "Volume": np.random.randint(100_000, 5_000_000, size=num_days).astype(float),
            },
            index=dates,
        )
        benchmark_data = _make_price_data(num_days, start_price=400.0)
        data = StockData(
            symbol="CRASHED",
            price_data=price_data,
            benchmark_data=benchmark_data,
        )

        scanner = SetupEngineScanner()
        result = scanner.scan_stock("CRASHED", data)

        assert "setup_engine" in result.details
        payload = result.details["setup_engine"]
        flags = payload["explain"]["invalidation_flags"]
        flag_codes = {flag["code"] for flag in flags}
        assert "breaks_50d_support" in flag_codes

    def test_no_operational_flags_on_clean_uptrend(self):
        """Deterministic uptrend above 50d MA with healthy volume → no operational flags."""
        num_days = 350
        dates = pd.bdate_range(end=pd.Timestamp("2025-12-19"), periods=num_days)
        # Deterministic steady uptrend — guarantees close > 50d MA
        close = np.linspace(50.0, 100.0, num_days)
        price_data = pd.DataFrame(
            {
                "Open": close * 0.995,
                "High": close * 1.02,
                "Low": close * 0.98,
                "Close": close,
                "Volume": np.full(num_days, 2_000_000.0),
            },
            index=dates,
        )
        benchmark_data = _make_price_data(num_days, start_price=400.0)
        data = StockData(
            symbol="UPTREND",
            price_data=price_data,
            benchmark_data=benchmark_data,
        )

        scanner = SetupEngineScanner()
        result = scanner.scan_stock("UPTREND", data)

        assert "setup_engine" in result.details
        payload = result.details["setup_engine"]
        flags = payload["explain"]["invalidation_flags"]
        operational_flag_names = {"too_extended", "breaks_50d_support", "low_liquidity", "earnings_soon"}
        operational_present = [
            f["code"] for f in flags if f.get("code") in operational_flag_names
        ]
        assert operational_present == [], f"Unexpected operational flags: {operational_present}"


_JPY_TO_USD = {"from_currency": "JPY", "to_currency": "USD", "rate": 0.0067}


def _make_flat_stock_data(
    *,
    close: float,
    volume: float,
    end: str = "2025-12-19",
    **fields,
) -> StockData:
    """Flat price at ``close`` so 50-day traded value is exactly close x volume."""
    num_days = 350
    dates = pd.bdate_range(end=pd.Timestamp(end), periods=num_days)
    closes = np.full(num_days, close)
    price_data = pd.DataFrame(
        {
            "Open": closes,
            "High": closes * 1.01,
            "Low": closes * 0.99,
            "Close": closes,
            "Volume": np.full(num_days, volume),
        },
        index=dates,
    )
    benchmark_data = _make_price_data(num_days, start_price=400.0)
    benchmark_data.index = dates
    return StockData(
        symbol="FLAT",
        price_data=price_data,
        benchmark_data=benchmark_data,
        **fields,
    )


def _flag_codes(result: ScreenerResult) -> set[str]:
    flags = result.details["setup_engine"]["explain"]["invalidation_flags"]
    return {flag["code"] if isinstance(flag, dict) else flag for flag in flags}


class TestMultiMarketLiquidity:
    """ADTV is compared to the USD threshold only once it is priced in USD."""

    # 1,000 JPY x 50,000 shares = 50M JPY a day, about $335k at 0.0067.
    @pytest.mark.parametrize(
        "fields",
        [
            {"market": "JP", "currency": "JPY", "fundamentals": {"fx_metadata": _JPY_TO_USD}},
            {"fundamentals": {"currency": "JPY", "fx_metadata": _JPY_TO_USD}},
            {"market": "JP", "fundamentals": {"fx_metadata": _JPY_TO_USD}},
        ],
        ids=["stock_currency", "fundamentals_currency", "market_default_currency"],
    )
    def test_illiquid_jpy_stock_is_flagged_after_fx_conversion(self, fields):
        data = _make_flat_stock_data(close=1_000.0, volume=50_000.0, **fields)

        assert "low_liquidity" in _flag_codes(SetupEngineScanner().scan_stock("7203", data))

    def test_illiquid_jpy_stock_is_flagged_from_stored_adv_usd(self):
        data = _make_flat_stock_data(
            close=1_000.0,
            volume=50_000.0,
            market="JP",
            currency="JPY",
            fundamentals={"adv_usd": 335_000},
        )

        assert "low_liquidity" in _flag_codes(SetupEngineScanner().scan_stock("7203", data))

    def test_liquid_jpy_stock_is_not_flagged(self):
        # 1,000 JPY x 2M shares = 2B JPY a day, about $13.4M.
        data = _make_flat_stock_data(
            close=1_000.0,
            volume=2_000_000.0,
            market="JP",
            currency="JPY",
            fundamentals={"fx_metadata": _JPY_TO_USD},
        )

        assert "low_liquidity" not in _flag_codes(SetupEngineScanner().scan_stock("7203", data))

    @pytest.mark.parametrize(
        "fundamentals",
        [
            None,
            {"fx_metadata": {"from_currency": "JPY", "to_currency": "USD", "rate": None}},
            {"fx_metadata": {"from_currency": "HKD", "to_currency": "USD", "rate": 0.128}, "adv_usd": 5},
        ],
        ids=["no_fx", "fx_unavailable", "fx_for_another_currency"],
    )
    def test_jpy_stock_without_a_usd_price_is_not_judged(self, fundamentals):
        # 100 JPY x 1,000 shares is 100k JPY: tiny in USD too, but unknown here.
        data = _make_flat_stock_data(
            close=100.0,
            volume=1_000.0,
            market="JP",
            currency="JPY",
            fundamentals=fundamentals,
        )

        assert "low_liquidity" not in _flag_codes(SetupEngineScanner().scan_stock("7203", data))

    def test_usd_stock_uses_its_own_traded_value(self):
        data = _make_flat_stock_data(
            close=100.0,
            volume=1_000.0,
            market="US",
            currency="USD",
            fundamentals={"adv_usd": 50_000_000},
        )

        assert "low_liquidity" in _flag_codes(SetupEngineScanner().scan_stock("THIN", data))


class TestMarketCalendarWeeks:
    """A week cut short by a local holiday is complete once its sessions trade."""

    def test_jp_holiday_week_ending_thursday_is_complete(self):
        # Friday 2026-03-20 is Japan's Vernal Equinox holiday; NYSE trades that day.
        data = _make_flat_stock_data(
            close=1_000.0, volume=2_000_000.0, end="2026-03-19", market="JP", currency="JPY",
        )

        codes = _flag_codes(SetupEngineScanner().scan_stock("7203", data))

        assert "current_week_incomplete_exclude_from_weekly" not in codes
        assert "data_policy" not in codes

    def test_jp_holiday_week_mid_week_stays_incomplete(self):
        data = _make_flat_stock_data(
            close=1_000.0, volume=2_000_000.0, end="2026-03-18", market="JP", currency="JPY",
        )

        codes = _flag_codes(SetupEngineScanner().scan_stock("7203", data))

        assert "current_week_incomplete_exclude_from_weekly" in codes

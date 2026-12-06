"""Setup Engine runtime budget regression tests.

Enforces wall-clock timing budgets at three granularity levels:
  1. Individual detectors (parametrized over all 7)
  2. Aggregator pipeline (all detectors + calibration + selection)
  3. End-to-end scanner (prep + detectors + readiness + payload)

Plus structural guards on detector registry size and uniqueness.

All tests use deterministic synthetic data (np.random.seed(42)), require
no external services, and follow a warmup/measure pattern.
"""

from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import pytest

from app.analysis.patterns.aggregator import SetupEngineAggregator
from app.analysis.patterns.config import DEFAULT_SETUP_ENGINE_PARAMETERS
from app.analysis.patterns.cup_handle import CupHandleDetector
from app.analysis.patterns.detectors import (
    PatternDetectorInput,
    default_pattern_detectors,
)
from app.analysis.patterns.high_tight_flag import HighTightFlagDetector
from app.analysis.patterns.readiness import compute_breakout_readiness_features
from app.analysis.patterns.technicals import resample_ohlcv
from app.scanners.base_screener import StockData
from app.scanners.setup_engine_screener import SetupEngineScanner


@pytest.fixture(autouse=True)
def _no_gc_pauses():
    """Time the code, not a full garbage collection.

    Importing the app leaves about a million tracked objects; a full
    collection of them takes hundreds of ms on a CI runner and lands in
    whichever single-shot measurement crosses the threshold. timeit
    disables collection while timing for the same reason.
    """
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()

# ---------------------------------------------------------------------------
# Budget constants
# ---------------------------------------------------------------------------

# Per-detector budget (ms). Most detectors remain in low double digits, while
# three_weeks_tight has O(n^2) behavior and can spike on shared CI runners.
# 300ms keeps regressions visible while avoiding flaky false negatives.
DETECTOR_BUDGET_MS = 300

# Per-detector overrides for detectors that legitimately need more headroom
# than the shared default. ``three_weeks_tight`` walks O(n²) candidate
# windows over the synthetic 350-bar series and spikes past 300ms on shared
# CI runners; 500ms keeps the regression signal while absorbing CI jitter.
DETECTOR_BUDGET_OVERRIDES_MS: dict[str, int] = {
    "three_weeks_tight": 500,
}

# Full aggregator pipeline: sum of all detectors (~130ms typical) + calibration
# + selection overhead. 500ms gives ~3x CI headroom.
AGGREGATOR_BUDGET_MS = 500

# Readiness computation: vectorized ATR/Bollinger/RS on 350 bars.
READINESS_BUDGET_MS = 100

# End-to-end scanner: prep + detectors + readiness + payload assembly.
SCANNER_BUDGET_MS = 1000

# Insufficient-data short-circuit path.
EARLY_RETURN_BUDGET_MS = 10

# Detector registry ceiling: 7 currently; room for 5 before review.
MAX_DETECTOR_COUNT = 12

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_price_data(num_days: int, start_price: float = 50.0) -> pd.DataFrame:
    """Generate synthetic OHLCV data with a mild uptrend."""
    dates = pd.bdate_range(end=pd.Timestamp("2025-12-19"), periods=num_days)
    np.random.seed(42)
    close = start_price + np.cumsum(np.random.randn(num_days) * 0.5 + 0.05)
    close = np.maximum(close, 1.0)
    return pd.DataFrame(
        {
            "Open": close * (1 - np.random.uniform(0, 0.02, num_days)),
            "High": close * (1 + np.random.uniform(0, 0.03, num_days)),
            "Low": close * (1 - np.random.uniform(0, 0.03, num_days)),
            "Close": close,
            "Volume": np.random.randint(100_000, 5_000_000, size=num_days).astype(
                float
            ),
        },
        index=dates,
    )


def _make_stock_data(
    symbol: str = "PERF",
    num_days: int = 350,
    with_benchmark: bool = True,
) -> StockData:
    """Build a StockData object with synthetic price and benchmark data."""
    price_data = _make_price_data(num_days)
    benchmark_data = (
        _make_price_data(num_days, start_price=400.0)
        if with_benchmark
        else pd.DataFrame()
    )
    return StockData(
        symbol=symbol,
        price_data=price_data,
        benchmark_data=benchmark_data,
    )


# ---------------------------------------------------------------------------
# Module-scoped fixtures — synthetic data shared across tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_price_data() -> pd.DataFrame:
    """350-bar daily OHLCV with np.random.seed(42)."""
    return _make_price_data(350)


@pytest.fixture(scope="module")
def synthetic_weekly_data(synthetic_price_data: pd.DataFrame) -> pd.DataFrame:
    """Weekly resampled OHLCV from the daily fixture."""
    return resample_ohlcv(synthetic_price_data, exclude_incomplete_last_period=True)


@pytest.fixture(scope="module")
def synthetic_detector_input(
    synthetic_price_data: pd.DataFrame,
    synthetic_weekly_data: pd.DataFrame,
) -> PatternDetectorInput:
    """PatternDetectorInput with 350 daily bars and weekly OHLCV."""
    return PatternDetectorInput(
        symbol="PERFTEST",
        timeframe="daily",
        daily_bars=len(synthetic_price_data),
        weekly_bars=len(synthetic_weekly_data),
        features={
            "daily_ohlcv": synthetic_price_data,
            "weekly_ohlcv": synthetic_weekly_data,
        },
    )


@pytest.fixture(scope="module")
def synthetic_stock_data() -> StockData:
    """350-bar StockData for scanner-level tests."""
    return _make_stock_data(num_days=350)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Per-Detector Budgets (parametrized)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.performance
class TestDetectorBudgets:
    """Each detector must complete within DETECTOR_BUDGET_MS on synthetic data."""

    @pytest.mark.parametrize(
        "detector",
        default_pattern_detectors(),
        ids=lambda d: d.name,
    )
    def test_each_detector_under_budget(
        self,
        detector,
        synthetic_detector_input: PatternDetectorInput,
    ):
        # Warmup: prime Python bytecode paths and pandas internals
        detector.detect_safe(synthetic_detector_input, DEFAULT_SETUP_ENGINE_PARAMETERS)

        t0 = time.perf_counter()
        detector.detect_safe(synthetic_detector_input, DEFAULT_SETUP_ENGINE_PARAMETERS)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        budget_ms = DETECTOR_BUDGET_OVERRIDES_MS.get(detector.name, DETECTOR_BUDGET_MS)
        assert elapsed_ms < budget_ms, (
            f"Detector '{detector.name}' took {elapsed_ms:.1f}ms "
            f"(budget: {budget_ms}ms)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 2. Aggregator Budget
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.performance
class TestAggregatorBudget:
    """Full aggregation pipeline must complete within AGGREGATOR_BUDGET_MS."""

    def test_aggregate_under_budget(
        self, synthetic_detector_input: PatternDetectorInput
    ):
        aggregator = SetupEngineAggregator()

        # Warmup
        aggregator.aggregate(
            synthetic_detector_input, parameters=DEFAULT_SETUP_ENGINE_PARAMETERS
        )

        t0 = time.perf_counter()
        aggregator.aggregate(
            synthetic_detector_input, parameters=DEFAULT_SETUP_ENGINE_PARAMETERS
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < AGGREGATOR_BUDGET_MS, (
            f"Aggregator took {elapsed_ms:.1f}ms (budget: {AGGREGATOR_BUDGET_MS}ms)"
        )

    def test_serial_trace_timing_sum_tracks_wall_clock(
        self, synthetic_detector_input: PatternDetectorInput
    ):
        """Serial detector trace timing should stay close to wall-clock elapsed.

        Lower bound: ensures instrumentation is actually recording time.
        Upper bound: keeps serial detector timing instrumentation sane.
        """
        aggregator = SetupEngineAggregator()

        t0 = time.perf_counter()
        output = aggregator.aggregate(
            synthetic_detector_input, parameters=DEFAULT_SETUP_ENGINE_PARAMETERS
        )
        total_elapsed_ms = (time.perf_counter() - t0) * 1000

        trace_sum_ms = sum(t.elapsed_ms for t in output.detector_traces)

        assert trace_sum_ms > 0, (
            "Detector trace elapsed_ms sum is zero — instrumentation broken?"
        )
        assert trace_sum_ms < total_elapsed_ms * 1.2, (
            f"Detector trace sum ({trace_sum_ms:.1f}ms) is implausible relative "
            f"to serial aggregator elapsed ({total_elapsed_ms:.1f}ms)"
        )

    def test_concurrent_trace_timing_sum_allows_worker_overlap(
        self, synthetic_detector_input: PatternDetectorInput
    ):
        """Concurrent detector traces may sum above wall-clock elapsed."""
        aggregator = SetupEngineAggregator(
            detector_workers=len(default_pattern_detectors())
        )

        t0 = time.perf_counter()
        output = aggregator.aggregate(
            synthetic_detector_input, parameters=DEFAULT_SETUP_ENGINE_PARAMETERS
        )
        total_elapsed_ms = (time.perf_counter() - t0) * 1000

        trace_sum_ms = sum(t.elapsed_ms for t in output.detector_traces)

        assert trace_sum_ms > 0, (
            "Detector trace elapsed_ms sum is zero — instrumentation broken?"
        )
        assert trace_sum_ms < total_elapsed_ms * len(default_pattern_detectors()) * 2, (
            f"Detector trace sum ({trace_sum_ms:.1f}ms) is implausible relative "
            f"to concurrent aggregator elapsed ({total_elapsed_ms:.1f}ms)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 3. Readiness Budget
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.performance
class TestReadinessBudget:
    """Readiness computation must complete within READINESS_BUDGET_MS."""

    def test_readiness_under_budget(self, synthetic_price_data: pd.DataFrame):
        last_close = float(synthetic_price_data["Close"].iloc[-1])
        pivot_price = last_close * 1.03  # realistic: 3% above current
        benchmark_close = synthetic_price_data["Close"] * 8.0  # proxy SPY scale

        # Warmup
        compute_breakout_readiness_features(
            synthetic_price_data,
            pivot_price=pivot_price,
            benchmark_close=benchmark_close,
        )

        t0 = time.perf_counter()
        compute_breakout_readiness_features(
            synthetic_price_data,
            pivot_price=pivot_price,
            benchmark_close=benchmark_close,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < READINESS_BUDGET_MS, (
            f"Readiness (with benchmark) took {elapsed_ms:.1f}ms "
            f"(budget: {READINESS_BUDGET_MS}ms)"
        )

    def test_readiness_without_benchmark_under_budget(
        self, synthetic_price_data: pd.DataFrame
    ):
        last_close = float(synthetic_price_data["Close"].iloc[-1])
        pivot_price = last_close * 1.03

        # Warmup
        compute_breakout_readiness_features(
            synthetic_price_data,
            pivot_price=pivot_price,
            benchmark_close=None,
        )

        t0 = time.perf_counter()
        compute_breakout_readiness_features(
            synthetic_price_data,
            pivot_price=pivot_price,
            benchmark_close=None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < READINESS_BUDGET_MS, (
            f"Readiness (no benchmark) took {elapsed_ms:.1f}ms "
            f"(budget: {READINESS_BUDGET_MS}ms)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 4. Scanner Budget (end-to-end)
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.performance
class TestScannerBudget:
    """End-to-end scan_stock must complete within SCANNER_BUDGET_MS."""

    def test_scan_stock_under_budget(self, synthetic_stock_data: StockData):
        scanner = SetupEngineScanner()

        # Warmup
        scanner.scan_stock("WARMUP", synthetic_stock_data)

        t0 = time.perf_counter()
        scanner.scan_stock("PERF", synthetic_stock_data)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < SCANNER_BUDGET_MS, (
            f"scan_stock took {elapsed_ms:.1f}ms (budget: {SCANNER_BUDGET_MS}ms)"
        )

    def test_scan_stock_insufficient_data_is_fast(self):
        """50-bar StockData should trigger early return well under budget."""
        short_data = _make_stock_data(num_days=50)
        scanner = SetupEngineScanner()

        t0 = time.perf_counter()
        result = scanner.scan_stock("SHORT", short_data)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert result.rating == "Insufficient Data"
        assert elapsed_ms < EARLY_RETURN_BUDGET_MS, (
            f"Insufficient-data early return took {elapsed_ms:.1f}ms "
            f"(budget: {EARLY_RETURN_BUDGET_MS}ms)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 5. Long-History Candidate Searches
# ═══════════════════════════════════════════════════════════════════════════

# A 1260-bar series rising 3.6% a day makes nearly every 20-40 bar window an
# HTF pole (~25k, thousands with valid flags); a 7-week oscillation over ten
# years yields hundreds of cup structures. Both detectors rank candidates and
# keep five, so runtime must not grow with the number of valid candidates.
LONG_HISTORY_BUDGET_MS = 1000


def _ohlcv_from_close(close: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    spread = 1.0 + np.abs(rng.normal(0.0, 0.012, len(close)))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * spread,
            "Low": close / spread,
            "Close": close,
            "Volume": rng.integers(200_000, 3_000_000, len(close)).astype(float),
        },
        index=index,
    )


def _timed_detect(detector, feature_key: str, frame: pd.DataFrame) -> float:
    detector_input = PatternDetectorInput(
        symbol="LONG",
        timeframe="daily" if feature_key == "daily_ohlcv" else "weekly",
        daily_bars=len(frame) if feature_key == "daily_ohlcv" else 1300,
        weekly_bars=len(frame) if feature_key == "weekly_ohlcv" else 260,
        features={feature_key: frame},
    )
    t0 = time.perf_counter()
    result = detector.detect_safe(detector_input, DEFAULT_SETUP_ENGINE_PARAMETERS)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert len(result.candidates) == 5
    return elapsed_ms


@pytest.mark.performance
class TestLongHistoryBudgets:
    """Candidate searches stay bounded on long, pattern-dense histories."""

    def test_high_tight_flag_with_a_pole_in_every_window(self):
        bars = 1260
        frame = _ohlcv_from_close(
            20.0 * 1.036 ** np.arange(bars),
            pd.bdate_range("2016-01-04", periods=bars),
        )
        elapsed_ms = _timed_detect(HighTightFlagDetector(), "daily_ohlcv", frame)
        assert elapsed_ms < LONG_HISTORY_BUDGET_MS, (
            f"high_tight_flag took {elapsed_ms:.1f}ms on {bars} bars "
            f"(budget: {LONG_HISTORY_BUDGET_MS}ms)"
        )

    def test_cup_with_handle_over_ten_years_of_swings(self):
        weeks = np.arange(520)
        frame = _ohlcv_from_close(
            60.0 * (1.0 + 0.25 * np.sin(weeks * 2 * np.pi / 7)) * 1.002**weeks,
            pd.date_range("2016-01-01", periods=len(weeks), freq="W-FRI"),
        )
        elapsed_ms = _timed_detect(CupHandleDetector(), "weekly_ohlcv", frame)
        assert elapsed_ms < LONG_HISTORY_BUDGET_MS / 4, (
            f"cup_with_handle took {elapsed_ms:.1f}ms on {len(weeks)} weeks "
            f"(budget: {LONG_HISTORY_BUDGET_MS / 4:.0f}ms)"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 6. Detector Count Guard
# ═══════════════════════════════════════════════════════════════════════════


@pytest.mark.performance
class TestDetectorCountGuard:
    """Structural guards on the detector registry."""

    def test_detector_count_within_ceiling(self):
        """Adding detectors inflates runtime linearly. If you've added a new
        detector that pushes past the ceiling, update MAX_DETECTOR_COUNT and
        verify the aggregator budget still holds.
        """
        detectors = default_pattern_detectors()
        assert len(detectors) <= MAX_DETECTOR_COUNT, (
            f"Detector count ({len(detectors)}) exceeds ceiling "
            f"({MAX_DETECTOR_COUNT}). Each detector adds ~5-15ms to every "
            f"scan_stock call. Update MAX_DETECTOR_COUNT after verifying "
            f"aggregator budget still holds."
        )

    def test_detector_names_are_unique(self):
        """Duplicate detector names mean doubled runtime for the same work."""
        detectors = default_pattern_detectors()
        names = [d.name for d in detectors]
        assert len(names) == len(set(names)), (
            f"Duplicate detector names found: "
            f"{[n for n in names if names.count(n) > 1]}"
        )

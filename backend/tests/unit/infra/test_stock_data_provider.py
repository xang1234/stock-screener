"""Contract tests for StockDataProvider / DataPreparationLayer.

Verifies retry with backoff, partial failure semantics, rate-limit
handling, missing-data detection, bulk operations, and adapter delegation.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest
from app.domain.common.errors import DataFetchError
from app.infra.providers.stock_data import DataPrepStockDataProvider
from app.scanners.base_screener import DataRequirements, StockData
from app.scanners.data_preparation import DataPreparationLayer
from app.services.benchmark_cache_service import BenchmarkDataBundle
from app.services.rate_limiter import RateLimitTimeoutError
from app.services.yahoo_earnings_calendar import EVENT_CALENDAR_MAX_AGE_DAYS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_df(days: int = 252, price: float = 100.0) -> pd.DataFrame:
    """Build a synthetic OHLCV DataFrame."""
    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="B")
    return pd.DataFrame(
        {
            "Open": price * 0.995,
            "High": price * 1.01,
            "Low": price * 0.99,
            "Close": price,
            "Volume": 1_000_000,
        },
        index=dates,
    )


REQUIREMENTS = DataRequirements(
    price_period="2y",
    needs_fundamentals=True,
    needs_benchmark=True,
)

FUNDAMENTALS = {"market_cap": 50_000_000_000, "sector": "Technology"}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_price_cache():
    with patch(
        "app.services.price_cache_service.PriceCacheService"
    ) as cls:
        inst = MagicMock()
        cls.get_instance.return_value = inst
        inst.get_historical_data.return_value = None  # default: cache miss
        inst.get_many.return_value = {}
        yield inst


@pytest.fixture
def mock_yfinance():
    svc = MagicMock()
    svc.get_historical_data.return_value = _make_price_df()
    return svc


@pytest.fixture
def mock_benchmark_cache():
    bc = MagicMock()
    bc.get_benchmark_data.return_value = _make_price_df(days=252, price=450.0)
    return bc


@pytest.fixture
def mock_fundamentals_cache():
    fc = MagicMock()
    fc.get_fundamentals.return_value = FUNDAMENTALS
    fc.get_many.return_value = {}
    return fc


@pytest.fixture
def mock_event_context():
    service = MagicMock()
    service.get_next_earnings_summary_with_status.return_value = (
        date(2026, 9, 3),
        11,
        True,
    )
    return service


@pytest.fixture
def mock_sleep():
    with patch("app.scanners.data_preparation.time.sleep") as sl:
        yield sl


@pytest.fixture
def data_layer(
    mock_price_cache,
    mock_yfinance,
    mock_benchmark_cache,
    mock_fundamentals_cache,
    mock_event_context,
    mock_sleep,
):
    """Real DataPreparationLayer with all external I/O mocked."""
    layer = DataPreparationLayer.__new__(DataPreparationLayer)
    layer._max_retries = 2
    layer._retry_base_delay = 0.01
    layer._yfinance_service = mock_yfinance
    layer._rate_limiter = MagicMock()
    layer.price_cache = mock_price_cache
    layer.benchmark_cache = mock_benchmark_cache
    layer.fundamentals_cache = mock_fundamentals_cache
    layer.event_context_service = mock_event_context
    layer._market_calendar = MagicMock(**{"last_completed_trading_day.return_value": date(2026, 12, 9)})
    return layer


def test_event_calendar_requirement_hydrates_explicit_stock_context(
    data_layer,
    mock_event_context,
):
    """Break caught: production scans relying on a test-only fundamentals key."""
    requirements = DataRequirements(needs_event_calendar=True)

    result = data_layer.prepare_data("AAPL", requirements)

    assert result.next_earnings_date == date(2026, 9, 3)
    assert result.event_calendar_available is True
    mock_event_context.get_next_earnings_summary_with_status.assert_called_once_with(
        "AAPL",
        as_of_date=result.price_data.index[-1].date(),
    )


def test_event_calendar_fetch_failure_is_not_reported_as_successful_empty(
    data_layer,
    mock_event_context,
):
    requirements = DataRequirements(needs_event_calendar=True)
    mock_event_context.get_next_earnings_summary_with_status.return_value = (
        None,
        None,
        False,
    )

    result = data_layer.prepare_data("AAPL", requirements)

    assert result.next_earnings_date is None
    assert result.event_calendar_available is False
    assert result.fetch_errors["event_calendar"] == "Event calendar provider unavailable"


# ===================================================================
# Class 1: Partial failure (allow_partial=True, the default)
# ===================================================================

class TestPartialFailureAllowPartialTrue:
    """When allow_partial=True, errors are stored but no exception raised."""

    def test_price_failure_stores_error_in_fetch_errors(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("refused")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert isinstance(result, StockData)
        assert "price_data" in result.fetch_errors
        assert "refused" in result.fetch_errors["price_data"]

    def test_benchmark_failure_does_not_crash(
        self, data_layer, mock_benchmark_cache,
    ):
        mock_benchmark_cache.get_benchmark_data.side_effect = TimeoutError("SPY timeout")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert isinstance(result, StockData)
        assert "benchmark_data" in result.fetch_errors
        assert result.benchmark_data.empty

    def test_fundamentals_failure_returns_none_with_error(
        self, data_layer, mock_fundamentals_cache,
    ):
        mock_fundamentals_cache.get_fundamentals.side_effect = RuntimeError("DB down")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert result.fundamentals is None
        assert "fundamentals" in result.fetch_errors

    def test_prepare_data_uses_canonical_symbol_for_price_and_fundamentals(
        self, data_layer, mock_price_cache, mock_fundamentals_cache
    ):
        data_layer._resolve_identity = MagicMock(return_value=MagicMock(
            normalized_symbol="700",
            canonical_symbol="0700.HK",
            market="HK",
            exchange="XHKG",
            currency="HKD",
            timezone="Asia/Hong_Kong",
            local_code="0700",
        ))
        mock_price_cache.get_historical_data.return_value = _make_price_df()

        result = data_layer.prepare_data("700", REQUIREMENTS)

        assert result.symbol == "0700.HK"
        mock_price_cache.get_historical_data.assert_called_once_with("0700.HK", period="2y")
        mock_fundamentals_cache.get_fundamentals.assert_called_once_with(
            "0700.HK",
            force_refresh=False,
            market="HK",
        )

    def test_all_components_fail_returns_stock_data_with_all_errors(
        self, data_layer, mock_price_cache, mock_yfinance,
        mock_benchmark_cache, mock_fundamentals_cache,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("no net")
        mock_benchmark_cache.get_benchmark_data.side_effect = TimeoutError("spy down")
        mock_fundamentals_cache.get_fundamentals.side_effect = RuntimeError("db")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert isinstance(result, StockData)
        assert len(result.fetch_errors) == 3
        assert result.price_data.empty
        assert result.benchmark_data.empty
        assert result.fundamentals is None


# ===================================================================
# Class 2: Partial failure (allow_partial=False — strict mode)
# ===================================================================

class TestPartialFailureAllowPartialFalse:
    """When allow_partial=False, any fetch error raises DataFetchError."""

    def test_price_failure_raises_data_fetch_error(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("refused")

        with pytest.raises(DataFetchError) as exc_info:
            data_layer.prepare_data("AAPL", REQUIREMENTS, allow_partial=False)

        err = exc_info.value
        assert err.symbol == "AAPL"
        assert "price_data" in err.errors
        # partial_data should carry whatever succeeded
        assert isinstance(err.partial_data, StockData)

    def test_fundamentals_failure_raises_data_fetch_error(
        self, data_layer, mock_fundamentals_cache,
    ):
        mock_fundamentals_cache.get_fundamentals.side_effect = RuntimeError("oops")

        with pytest.raises(DataFetchError) as exc_info:
            data_layer.prepare_data("AAPL", REQUIREMENTS, allow_partial=False)

        assert "fundamentals" in exc_info.value.errors
        # Price data should still be present in partial_data
        assert not exc_info.value.partial_data.price_data.empty

    def test_all_succeed_returns_normally(self, data_layer):
        result = data_layer.prepare_data("AAPL", REQUIREMENTS, allow_partial=False)

        assert isinstance(result, StockData)
        assert result.fetch_errors == {}
        assert not result.price_data.empty


# ===================================================================
# Class 3: Retry with backoff
# ===================================================================

class TestRetryWithBackoff:
    """Transient errors are retried with exponential backoff."""

    def test_retry_succeeds_on_second_attempt(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = [
            ConnectionError("transient"),
            _make_price_df(),
        ]

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "price_data" not in result.fetch_errors
        assert mock_yfinance.get_historical_data.call_count == 2
        assert mock_sleep.call_count == 1

    def test_retry_exhausted_stores_error(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("down")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "price_data" in result.fetch_errors
        # 1 initial + 2 retries = 3 attempts
        assert mock_yfinance.get_historical_data.call_count == 3

    def test_retry_exhausted_raises_with_strict_mode(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("down")

        with pytest.raises(DataFetchError):
            data_layer.prepare_data("AAPL", REQUIREMENTS, allow_partial=False)

    def test_no_retry_on_non_transient_error(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ValueError("bad symbol")

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "price_data" in result.fetch_errors
        # Non-transient: no retry, just 1 call
        assert mock_yfinance.get_historical_data.call_count == 1
        assert mock_sleep.call_count == 0

    def test_backoff_delay_is_exponential(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = ConnectionError("down")

        data_layer.prepare_data("AAPL", REQUIREMENTS)

        # With base=0.01, delays should be ~0.01 and ~0.02 (plus jitter)
        assert mock_sleep.call_count == 2
        delays = [c.args[0] for c in mock_sleep.call_args_list]
        # Second delay should be roughly 2x the first (within jitter tolerance)
        assert delays[1] > delays[0]

    def test_retry_on_benchmark_and_fundamentals(
        self, data_layer, mock_benchmark_cache, mock_fundamentals_cache, mock_sleep,
    ):
        mock_benchmark_cache.get_benchmark_data.side_effect = [
            TimeoutError("timeout"),
            _make_price_df(days=252, price=450.0),
        ]
        mock_fundamentals_cache.get_fundamentals.side_effect = [
            ConnectionError("conn"),
            FUNDAMENTALS,
        ]

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "benchmark_data" not in result.fetch_errors
        assert result.fundamentals == FUNDAMENTALS
        assert mock_benchmark_cache.get_benchmark_data.call_count == 2
        assert mock_fundamentals_cache.get_fundamentals.call_count == 2

    def test_non_us_symbol_routes_benchmark_by_market(self, data_layer, mock_benchmark_cache):
        result = data_layer.prepare_data("700.HK", REQUIREMENTS)

        assert "benchmark_data" not in result.fetch_errors
        mock_benchmark_cache.get_benchmark_data.assert_called_once_with(
            market="HK",
            period="2y",
        )

    def test_prepare_data_propagates_resolved_benchmark_metadata(
        self, data_layer, mock_benchmark_cache
    ):
        benchmark_df = _make_price_df(days=252, price=280.0)
        mock_benchmark_cache.get_benchmark_bundle.return_value = BenchmarkDataBundle(
            market="HK",
            period="2y",
            benchmark_symbol="2800.HK",
            benchmark_role="fallback",
            benchmark_kind="etf",
            candidate_symbols=("^HSI", "2800.HK"),
            data=benchmark_df,
        )

        result = data_layer.prepare_data("700.HK", REQUIREMENTS)

        pd.testing.assert_frame_equal(result.benchmark_data, benchmark_df[["Close"]])
        assert result.benchmark_symbol == "2800.HK"
        assert result.benchmark_role == "fallback"
        assert result.benchmark_kind == "etf"
        assert result.benchmark_candidates == ("^HSI", "2800.HK")


# ===================================================================
# Class 4: Rate limit and timeout handling
# ===================================================================

class TestRateLimitAndTimeout:
    """Rate limit and timeout errors are treated as transient."""

    def test_rate_limit_timeout_retried_then_stored(
        self, data_layer, mock_price_cache, mock_yfinance, mock_sleep,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.side_effect = RateLimitTimeoutError(
            "rate limit exceeded"
        )

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "price_data" in result.fetch_errors
        # Should have retried (transient error)
        assert mock_yfinance.get_historical_data.call_count == 3

    def test_cache_hit_skips_api_call(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_historical_data.return_value = _make_price_df()

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert "price_data" not in result.fetch_errors
        mock_yfinance.get_historical_data.assert_not_called()


# ===================================================================
# Class 5: Missing data (structured errors)
# ===================================================================

class TestMissingDataStructured:
    """API returning None or empty DataFrame results in structured errors."""

    def test_api_returns_none_marks_missing(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.return_value = None

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert result.fetch_errors["price_data"] == "No price data returned"

    def test_empty_dataframe_marks_missing(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_historical_data.return_value = None
        mock_yfinance.get_historical_data.return_value = pd.DataFrame()

        result = data_layer.prepare_data("AAPL", REQUIREMENTS)

        assert result.fetch_errors["price_data"] == "No price data returned"


# ===================================================================
# Class 6: Bulk data preparation
# ===================================================================

class TestBulkDataPreparation:
    """Bulk prepare_data_bulk correctly handles multi-symbol scenarios."""

    def test_bulk_partial_cache_hits(
        self, data_layer, mock_price_cache, mock_yfinance,
        mock_fundamentals_cache,
    ):
        cached = {
            "AAPL": _make_price_df(price=180.0),
            "MSFT": _make_price_df(price=420.0),
        }
        mock_price_cache.get_many.return_value = cached
        # GOOG misses cache → falls back to yfinance
        mock_yfinance.get_historical_data.return_value = _make_price_df(price=170.0)

        results = data_layer.prepare_data_bulk(
            ["AAPL", "MSFT", "GOOG"], REQUIREMENTS,
        )

        assert len(results) == 3
        assert all(isinstance(v, StockData) for v in results.values())
        # Only GOOG should have triggered the yfinance API
        mock_yfinance.get_historical_data.assert_called_once()

    def test_bulk_event_calendar_uses_persisted_fundamentals_without_remote_calls(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
        mock_event_context,
    ):
        price_data = _make_price_df()
        as_of_date = price_data.index[-1].date()
        next_earnings_date = as_of_date + pd.Timedelta(days=11)
        mock_price_cache.get_many.return_value = {"AAPL": price_data}
        mock_fundamentals_cache.get_many.return_value = {
            "AAPL": {
                "event_calendar_as_of_date": as_of_date,
                "next_earnings_date": next_earnings_date,
            }
        }
        requirements = DataRequirements(needs_event_calendar=True)

        result = data_layer.prepare_data_bulk(["AAPL"], requirements)["AAPL"]

        assert result.next_earnings_date == next_earnings_date
        assert result.event_calendar_available is True
        assert "event_calendar" not in result.fetch_errors
        mock_event_context.get_next_earnings_summary_with_status.assert_not_called()

    def test_bulk_event_calendar_without_persisted_evidence_is_unavailable_not_remote(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
        mock_event_context,
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}
        mock_fundamentals_cache.get_many.return_value = {}
        requirements = DataRequirements(needs_event_calendar=True)

        result = data_layer.prepare_data_bulk(["AAPL"], requirements)["AAPL"]

        assert result.next_earnings_date is None
        assert result.event_calendar_available is False
        assert result.fetch_errors["event_calendar"] == (
            "No current persisted event calendar evidence"
        )
        mock_event_context.get_next_earnings_summary_with_status.assert_not_called()

    def test_bulk_successful_empty_calendar_snapshot_remains_available(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
        mock_event_context,
    ):
        price_data = _make_price_df()
        as_of_date = price_data.index[-1].date()
        mock_price_cache.get_many.return_value = {"AAPL": price_data}
        mock_fundamentals_cache.get_many.return_value = {
            "AAPL": {
                "event_calendar_as_of_date": as_of_date,
                "next_earnings_date": None,
            }
        }

        result = data_layer.prepare_data_bulk(
            ["AAPL"], DataRequirements(needs_event_calendar=True)
        )["AAPL"]

        assert result.next_earnings_date is None
        assert result.event_calendar_available is True
        assert "event_calendar" not in result.fetch_errors
        mock_event_context.get_next_earnings_summary_with_status.assert_not_called()

    def test_bulk_stale_calendar_snapshot_is_unavailable_not_remote(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
        mock_event_context,
    ):
        price_data = _make_price_df()
        as_of_date = price_data.index[-1].date()
        mock_price_cache.get_many.return_value = {"AAPL": price_data}
        mock_fundamentals_cache.get_many.return_value = {
            "AAPL": {
                "event_calendar_as_of_date": (
                    as_of_date - pd.Timedelta(days=EVENT_CALENDAR_MAX_AGE_DAYS + 1)
                ),
                "next_earnings_date": as_of_date + pd.Timedelta(days=3),
            }
        }

        result = data_layer.prepare_data_bulk(
            ["AAPL"], DataRequirements(needs_event_calendar=True)
        )["AAPL"]

        assert result.event_calendar_available is False
        assert "event_calendar" in result.fetch_errors
        mock_event_context.get_next_earnings_summary_with_status.assert_not_called()

    @pytest.mark.parametrize(
        "age_days,available",
        [
            pytest.param(7, True, id="old-weekly-cadence-boundary-stays-available"),
            pytest.param(
                EVENT_CALENDAR_MAX_AGE_DAYS,
                True,
                id="widened-window-upper-bound-stays-available",
            ),
            pytest.param(
                EVENT_CALENDAR_MAX_AGE_DAYS + 1,
                False,
                id="one-day-past-widened-window-goes-stale",
            ),
        ],
    )
    def test_persisted_calendar_freshness_cadence_boundaries(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
        mock_event_context,
        age_days,
        available,
    ):
        """Weekly producers must never strand daily snapshots with stale evidence.

        The window is widened beyond one cadence week so evidence ages out
        only when a producer run was genuinely missed.
        """
        price_data = _make_price_df()
        as_of_date = price_data.index[-1].date()
        mock_price_cache.get_many.return_value = {"AAPL": price_data}
        mock_fundamentals_cache.get_many.return_value = {
            "AAPL": {
                "event_calendar_as_of_date": as_of_date - pd.Timedelta(days=age_days),
                "next_earnings_date": as_of_date + pd.Timedelta(days=3),
            }
        }

        result = data_layer.prepare_data_bulk(
            ["AAPL"], DataRequirements(needs_event_calendar=True)
        )["AAPL"]

        assert result.event_calendar_available is available

    def test_bulk_accepts_weekend_calendar_refresh_for_last_trading_day(
        self,
        data_layer,
        mock_price_cache,
        mock_fundamentals_cache,
    ):
        price_data = _make_price_df()
        as_of_date = price_data.index[-1].date()
        mock_price_cache.get_many.return_value = {"AAPL": price_data}
        mock_fundamentals_cache.get_many.return_value = {
            "AAPL": {
                "event_calendar_as_of_date": as_of_date + pd.Timedelta(days=2),
                "next_earnings_date": as_of_date + pd.Timedelta(days=11),
            }
        }

        result = data_layer.prepare_data_bulk(
            ["AAPL"], DataRequirements(needs_event_calendar=True)
        )["AAPL"]

        assert result.event_calendar_available is True
        assert "event_calendar" not in result.fetch_errors

    def test_bulk_allow_partial_false_processes_all_then_raises(
        self, data_layer, mock_price_cache, mock_yfinance,
        mock_fundamentals_cache,
    ):
        mock_price_cache.get_many.return_value = {}

        # Use a callable side_effect so retries don't consume other
        # symbols' results from a flat list.
        def _yf_side_effect(symbol, **kwargs):
            if symbol == "MSFT":
                raise ValueError("MSFT bad data")  # non-transient → no retry
            return _make_price_df(price=180.0)

        mock_yfinance.get_historical_data.side_effect = _yf_side_effect

        with pytest.raises(DataFetchError) as exc_info:
            data_layer.prepare_data_bulk(
                ["AAPL", "MSFT", "GOOG"], REQUIREMENTS, allow_partial=False,
            )

        err = exc_info.value
        assert "MSFT/price_data" in err.errors
        # partial_data should contain all symbols (including MSFT with errors)
        assert isinstance(err.partial_data, dict)
        assert "AAPL" in err.partial_data
        assert "GOOG" in err.partial_data

    def test_bulk_empty_symbols_returns_empty(self, data_layer):
        result = data_layer.prepare_data_bulk([], REQUIREMENTS)
        assert result == {}

    def test_bulk_benchmark_fetched_once(
        self, data_layer, mock_price_cache, mock_yfinance,
        mock_benchmark_cache,
    ):
        mock_price_cache.get_many.return_value = {
            "AAPL": _make_price_df(),
            "MSFT": _make_price_df(),
        }

        results = data_layer.prepare_data_bulk(["AAPL", "MSFT"], REQUIREMENTS)

        # Benchmark fetched once, shared across both symbols
        mock_benchmark_cache.get_benchmark_data.assert_called_once_with(
            market="US",
            period="2y",
        )
        # Both symbols should have the same benchmark_data reference
        assert results["AAPL"].benchmark_data is results["MSFT"].benchmark_data

    def test_bulk_fetches_benchmark_once_per_market_for_mixed_symbols(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        hk_df = _make_price_df(price=280.0)
        us_df = _make_price_df(price=450.0)
        mock_benchmark_cache.get_benchmark_data.side_effect = lambda *, market, period: (
            hk_df if market == "HK" else us_df
        )
        mock_price_cache.get_many.return_value = {
            "AAPL": _make_price_df(),
            "0700.HK": _make_price_df(),
        }

        results = data_layer.prepare_data_bulk(["AAPL", "0700.HK"], REQUIREMENTS)

        assert mock_benchmark_cache.get_benchmark_data.call_count == 2
        pd.testing.assert_frame_equal(results["AAPL"].benchmark_data, us_df[["Close"]])
        pd.testing.assert_frame_equal(results["0700.HK"].benchmark_data, hk_df[["Close"]])

    def test_bulk_ships_a_close_only_benchmark_and_no_adj_close(
        self, data_layer, mock_price_cache
    ):
        priced = _make_price_df().assign(**{"Adj Close": 99.0})
        mock_price_cache.get_many.return_value = {"AAPL": priced, "MSFT": priced.copy()}

        results = data_layer.prepare_data_bulk(["AAPL", "MSFT"], REQUIREMENTS)

        assert list(results["AAPL"].benchmark_data.columns) == ["Close"]
        # One frame per market, so a compute batch pickles it once.
        assert results["AAPL"].benchmark_data is results["MSFT"].benchmark_data
        pd.testing.assert_frame_equal(results["AAPL"].price_data, priced.drop(columns="Adj Close"))

    def test_bulk_chunks_reuse_the_benchmark_for_a_minute(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}
        now = [0.0]
        with patch("app.scanners.data_preparation.time.monotonic", lambda: now[0]):
            for now[0] in (0.0, 30.0, 59.0, 61.0):
                data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS)

        assert mock_benchmark_cache.get_benchmark_data.call_count == 2

    def test_bulk_reads_the_benchmark_again_once_a_session_completes(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}
        sessions = data_layer._market_calendar.last_completed_trading_day
        with patch("app.scanners.data_preparation.time.monotonic", lambda: 0.0):
            for sessions.return_value in (date(2026, 12, 8), date(2026, 12, 8), date(2026, 12, 9)):
                data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS)

        assert mock_benchmark_cache.get_benchmark_data.call_count == 2

    def test_bulk_attaches_older_volume_when_a_screener_needs_it(
        self, data_layer, mock_price_cache
    ):
        aapl, young = _make_price_df(days=522), _make_price_df(days=100)
        older = pd.Series([5.0, 6.0], index=pd.to_datetime(["2022-01-03", "2022-01-04"]), name="Volume")
        mock_price_cache.get_many.return_value = {"AAPL": aapl, "MSFT": young}
        mock_price_cache.get_volume_before.side_effect = lambda syms, *_, **__: (
            {"AAPL": older} if "AAPL" in syms else {}
        )

        results = data_layer.prepare_data_bulk(
            ["AAPL", "MSFT"], DataRequirements(needs_prior_5y_volume=True)
        )

        # Mature frames stay bounded by the 2y window + slack; late-start frames
        # (like a young listing or truncated provider frame) get their own query
        # up to their first bar so stored gap bars are not dropped. Each symbol
        # reads no further than the day after its own first bar.
        mature_before = date.today() - timedelta(days=730 - 7)
        assert mock_price_cache.get_volume_before.call_args_list == [
            call({"AAPL": min(mature_before, aapl.index[0].date() + timedelta(days=1))}, period="5y"),
            call({"MSFT": young.index[0].date()}, period="5y"),
        ]
        pd.testing.assert_series_equal(results["AAPL"].prior_volume, older)
        assert results["MSFT"].prior_volume is None

    def test_bulk_cuts_older_volume_at_each_symbols_own_first_bar(
        self, data_layer, mock_price_cache
    ):
        # Frames in one chunk start on different days (a provider frame two
        # sessions early, a cache frame on time); each gets exactly the bars
        # before its own first one, with no gap and no overlap.
        window_start = pd.Timestamp(date.today() - timedelta(days=730))
        days = pd.bdate_range(end=window_start + pd.Timedelta(days=6), periods=40)
        stored = pd.Series(range(40), index=days, name="Volume", dtype="int64")
        early = days[-6]
        on_time = days[days >= window_start][0]
        mock_price_cache.get_many.return_value = {
            "EARLY": _make_price_df(days=504).set_axis(pd.bdate_range(start=early, periods=504)),
            "ONTIME": _make_price_df(days=504).set_axis(pd.bdate_range(start=on_time, periods=504)),
        }
        mock_price_cache.get_volume_before.return_value = {"EARLY": stored, "ONTIME": stored}

        results = data_layer.prepare_data_bulk(
            ["EARLY", "ONTIME"], DataRequirements(needs_prior_5y_volume=True)
        )

        pd.testing.assert_series_equal(results["EARLY"].prior_volume, stored[stored.index < early])
        pd.testing.assert_series_equal(results["ONTIME"].prior_volume, stored[stored.index < on_time])

    def test_bulk_reads_gap_bars_for_late_start_frames_without_widening_mature_bound(
        self, data_layer, mock_price_cache
    ):
        window_start = pd.Timestamp(date.today() - timedelta(days=730))
        mature_start = window_start + pd.Timedelta(days=1)
        late_start = window_start + pd.Timedelta(days=90)
        mature_frame = _make_price_df(days=10)
        mature_frame.index = pd.bdate_range(mature_start, periods=10)
        late_frame = _make_price_df(days=10)
        late_frame.index = pd.bdate_range(late_start, periods=10)
        mock_price_cache.get_many.return_value = {"MATURE": mature_frame, "LATE": late_frame}

        stored_mature = pd.Series(
            [10.0, 20.0],
            index=pd.to_datetime([window_start - pd.Timedelta(days=5), window_start]),
            name="Volume",
        )
        stored_late = pd.Series(
            [30.0, 999.0],
            index=pd.to_datetime([window_start - pd.Timedelta(days=5), window_start + pd.Timedelta(days=45)]),
            name="Volume",
        )

        def fake_get_volume_before(before, period="5y"):
            out = {}
            for sym, bound in before.items():
                series = stored_mature if sym == "MATURE" else stored_late
                sliced = series[series.index < pd.Timestamp(bound)]
                if not sliced.empty:
                    out[sym] = sliced
            return out

        mock_price_cache.get_volume_before.side_effect = fake_get_volume_before

        results = data_layer.prepare_data_bulk(
            ["MATURE", "LATE"], DataRequirements(needs_prior_5y_volume=True)
        )

        assert mock_price_cache.get_volume_before.call_args_list == [
            call({"MATURE": mature_frame.index[0].date() + timedelta(days=1)}, period="5y"),
            call({"LATE": late_frame.index[0].date()}, period="5y"),
        ]
        pd.testing.assert_series_equal(results["MATURE"].prior_volume, stored_mature)
        pd.testing.assert_series_equal(results["LATE"].prior_volume, stored_late)

    def test_bulk_records_a_failed_older_volume_read(self, data_layer, mock_price_cache):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df(days=504)}
        mock_price_cache.get_volume_before.side_effect = RuntimeError("database unavailable")
        requirements = DataRequirements(needs_prior_5y_volume=True)

        result = data_layer.prepare_data_bulk(["AAPL"], requirements)["AAPL"]

        assert result.prior_volume is None
        assert result.fetch_errors["prior_volume"] == "database unavailable"
        with pytest.raises(DataFetchError):
            data_layer.prepare_data_bulk(["AAPL"], requirements, allow_partial=False)

    def test_prepare_data_attaches_older_volume(self, data_layer, mock_price_cache):
        mock_price_cache.get_historical_data.return_value = _make_price_df(days=504)
        older = pd.Series([5.0], index=pd.to_datetime(["2022-01-03"]), name="Volume")
        mock_price_cache.get_volume_before.return_value = {"AAPL": older}

        result = data_layer.prepare_data("AAPL", DataRequirements(needs_prior_5y_volume=True))

        pd.testing.assert_series_equal(result.prior_volume, older)

    def test_bulk_does_not_reuse_a_missing_benchmark(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}
        mock_benchmark_cache.get_benchmark_data.side_effect = [pd.DataFrame(), _make_price_df()]

        first = data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS)["AAPL"]
        second = data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS)["AAPL"]

        assert "benchmark_data" in first.fetch_errors
        assert list(second.benchmark_data.columns) == ["Close"]

    def test_bulk_propagates_resolved_benchmark_metadata_per_market(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        hk_df = _make_price_df(price=280.0)
        us_df = _make_price_df(price=450.0)
        mock_benchmark_cache.get_benchmark_bundle.side_effect = lambda *, market, period: (
            BenchmarkDataBundle(
                market=market,
                period=period,
                benchmark_symbol="^HSI" if market == "HK" else "SPY",
                benchmark_role="primary",
                benchmark_kind="index" if market == "HK" else "etf",
                candidate_symbols=("^HSI", "2800.HK") if market == "HK" else ("SPY", "IVV"),
                data=hk_df if market == "HK" else us_df,
            )
        )
        mock_price_cache.get_many.return_value = {
            "AAPL": _make_price_df(price=180.0),
            "MSFT": _make_price_df(price=190.0),
            "0700.HK": _make_price_df(price=380.0),
            "0005.HK": _make_price_df(price=60.0),
        }

        results = data_layer.prepare_data_bulk(["AAPL", "MSFT", "0700.HK", "0005.HK"], REQUIREMENTS)

        assert results["AAPL"].benchmark_symbol == "SPY"
        assert results["AAPL"].benchmark_candidates == ("SPY", "IVV")
        assert results["0700.HK"].benchmark_symbol == "^HSI"
        assert results["0700.HK"].benchmark_candidates == ("^HSI", "2800.HK")

    def test_bulk_results_preserve_requested_input_key_for_unsuffixed_symbol(
        self, data_layer, mock_price_cache
    ):
        data_layer._resolve_identity = MagicMock(side_effect=[
            MagicMock(
                normalized_symbol="700",
                canonical_symbol="0700.HK",
                market="HK",
                exchange="XHKG",
                currency="HKD",
                timezone="Asia/Hong_Kong",
                local_code="0700",
            )
        ])
        mock_price_cache.get_many.return_value = {"0700.HK": _make_price_df(price=380.0)}

        results = data_layer.prepare_data_bulk(["700"], REQUIREMENTS)

        assert "700" in results
        assert "0700.HK" not in results
        assert results["700"].symbol == "0700.HK"

    def test_bulk_keeps_entries_for_aliases_that_share_same_canonical_symbol(
        self, data_layer, mock_price_cache
    ):
        data_layer._resolve_identity = MagicMock(side_effect=[
            MagicMock(
                normalized_symbol="700",
                canonical_symbol="0700.HK",
                market="HK",
                exchange="XHKG",
                currency="HKD",
                timezone="Asia/Hong_Kong",
                local_code="0700",
            ),
            MagicMock(
                normalized_symbol="0700.HK",
                canonical_symbol="0700.HK",
                market="HK",
                exchange="XHKG",
                currency="HKD",
                timezone="Asia/Hong_Kong",
                local_code="0700",
            ),
        ])
        mock_price_cache.get_many.return_value = {"0700.HK": _make_price_df(price=380.0)}

        results = data_layer.prepare_data_bulk(["700", "0700.HK"], REQUIREMENTS)

        assert set(results.keys()) == {"700", "0700.HK"}
        assert results["700"].symbol == "0700.HK"
        assert results["0700.HK"].symbol == "0700.HK"

    def test_bulk_records_benchmark_error_when_market_benchmark_missing(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        mock_benchmark_cache.get_benchmark_data.return_value = None
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}

        results = data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS)

        assert results["AAPL"].benchmark_data.empty
        assert "benchmark_data" in results["AAPL"].fetch_errors

    def test_bulk_strict_mode_raises_when_market_benchmark_missing(
        self, data_layer, mock_price_cache, mock_benchmark_cache
    ):
        mock_benchmark_cache.get_benchmark_data.return_value = None
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}

        with pytest.raises(DataFetchError) as exc_info:
            data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS, allow_partial=False)

        assert "AAPL/benchmark_data" in exc_info.value.errors

    def test_bulk_batch_only_prices_never_falls_back_to_per_symbol_fetch(
        self, data_layer, mock_price_cache, mock_yfinance,
        mock_fundamentals_cache,
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df(price=180.0)}

        results = data_layer.prepare_data_bulk(
            ["AAPL", "MSFT"],
            REQUIREMENTS,
            batch_only_prices=True,
        )

        assert results["AAPL"].fetch_errors == {}
        assert results["MSFT"].fetch_errors["price_data"] == "No price data returned from batch-only price path"
        assert results["MSFT"].price_data.empty
        mock_yfinance.get_historical_data.assert_not_called()

    @pytest.mark.parametrize("cache_only", [True, False])
    def test_bulk_passes_cache_only_to_the_price_cache(
        self, data_layer, mock_price_cache, cache_only
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}

        data_layer.prepare_data_bulk(["AAPL"], REQUIREMENTS, cache_only=cache_only)

        assert mock_price_cache.get_many.call_args.kwargs["cache_only"] is cache_only

    def test_bulk_cache_only_never_falls_back_to_per_symbol_fetch(
        self, data_layer, mock_price_cache, mock_yfinance,
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df(price=180.0)}

        results = data_layer.prepare_data_bulk(
            ["AAPL", "MSFT"], REQUIREMENTS, cache_only=True,
        )

        assert "price_data" in results["MSFT"].fetch_errors
        assert results["MSFT"].price_data.empty
        mock_yfinance.get_historical_data.assert_not_called()


GROWTH_REQUIREMENTS = DataRequirements(
    price_period="2y",
    needs_fundamentals=True,
    needs_quarterly_growth=True,
)


@pytest.mark.parametrize(
    ("eps_growth_qq", "expected"),
    [(0.0, 0.0), (None, 12.0)],
)
class TestQuarterlyEpsGrowth:
    """A reported 0% quarterly EPS growth is kept, not replaced by the fallback."""

    @staticmethod
    def _fundamentals(eps_growth_qq):
        return {**FUNDAMENTALS, "eps_growth_qq": eps_growth_qq, "eps_growth_quarterly": 12.0}

    def test_prepare_data(
        self, data_layer, mock_price_cache, mock_fundamentals_cache, eps_growth_qq, expected,
    ):
        mock_price_cache.get_historical_data.return_value = _make_price_df()
        mock_fundamentals_cache.get_fundamentals.return_value = self._fundamentals(eps_growth_qq)

        result = data_layer.prepare_data("AAPL", GROWTH_REQUIREMENTS)

        assert result.quarterly_growth["eps_growth_qq"] == expected

    def test_prepare_data_bulk(
        self, data_layer, mock_price_cache, mock_fundamentals_cache, eps_growth_qq, expected,
    ):
        mock_price_cache.get_many.return_value = {"AAPL": _make_price_df()}
        mock_fundamentals_cache.get_many.return_value = {"AAPL": self._fundamentals(eps_growth_qq)}

        results = data_layer.prepare_data_bulk(["AAPL"], GROWTH_REQUIREMENTS)

        assert results["AAPL"].quarterly_growth["eps_growth_qq"] == expected


# ===================================================================
# Class 7: Adapter delegation
# ===================================================================

class TestAdapterDelegation:
    """DataPrepStockDataProvider correctly delegates to DataPreparationLayer."""

    def test_adapter_delegates_prepare_data(self):
        with patch.object(DataPreparationLayer, "prepare_data") as mock_pd:
            mock_pd.return_value = MagicMock(spec=StockData)
            adapter = DataPrepStockDataProvider(
                cache_bundle=MagicMock(
                    price=MagicMock(),
                    benchmark=MagicMock(),
                    fundamentals=MagicMock(),
                )
            )
            adapter.prepare_data("AAPL", REQUIREMENTS)

            mock_pd.assert_called_once_with("AAPL", REQUIREMENTS, allow_partial=True)

    def test_adapter_delegates_prepare_data_bulk(self):
        with patch.object(DataPreparationLayer, "prepare_data_bulk") as mock_pdb:
            mock_pdb.return_value = {}
            adapter = DataPrepStockDataProvider(
                cache_bundle=MagicMock(
                    price=MagicMock(),
                    benchmark=MagicMock(),
                    fundamentals=MagicMock(),
                )
            )
            adapter.prepare_data_bulk(["AAPL", "MSFT"], REQUIREMENTS)

            mock_pdb.assert_called_once_with(
                ["AAPL", "MSFT"],
                REQUIREMENTS,
                allow_partial=True,
                batch_only_prices=False,
                batch_only_fundamentals=False,
                cache_only=False,
            )

    def test_adapter_delegates_prepare_data_bulk_batch_only_flags(self):
        with patch.object(DataPreparationLayer, "prepare_data_bulk") as mock_pdb:
            mock_pdb.return_value = {}
            adapter = DataPrepStockDataProvider(
                cache_bundle=MagicMock(
                    price=MagicMock(),
                    benchmark=MagicMock(),
                    fundamentals=MagicMock(),
                )
            )
            adapter.prepare_data_bulk(
                ["AAPL", "MSFT"],
                REQUIREMENTS,
                batch_only_prices=True,
                batch_only_fundamentals=True,
                cache_only=True,
            )

            mock_pdb.assert_called_once_with(
                ["AAPL", "MSFT"],
                REQUIREMENTS,
                allow_partial=True,
                batch_only_prices=True,
                batch_only_fundamentals=True,
                cache_only=True,
            )

    def test_adapter_forwards_allow_partial(self):
        with patch.object(DataPreparationLayer, "prepare_data") as mock_pd:
            mock_pd.return_value = MagicMock(spec=StockData)
            adapter = DataPrepStockDataProvider(
                cache_bundle=MagicMock(
                    price=MagicMock(),
                    benchmark=MagicMock(),
                    fundamentals=MagicMock(),
                )
            )
            adapter.prepare_data("AAPL", REQUIREMENTS, allow_partial=False)

            mock_pd.assert_called_once_with("AAPL", REQUIREMENTS, allow_partial=False)

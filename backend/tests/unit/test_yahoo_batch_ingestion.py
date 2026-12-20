from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
import pandas as pd
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.services.cache.redis_codec import encode_frame
from app.domain.providers.data_plan import (
    DATASET_PRICES,
    PLAN_VERSION,
    PROVIDER_AKSHARE,
    PROVIDER_BAOSTOCK,
    PROVIDER_SINA,
    PROVIDER_YFINANCE,
    ProviderDataPlan,
    ProviderPlanStep,
)
from app.config import settings
from app.services.provider_adapters.price_plan_executor import PriceProviderPlanExecutor
from app.database import Base
from app.models.stock import StockPrice
from app.models.stock_universe import (
    StockUniverse,
    UNIVERSE_STATUS_ACTIVE,
    UNIVERSE_STATUS_INACTIVE_NO_DATA,
)
import app.services.bulk_data_fetcher as bulk_data_fetcher_module
import app.services.provider_adapters.price_plan_executor as price_plan_executor_module
from app.services.bulk_data_fetcher import BulkDataFetcher
from app.services.price_cache_service import PriceCacheService
from app.tasks.cache_tasks import (
    _force_refresh_stale_intraday_impl,
    _track_symbol_failures,
    cleanup_old_price_data,
)


def _patch_cache_tasks_session_factory(monkeypatch, module, testing_session_local):
    if hasattr(module, "get_session_factory"):
        monkeypatch.setattr(module, "get_session_factory", lambda: testing_session_local)
    else:
        monkeypatch.setattr(module, "SessionLocal", testing_session_local)


def _price_df(day: date, close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [close - 1],
            "High": [close + 1],
            "Low": [close - 2],
            "Close": [close],
            "Adj Close": [close - 0.5],
            "Volume": [1_000_000],
        },
        index=pd.to_datetime([day]),
    )


def _success_result(symbol: str) -> dict:
    return {
        "symbol": symbol,
        "price_data": _price_df(date(2026, 3, 18), 100.0),
        "info": None,
        "fundamentals": None,
        "has_error": False,
        "error": None,
    }


class _FakePipeline:
    def __init__(self, results):
        self._results = results
        self.keys = []

    def get(self, key):
        self.keys.append(key)
        return self

    def execute(self, raise_on_error=True):
        return list(self._results)


class _FakeRedis:
    def __init__(self, results):
        self._results = results
        self.pipeline_instance = None

    def pipeline(self):
        self.pipeline_instance = _FakePipeline(self._results)
        return self.pipeline_instance


def test_fetch_batch_prices_uses_required_yfinance_flags(monkeypatch):
    captured = {}

    def fake_download(**kwargs):
        captured.update(kwargs)
        return _price_df(date(2026, 3, 18), 100.0)

    import app.services.bulk_data_fetcher as module

    monkeypatch.setattr(module.yf, "download", fake_download)

    fetcher = BulkDataFetcher()
    results = fetcher.fetch_batch_prices(["AAPL"], period="1y")

    assert results["AAPL"]["has_error"] is False
    assert captured["threads"] is False
    assert captured["progress"] is False
    assert captured["group_by"] == "ticker"
    assert captured["auto_adjust"] is False
    assert captured["actions"] is True


def test_bulk_data_fetcher_reuses_fallback_rate_limiter():
    fetcher_one = BulkDataFetcher()
    fetcher_two = BulkDataFetcher()

    assert fetcher_one._rate_limiter is fetcher_two._rate_limiter


def test_fetch_price_batch_with_retries_degrades_batch_size(monkeypatch):
    fetcher = BulkDataFetcher()
    calls = []
    sleeps = []
    symbols = [f"SYM{i}" for i in range(60)]

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        calls.append(list(batch_symbols))
        if len(calls) == 1:
            return {
                symbol: {
                    "symbol": symbol,
                    "price_data": None,
                    "info": None,
                    "fundamentals": None,
                    "has_error": True,
                    "error": "429 rate limited",
                }
                for symbol in batch_symbols
            }
        return {symbol: _success_result(symbol) for symbol in batch_symbols}

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", lambda seconds: sleeps.append(seconds))

    results = fetcher._fetch_price_batch_with_retries(
        symbols,
        period="2y",
        initial_batch_size=100,
    )

    assert len(results) == len(symbols)
    assert calls[0] == symbols
    assert len(calls[1]) == 50
    assert len(calls[2]) == 10
    assert sleeps == [30]


# Retry sub-batches wait on the rate limiter; these tests record backoff sleeps only.
_NO_PACING = SimpleNamespace(wait=lambda *a, **k: None, wait_for_market=lambda *a, **k: None)


def test_fetch_price_batch_with_retries_uses_in_market_backoff(monkeypatch):
    """IN passes through RateBudgetPolicy backoff (base_s=60, factor=2.0,
    max_s=600) so its retry waits land at 60/120/240s instead of the legacy
    30/60/120s schedule applied to shared/unmarked callers."""
    fetcher = BulkDataFetcher(rate_limiter=_NO_PACING)
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}.NS" for i in range(60)]

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        calls.append(list(batch_symbols))
        return {
            symbol: {
                "symbol": symbol,
                "price_data": None,
                "info": None,
                "fundamentals": None,
                "has_error": True,
                "error": "429 Too Many Requests",
            }
            for symbol in batch_symbols
        }

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", lambda seconds: sleeps.append(seconds))

    fetcher._fetch_price_batch_with_retries(
        symbols,
        period="2y",
        initial_batch_size=50,
        market="IN",
    )

    assert sleeps == [60, 120, 240]


def test_fetch_price_batch_with_retries_does_not_retry_permanent_no_data(monkeypatch):
    fetcher = BulkDataFetcher()
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = ["7203.T", "6758.T", "9984.T"]

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        calls.append(list(batch_symbols))
        return {
            symbol: {
                "symbol": symbol,
                "price_data": None,
                "info": None,
                "fundamentals": None,
                "has_error": True,
                "error": "YFPricesMissingError('possibly delisted; no price data found')",
            }
            for symbol in batch_symbols
        }

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", lambda seconds: sleeps.append(seconds))

    results = fetcher._fetch_price_batch_with_retries(
        symbols,
        period="2y",
        initial_batch_size=50,
        market="JP",
    )

    assert calls == [symbols]
    assert sleeps == []
    assert set(results) == set(symbols)


def _rate_limited_result(symbol: str) -> dict:
    return {
        "symbol": symbol,
        "price_data": None,
        "info": None,
        "fundamentals": None,
        "has_error": True,
        "error": "429 rate limited",
    }


def _scripted_fetch(calls: list[list[str]], failing_by_call: list[set[str]]):
    """Fake ``fetch_batch_prices``: call N fails the symbols in failing_by_call[N]."""

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        call_index = min(len(calls), len(failing_by_call) - 1)
        calls.append(list(batch_symbols))
        failing = failing_by_call[call_index]
        return {
            symbol: _rate_limited_result(symbol) if symbol in failing else _success_result(symbol)
            for symbol in batch_symbols
        }

    return fake_fetch_batch_prices


def test_fetch_price_batch_with_retries_refetches_only_failed_symbols(monkeypatch):
    """#493: 150 symbols, 40 transient failures, then recovery = 190 symbol attempts."""
    fetcher = BulkDataFetcher()
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}" for i in range(150)]
    failed_first = set(symbols[:40])
    monkeypatch.setattr(
        fetcher, "fetch_batch_prices", _scripted_fetch(calls, [failed_first, set()])
    )
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", sleeps.append)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=150
    )

    assert sum(len(batch) for batch in calls) == 190
    assert calls == [symbols, symbols[:40]]
    assert sleeps == [30]
    assert set(results) == set(symbols)
    assert all(results[symbol]["has_error"] is False for symbol in symbols)


def test_fetch_price_batch_with_retries_keeps_successes_when_retries_exhaust(monkeypatch):
    fetcher = BulkDataFetcher(rate_limiter=_NO_PACING)
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}" for i in range(150)]
    always_failing = set(symbols[:40])
    monkeypatch.setattr(fetcher, "fetch_batch_prices", _scripted_fetch(calls, [always_failing]))
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", sleeps.append)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=150
    )

    assert sleeps == [30, 60, 120]
    retried = {symbol for batch in calls[1:] for symbol in batch}
    assert retried == always_failing
    assert set(results) == set(symbols)
    assert all(results[symbol]["has_error"] is False for symbol in symbols[40:])
    assert all(results[symbol]["has_error"] is True for symbol in always_failing)


def test_fetch_price_batch_with_retries_rates_only_retried_symbols(monkeypatch):
    """10 of 40 retried symbols still failing is 25%: retry again, even though
    it is under 7% of the full batch, so retained successes cannot mask an outage."""
    fetcher = BulkDataFetcher()
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}" for i in range(150)]
    monkeypatch.setattr(
        fetcher,
        "fetch_batch_prices",
        _scripted_fetch(calls, [set(symbols[:40]), set(symbols[:10]), set()]),
    )
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", sleeps.append)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=150
    )

    assert calls == [symbols, symbols[:40], symbols[:10]]
    assert sleeps == [30, 60]
    assert all(results[symbol]["has_error"] is False for symbol in symbols)


def test_fetch_price_batch_with_retries_retries_symbols_the_provider_omitted(monkeypatch):
    """Omissions alone (no rate-limit errors in the batch) still drive a retry."""
    fetcher = BulkDataFetcher()
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}" for i in range(30)]
    omitted = set(symbols[:10])

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        calls.append(list(batch_symbols))
        return {
            symbol: _success_result(symbol)
            for symbol in batch_symbols
            if len(calls) > 1 or symbol not in omitted
        }

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", sleeps.append)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=50
    )

    assert calls == [symbols, symbols[:10]]
    assert sleeps == [30]
    assert all(results[symbol]["has_error"] is False for symbol in symbols)


def test_fetch_price_batch_with_retries_skips_terminal_and_reports_missing(monkeypatch):
    """No-price-data results are terminal; a symbol the provider omits is
    still reported, and retried as a transient failure."""
    fetcher = BulkDataFetcher()
    calls: list[list[str]] = []
    sleeps: list[float] = []
    symbols = [f"SYM{i}" for i in range(30)]
    delisted, omitted = "SYM0", "SYM1"
    rate_limited = set(symbols[2:10])

    def fake_fetch_batch_prices(batch_symbols, period="2y"):
        calls.append(list(batch_symbols))
        results = {}
        for symbol in batch_symbols:
            if symbol == delisted:
                results[symbol] = {
                    **_rate_limited_result(symbol),
                    "error": "YFPricesMissingError('possibly delisted; no price data found')",
                    "error_kind": "no_price_data",
                }
            elif symbol == omitted:
                continue
            elif len(calls) == 1 and symbol in rate_limited:
                results[symbol] = _rate_limited_result(symbol)
            else:
                results[symbol] = _success_result(symbol)
        return results

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)
    monkeypatch.setattr("app.services.bulk_data_fetcher.time.sleep", sleeps.append)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=50
    )

    assert delisted not in {symbol for batch in calls[1:] for symbol in batch}
    assert omitted in calls[1]
    assert set(results) == set(symbols)
    assert results[delisted]["error_kind"] == "no_price_data"
    assert results[omitted]["has_error"] is True
    assert all(results[symbol]["has_error"] is False for symbol in rate_limited)


def test_fetch_batch_prices_tags_yfinance_missing_price_errors(monkeypatch):
    import app.services.bulk_data_fetcher as module

    symbols = ["7203.T", "6758.T"]
    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)

    def fake_download(**kwargs):
        assert kwargs["tickers"] == symbols
        module.yf.shared._ERRORS.update(
            {
                "7203.T": "YFPricesMissingError('possibly delisted; no price data found')",
                "6758.T": 'No data found, symbol may be delisted',
            }
        )
        return pd.DataFrame()

    monkeypatch.setattr(module.yf, "download", fake_download)

    results = BulkDataFetcher().fetch_batch_prices(symbols, period="2y")

    assert results["7203.T"]["error_kind"] == "no_price_data"
    assert "possibly delisted" in results["7203.T"]["error"]
    assert results["6758.T"]["error_kind"] == "no_price_data"


def test_fetch_batch_prices_short_circuits_zero_prefixed_jp_symbols(monkeypatch):
    import app.services.bulk_data_fetcher as module

    symbols = ["0130.T", "0246.T"]
    calls = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        return pd.DataFrame()

    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)
    monkeypatch.setattr(module.yf, "download", fake_download)

    results = BulkDataFetcher().fetch_batch_prices(symbols, period="2y")

    assert calls == []
    assert {results[symbol]["error_kind"] for symbol in symbols} == {"no_price_data"}
    assert "zero-prefixed" in results["0130.T"]["error"]


def test_fetch_batch_prices_preserves_invalid_jp_result_in_mixed_multi_symbol_batch(monkeypatch):
    import app.services.bulk_data_fetcher as module

    def fake_download(**kwargs):
        assert kwargs["tickers"] == ["7203.T", "6758.T"]
        return pd.concat(
            {
                "7203.T": _price_df(date(2026, 3, 18), 100.0),
                "6758.T": _price_df(date(2026, 3, 18), 200.0),
            },
            axis=1,
        )

    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)
    monkeypatch.setattr(module.yf, "download", fake_download)

    results = BulkDataFetcher().fetch_batch_prices(
        ["0130.T", "7203.T", "6758.T"],
        period="2y",
    )

    assert results["0130.T"]["error_kind"] == "no_price_data"
    assert "zero-prefixed" in results["0130.T"]["error"]
    assert results["7203.T"]["has_error"] is False
    assert results["6758.T"]["has_error"] is False


def test_fetch_batch_prices_flattens_single_symbol_multiindex_columns(monkeypatch):
    # yfinance 0.2.66 returns (ticker, field) columns even for one ticker, e.g.
    # a trailing ^N225 batch; left as-is, every OHLC consumer saw no rows.
    import app.services.bulk_data_fetcher as module

    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)
    monkeypatch.setattr(
        module.yf,
        "download",
        lambda **kwargs: pd.concat({"^N225": _price_df(date(2026, 9, 29), 65481.0)}, axis=1),
    )

    results = BulkDataFetcher().fetch_batch_prices(["^N225"], period="5d")

    assert results["^N225"]["price_data"]["Close"].tolist() == [65481.0]


def test_fetch_price_batch_with_retries_does_not_retry_zero_prefixed_jp_empty_batch(monkeypatch):
    import app.services.bulk_data_fetcher as module

    fetcher = BulkDataFetcher()
    symbols = ["0130.T", "0246.T"]
    calls = []
    sleeps = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        return pd.DataFrame()

    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)
    monkeypatch.setattr(module.yf, "download", fake_download)
    monkeypatch.setattr(
        "app.services.bulk_data_fetcher.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    results = fetcher._fetch_price_batch_with_retries(
        symbols,
        period="2y",
        initial_batch_size=50,
        market="JP",
    )

    assert calls == []
    assert sleeps == []
    assert {results[symbol]["error_kind"] for symbol in symbols} == {"no_price_data"}


def test_fetch_price_batch_with_retries_ignores_invalid_jp_symbols_in_retry_rate(monkeypatch):
    import app.services.bulk_data_fetcher as module

    fetcher = BulkDataFetcher()
    symbols = ["0130.T", "7203.T"]
    calls = []
    sleeps = []

    def fake_download(**kwargs):
        calls.append(list(kwargs["tickers"]))
        if len(calls) == 1:
            return pd.DataFrame()
        return _price_df(date(2026, 3, 18), 100.0)

    monkeypatch.setattr(module.yf.shared, "_ERRORS", {}, raising=False)
    monkeypatch.setattr(module.yf, "download", fake_download)
    monkeypatch.setattr(
        "app.services.bulk_data_fetcher.time.sleep",
        lambda seconds: sleeps.append(seconds),
    )

    results = fetcher._fetch_price_batch_with_retries(
        symbols,
        period="2y",
        initial_batch_size=50,
        market="JP",
    )

    assert calls == [["7203.T"], ["7203.T"]]
    assert sleeps == [60]
    assert results["0130.T"]["error_kind"] == "no_price_data"
    assert results["7203.T"]["has_error"] is False


def test_fetch_price_batch_with_retries_keeps_legacy_schedule_without_market():
    """When no market is supplied (legacy shared callers), the retry schedule
    stays at the original 30/60/120s so we don't slow down code paths that
    haven't migrated to the per-market policy yet."""
    fetcher = BulkDataFetcher()
    schedule = fetcher.price_batch_backoff_schedule(None)
    assert schedule == (30, 60, 120)


def test_fetch_price_batch_with_retries_us_market_keeps_legacy_schedule():
    """US base_s=30 preserves the legacy retry schedule for the largest
    market so this change is conservative for the hot path."""
    fetcher = BulkDataFetcher()
    schedule = fetcher.price_batch_backoff_schedule("US")
    assert schedule == (30, 60, 120)


def test_fetch_prices_in_batches_delays_growth_until_cooldown_expires(monkeypatch):
    fetcher = BulkDataFetcher()
    observed_batch_sizes = []

    def fake_fetch_price_batch_with_retries(
        batch_symbols,
        *,
        period,
        initial_batch_size,
        market=None,
    ):
        _ = period
        _ = market
        observed_batch_sizes.append(initial_batch_size)
        if len(observed_batch_sizes) == 1:
            return {
                symbol: {
                    "symbol": symbol,
                    "price_data": None,
                    "info": None,
                    "fundamentals": None,
                    "has_error": True,
                    "error": "429 rate limited",
                }
                for symbol in batch_symbols
            }
        if len(observed_batch_sizes) == 2:
            results = {symbol: _success_result(symbol) for symbol in batch_symbols}
            for symbol in batch_symbols[:2]:
                results[symbol] = {
                    "symbol": symbol,
                    "price_data": None,
                    "info": None,
                    "fundamentals": None,
                    "has_error": True,
                    "error": "429 rate limited",
                }
            return results
        return {symbol: _success_result(symbol) for symbol in batch_symbols}

    class _StubRateLimiter:
        @staticmethod
        def wait(*args, **kwargs):
            return None

    monkeypatch.setattr(
        fetcher,
        "_fetch_price_batch_with_retries",
        fake_fetch_price_batch_with_retries,
    )
    monkeypatch.setattr(fetcher, "_rate_limiter", _StubRateLimiter())
    monkeypatch.setattr("app.services.bulk_data_fetcher.settings.yfinance_batch_rate_limit_interval", 0)

    symbols = [f"SYM{i}" for i in range(550)]
    fetcher.fetch_prices_in_batches(symbols, period="2y", start_batch_size=100)

    assert observed_batch_sizes[:8] == [100, 50, 50, 50, 50, 50, 50, 75]


def test_fetch_prices_in_batches_shrinks_on_attempted_transient_failures(monkeypatch):
    fetcher = BulkDataFetcher()
    observed_batch_sizes = []
    breaker = MagicMock()
    breaker.acquire_probe.return_value = ("closed", "")

    def fake_fetch_price_batch_with_retries(batch_symbols, *, period, initial_batch_size, market=None):
        _ = period
        _ = market
        observed_batch_sizes.append(initial_batch_size)
        if len(observed_batch_sizes) == 1:
            results = {}
            for symbol in batch_symbols:
                if symbol.startswith("0"):
                    results[symbol] = fetcher._build_error_result(
                        symbol,
                        "JP local code is zero-prefixed",
                        error_kind="no_price_data",
                    )
                else:
                    results[symbol] = fetcher._build_error_result(
                        symbol,
                        "429 rate limited",
                        error_kind="rate_limit",
                    )
            return results
        return {symbol: _success_result(symbol) for symbol in batch_symbols}

    class _StubRateLimiter:
        @staticmethod
        def wait(*args, **kwargs):
            return None

        @staticmethod
        def wait_for_market(*args, **kwargs):
            return None

    invalid_symbols = [f"{index:04d}.T" for index in range(1, 50)]
    symbols = [*invalid_symbols, *[f"SYM{index}" for index in range(60)]]

    monkeypatch.setattr(fetcher, "_fetch_price_batch_with_retries", fake_fetch_price_batch_with_retries)
    monkeypatch.setattr(fetcher, "_rate_limiter", _StubRateLimiter())
    monkeypatch.setattr(
        "app.services.provider_circuit_breaker.get_circuit_breaker",
        lambda: breaker,
    )

    results = fetcher._fetch_yfinance_prices_in_batches(
        symbols,
        period="2y",
        start_batch_size=50,
        market="JP",
    )

    assert observed_batch_sizes[:2] == [50, 25]
    assert results["0001.T"]["error_kind"] == "no_price_data"
    breaker.record_429.assert_called_once_with("yfinance", "JP", probe_token="")


def test_fetch_prices_in_batches_ignores_invalid_only_batches_for_growth(monkeypatch):
    fetcher = BulkDataFetcher()
    observed_batches: list[tuple[list[str], int]] = []
    waits: list[tuple[tuple, dict]] = []
    breaker = MagicMock()
    breaker.acquire_probe.return_value = ("closed", "")

    def fake_fetch_price_batch_with_retries(
        batch_symbols,
        *,
        period,
        initial_batch_size,
        market=None,
    ):
        _ = period
        _ = market
        observed_batches.append((list(batch_symbols), initial_batch_size))
        if all(symbol.startswith("0") for symbol in batch_symbols):
            return {
                symbol: fetcher._build_error_result(
                    symbol,
                    "JP local code is zero-prefixed",
                    error_kind="no_price_data",
                )
                for symbol in batch_symbols
            }
        return {symbol: _success_result(symbol) for symbol in batch_symbols}

    class _StubRateLimiter:
        @staticmethod
        def wait(*args, **kwargs):
            return None

        def wait_for_market(self, *args, **kwargs):
            waits.append((args, kwargs))
            return None

    invalid_symbols = [f"{index:04d}.T" for index in range(1, 126)]
    valid_symbols = [f"SYM{index}" for index in range(25)]

    monkeypatch.setattr(
        fetcher,
        "_fetch_price_batch_with_retries",
        fake_fetch_price_batch_with_retries,
    )
    monkeypatch.setattr(fetcher, "_rate_limiter", _StubRateLimiter())
    monkeypatch.setattr(
        "app.services.provider_circuit_breaker.get_circuit_breaker",
        lambda: breaker,
    )

    results = fetcher._fetch_yfinance_prices_in_batches(
        [*invalid_symbols, *valid_symbols],
        period="2y",
        start_batch_size=25,
        market="JP",
    )

    assert observed_batches == [(valid_symbols, 25)]
    assert waits == []
    assert results["0001.T"]["error_kind"] == "no_price_data"
    valid_batch_sizes = [
        batch_size
        for batch_symbols, batch_size in observed_batches
        if batch_symbols[0].startswith("SYM")
    ]
    assert valid_batch_sizes == [25]
    breaker.record_success.assert_called_once_with("yfinance", "JP", probe_token="")


def test_fetch_prices_in_batches_uses_krx_first_for_korea(monkeypatch):
    price_frame = _price_df(date(2026, 4, 29), 105.0)
    krx_service = MagicMock()
    krx_service.daily_ohlcv_dataframe.return_value = price_frame
    fetcher = BulkDataFetcher(krx_price_service=krx_service)
    yahoo_fallback = MagicMock(return_value={})
    monkeypatch.setattr(fetcher, "_fetch_yfinance_prices_in_batches", yahoo_fallback)

    results = fetcher.fetch_prices_in_batches(["005930.KS"], period="7d", market="KR")

    krx_service.daily_ohlcv_dataframe.assert_called_once_with("005930", period="7d")
    yahoo_fallback.assert_not_called()
    assert results["005930.KS"]["provider"] == "krx"
    assert results["005930.KS"]["price_data"].equals(price_frame)


def test_fetch_prices_in_batches_falls_back_to_yahoo_for_krx_misses(monkeypatch):
    price_frame = _price_df(date(2026, 4, 29), 105.0)
    krx_service = MagicMock()
    krx_service.daily_ohlcv_dataframe.side_effect = [price_frame, None]
    fetcher = BulkDataFetcher(krx_price_service=krx_service)

    def fake_yahoo(
        symbols,
        *,
        period,
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        del start_batch_size, progress_callback
        assert symbols == ["091990.KQ"]
        assert period == "7d"
        assert market == "KR"
        return {"091990.KQ": _success_result("091990.KQ")}

    monkeypatch.setattr(fetcher, "_fetch_yfinance_prices_in_batches", fake_yahoo)

    results = fetcher.fetch_prices_in_batches(
        ["005930.KS", "091990.KQ"],
        period="7d",
        market="KR",
    )

    assert results["005930.KS"]["provider"] == "krx"
    assert results["091990.KQ"]["has_error"] is False
    assert results["091990.KQ"]["provider"] == "yfinance"
    assert results["091990.KQ"]["fallback_from"] == "krx"
    assert results["091990.KQ"]["primary_provider_failed"] is True
    assert results["091990.KQ"]["primary_provider_error"] == "KRX returned empty price data"


def test_fetch_prices_in_batches_uses_price_plan_registry_for_routing(monkeypatch):
    fetcher = BulkDataFetcher()
    plan = ProviderDataPlan(
        market="KR",
        dataset=DATASET_PRICES,
        steps=(ProviderPlanStep(PROVIDER_YFINANCE, batch_size=37),),
        version="test-plan",
    )

    class _Registry:
        def plan_for(self, market, dataset, *, mic=None):
            assert market == "KR"
            assert dataset == DATASET_PRICES
            assert mic is None
            return plan

    monkeypatch.setattr(
        price_plan_executor_module,
        "provider_data_plan_registry",
        _Registry(),
        raising=False,
    )

    calls = []

    def fake_yahoo(
        symbols,
        *,
        period,
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        del progress_callback
        calls.append(
            {
                "symbols": list(symbols),
                "period": period,
                "start_batch_size": start_batch_size,
                "market": market,
            }
        )
        return {symbol: _success_result(symbol) for symbol in symbols}

    monkeypatch.setattr(fetcher, "_fetch_yfinance_prices_in_batches", fake_yahoo)

    results = fetcher.fetch_prices_in_batches(["005930.KS"], period="7d", market="KR")

    assert calls == [
        {
            "symbols": ["005930.KS"],
            "period": "7d",
            "start_batch_size": 37,
            "market": "KR",
        }
    ]
    assert results["005930.KS"]["provider_data_plan"] == plan.provenance_metadata()


def test_fetch_prices_in_batches_attaches_price_plan_provenance(monkeypatch):
    fetcher = BulkDataFetcher()

    def fake_yahoo(
        symbols,
        *,
        period,
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        del start_batch_size, market, progress_callback
        return {symbol: _success_result(symbol) for symbol in symbols}

    monkeypatch.setattr(fetcher, "_fetch_yfinance_prices_in_batches", fake_yahoo)
    repaired_markets = []
    monkeypatch.setattr(
        PriceProviderPlanExecutor,
        "_repair_latest_sessions_from_sina",
        staticmethod(lambda results, *, market: repaired_markets.append(market)),
    )

    results = fetcher.fetch_prices_in_batches(["0700.HK"], period="7d", market="HK")

    assert repaired_markets == ["HK"]
    assert results["0700.HK"]["provider_data_plan"] == {
        "version": PLAN_VERSION,
        "dataset": DATASET_PRICES,
        "market": "HK",
        "mic": None,
        "providers": [PROVIDER_YFINANCE, PROVIDER_SINA],
    }


def test_default_market_price_plan_repairs_latest_session_as_us(monkeypatch):
    fetcher = BulkDataFetcher()
    monkeypatch.setattr(
        fetcher,
        "_fetch_yfinance_prices_in_batches",
        lambda symbols, **kwargs: {symbol: _success_result(symbol) for symbol in symbols},
    )
    repaired_markets = []
    monkeypatch.setattr(
        PriceProviderPlanExecutor,
        "_repair_latest_sessions_from_yahoo_quote",
        lambda self, results, *, market: repaired_markets.append(market),
    )

    fetcher.fetch_prices_in_batches(["SPY"], period="7d", market=None)

    assert repaired_markets == ["US"]


def test_cn_bjse_price_plan_disables_yahoo_fallback(monkeypatch):
    fetcher = BulkDataFetcher()
    monkeypatch.setattr(
        fetcher,
        "_fetch_cn_price_batch",
        lambda symbols, *, period, progress_callback=None: {
            "920118.BJ": fetcher._build_error_result(
                "920118.BJ",
                "CN providers returned empty price data",
            )
        },
    )
    yahoo_fallback = MagicMock(return_value={})
    monkeypatch.setattr(fetcher, "_fetch_yfinance_prices_in_batches", yahoo_fallback)

    results = fetcher.fetch_prices_in_batches(["920118.BJ"], period="7d", market="CN")

    yahoo_fallback.assert_not_called()
    assert results["920118.BJ"]["provider_data_plan"] == {
        "version": PLAN_VERSION,
        "dataset": DATASET_PRICES,
        "market": "CN",
        "mic": "XBSE",
        "providers": [PROVIDER_AKSHARE, PROVIDER_BAOSTOCK],
    }


def test_price_cache_fetch_direct_historical_data_prefers_krx_for_korea(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=MagicMock())
    price_frame = _price_df(date(2026, 4, 29), 105.0)
    monkeypatch.setattr(
        service,
        "_fetch_kr_historical_data",
        lambda symbol, *, period: price_frame,
    )

    result = service._fetch_direct_historical_data("005930.KS", period="7d")

    assert result is price_frame


def test_price_cache_reads_krx_prices_for_lettered_codes_only_when_valid(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=MagicMock())
    krx_frame = _price_df(date(2026, 12, 18), 7080.0)
    yahoo_frame = _price_df(date(2026, 12, 18), 7120.0)
    krx_codes = []

    def krx_prices(_self, local_code, *, period):
        krx_codes.append(local_code)
        return krx_frame

    monkeypatch.setattr(
        "app.services.kr_market_data_service.KrxPriceService.daily_ohlcv_dataframe", krx_prices
    )
    monkeypatch.setattr(
        "app.services.yfinance_service.YFinanceService.get_historical_data",
        lambda *_args, **_kwargs: yahoo_frame,
    )

    assert service._fetch_direct_historical_data("0001A0.KQ", period="7d") is krx_frame
    assert service._fetch_direct_historical_data("0001O0.KQ", period="7d") is yahoo_frame
    assert krx_codes == ["0001A0"]


def test_price_cache_bulk_fallback_passes_market_to_batch_fetcher(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="005930.KS",
            name="Samsung Electronics",
            market="KR",
            exchange="KOSPI",
            currency="KRW",
            timezone="Asia/Seoul",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
        )
    )
    db.commit()
    db.close()

    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    stored = []
    monkeypatch.setattr(
        service,
        "store_batch_in_cache",
        lambda payload, also_store_db=True, market=None, **_kwargs: stored.append((list(payload), market)) or len(payload),
    )
    calls = []
    price_frame = _price_df(date(2026, 4, 29), 105.0)

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, period="2y", start_batch_size=None, market=None):
            calls.append(
                {
                    "symbols": list(symbols),
                    "period": period,
                    "start_batch_size": start_batch_size,
                    "market": market,
                }
            )
            return {
                symbol: {"price_data": price_frame, "has_error": False}
                for symbol in symbols
            }

    import app.services.bulk_data_fetcher as bulk_module

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", lambda: _FakeFetcher())

    result = service._resolve_bulk_fallback(
        ["005930.KS"],
        period="7d",
        calendar_markets={"005930.KS": "KR"},
        expected_by_market={"KR": date(2026, 4, 29)},
        now_et=datetime(2026, 4, 29, 16, 0),
    )

    assert calls == [
        {
            "symbols": ["005930.KS"],
            "period": "7d",
            "start_batch_size": None,
            "market": "KR",
        }
    ]
    assert result["005930.KS"] is price_frame
    assert stored == [(["005930.KS"], "KR")]


def test_price_cache_bulk_fallback_does_not_retry_without_market_on_type_error(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="005930.KS",
            name="Samsung Electronics",
            market="KR",
            exchange="KOSPI",
            currency="KRW",
            timezone="Asia/Seoul",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
        )
    )
    db.commit()
    db.close()

    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    calls = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, period="2y", start_batch_size=None, market=None):
            calls.append({"symbols": list(symbols), "market": market})
            if market == "KR":
                raise TypeError("market adapter boundary failed")
            return {
                symbol: {"price_data": _price_df(date(2026, 4, 29), 105.0), "has_error": False}
                for symbol in symbols
            }

    import app.services.bulk_data_fetcher as bulk_module

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", lambda: _FakeFetcher())

    with pytest.raises(TypeError, match="market adapter boundary failed"):
        service._resolve_bulk_fallback(
            ["005930.KS"],
            period="7d",
            calendar_markets={"005930.KS": "KR"},
        expected_by_market={"KR": date(2026, 4, 29)},
            now_et=datetime(2026, 4, 29, 16, 0),
        )

    assert calls == [{"symbols": ["005930.KS"], "market": "KR"}]


def test_store_in_database_replaces_latest_day_row(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.services.price_cache_service as module

    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    target_day = date(2026, 3, 18)

    db = TestingSessionLocal()
    db.add(
        StockPrice(
            symbol="AAPL",
            date=target_day,
            open=90.0,
            high=91.0,
            low=89.0,
            close=90.5,
            volume=100,
            adj_close=90.5,
        )
    )
    db.commit()
    db.close()

    service._store_in_database("AAPL", _price_df(target_day, 110.0))

    db = TestingSessionLocal()
    rows = db.query(StockPrice).filter(StockPrice.symbol == "AAPL").all()
    assert len(rows) == 1
    assert rows[0].close == 110.0
    assert rows[0].adj_close == 109.5
    db.close()


def test_cleanup_old_price_data_skips_inactive_symbols(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.tasks.cache_tasks as module

    _patch_cache_tasks_session_factory(monkeypatch, module, TestingSessionLocal)

    db = TestingSessionLocal()
    cutoff_candidate = date.today() - timedelta(days=366)

    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="DEAD",
                exchange="NASDAQ",
                is_active=False,
                status=UNIVERSE_STATUS_INACTIVE_NO_DATA,
                status_reason="inactive",
            ),
            StockPrice(
                symbol="AAPL",
                date=cutoff_candidate,
                open=10.0,
                high=10.5,
                low=9.5,
                close=10.0,
                volume=100,
                adj_close=10.0,
            ),
            StockPrice(
                symbol="DEAD",
                date=cutoff_candidate,
                open=20.0,
                high=20.5,
                low=19.5,
                close=20.0,
                volume=100,
                adj_close=20.0,
            ),
        ]
    )
    db.commit()
    db.close()

    monkeypatch.setattr(cleanup_old_price_data, "update_state", lambda *args, **kwargs: None)
    result = cleanup_old_price_data.run(keep_years=1)

    assert result["deleted_rows"] == 1

    db = TestingSessionLocal()
    remaining_symbols = {
        row[0]
        for row in db.query(StockPrice.symbol).all()
    }
    assert remaining_symbols == {"DEAD"}
    db.close()


def test_cleanup_old_price_data_deletes_across_batches_by_symbol_and_date(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.tasks.cache_tasks as module

    _patch_cache_tasks_session_factory(monkeypatch, module, TestingSessionLocal)

    cutoff = date.today() - timedelta(days=365)
    recent = date.today() - timedelta(days=10)
    db = TestingSessionLocal()
    db.add(StockUniverse(symbol="AAPL", exchange="NASDAQ", is_active=True,
                         status=UNIVERSE_STATUS_ACTIVE, status_reason="active"))
    # One more old row than a 10,000-row batch, plus a recent AAPL bar and an old
    # MSFT bar on a shared date: only the old AAPL rows may go.
    old_aapl = [{"symbol": "AAPL", "date": cutoff - timedelta(days=offset), "close": 1.0}
                for offset in range(1, 10_002)]
    db.bulk_insert_mappings(StockPrice, old_aapl + [
        {"symbol": "AAPL", "date": recent, "close": 2.0},
        {"symbol": "MSFT", "date": cutoff - timedelta(days=1), "close": 3.0},
    ])
    db.commit()
    db.close()

    monkeypatch.setattr(cleanup_old_price_data, "update_state", lambda *args, **kwargs: None)
    result = cleanup_old_price_data.run(keep_years=1)

    assert result["deleted_rows"] == 10_001
    db = TestingSessionLocal()
    assert sorted(db.query(StockPrice.symbol, StockPrice.date).all()) == [
        ("AAPL", recent),
        ("MSFT", cutoff - timedelta(days=1)),
    ]
    db.close()


def test_get_many_reloads_after_close_if_redis_meta_marks_intraday_stale(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.services.price_cache_service as module

    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="AAPL",
            exchange="NASDAQ",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    db.commit()
    db.close()

    stale_df = _price_df(date(2026, 3, 18), 100.0)
    fake_redis = _FakeRedis(
        [
            encode_frame(stale_df),
            json.dumps({"needs_refresh_after_close": True}),
        ]
    )

    service = PriceCacheService(redis_client=fake_redis, session_factory=TestingSessionLocal)

    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    monkeypatch.setattr(module, "get_eastern_now", lambda: datetime(2026, 3, 18, 17, 0, 0))
    monkeypatch.setattr(module, "is_market_open", lambda now=None: False)
    monkeypatch.setattr(service, "_get_expected_data_date", lambda market=None: date(2026, 3, 18))
    monkeypatch.setattr(service, "_get_many_from_database", lambda symbols, period, **_kwargs: {"AAPL": (None, None)})
    monkeypatch.setattr(service, "store_batch_in_cache", lambda batch_data, also_store_db=True, market=None, **_kwargs: None)

    fetched_symbols = []

    def fake_fetch(self, symbols, period="2y", start_batch_size=None, market=None):
        assert market == "US"
        fetched_symbols.append(list(symbols))
        return {
            "AAPL": {
                "symbol": "AAPL",
                "price_data": _price_df(date(2026, 3, 18), 200.0),
                "info": None,
                "fundamentals": None,
                "has_error": False,
                "error": None,
            }
        }

    monkeypatch.setattr(BulkDataFetcher, "fetch_prices_in_batches", fake_fetch)

    result = service.get_many(["AAPL"], period="2y")

    assert fetched_symbols == [["AAPL"]]
    assert float(result["AAPL"]["Close"].iloc[-1]) == 200.0


class _ThresholdOnlyPriceCache:
    """All the failure tracker reads from the price cache: no per-symbol Redis counters."""

    SYMBOL_FAILURE_THRESHOLD = 5


_NO_DATA = "Possibly delisted; no data found"


def _universe_rows(monkeypatch, rows):
    """An in-memory universe of (symbol, consecutive_fetch_failures) active rows."""
    import app.tasks.cache_tasks as module

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    _patch_cache_tasks_session_factory(monkeypatch, module, session_factory)
    with session_factory() as db:
        db.add_all(
            StockUniverse(
                symbol=symbol,
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
                consecutive_fetch_failures=failures,
            )
            for symbol, failures in rows
        )
        db.commit()
    return engine, session_factory


def _universe_state(session_factory):
    with session_factory() as db:
        return {
            row.symbol: (row.consecutive_fetch_failures, row.status, row.last_fetch_success_at is not None)
            for row in db.query(StockUniverse)
        }


def test_track_symbol_failures_records_a_large_batch_without_a_savepoint_per_symbol(monkeypatch):
    successes = [f"OK{i}" for i in range(70)]
    failures = [f"BAD{i}" for i in range(70)]
    engine, session_factory = _universe_rows(monkeypatch, [(s, 2) for s in successes + failures])
    savepoints = []
    event.listen(engine, "savepoint", lambda _conn, name: savepoints.append(name))

    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=successes,
        failures=failures,
        failure_details={symbol: "HTTP Error 500" for symbol in failures},
    )

    state = _universe_state(session_factory)
    assert {state[s] for s in successes} == {(0, UNIVERSE_STATUS_ACTIVE, True)}
    assert {state[s] for s in failures} == {(3, UNIVERSE_STATUS_ACTIVE, False)}
    # A PostgreSQL backend caches 64 subtransactions; more overflow to pg_subtrans.
    assert len(savepoints) <= 1


def test_track_symbol_failures_deactivates_no_data_symbols_at_the_threshold(monkeypatch):
    _engine, session_factory = _universe_rows(monkeypatch, [("DEAD", 4), ("SICK", 3), ("FLAKY", 4)])

    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=[],
        failures=["DEAD", "SICK", "FLAKY"],
        failure_details={"DEAD": _NO_DATA, "SICK": _NO_DATA, "FLAKY": "HTTP Error 500"},
    )

    assert _universe_state(session_factory) == {
        "DEAD": (5, UNIVERSE_STATUS_INACTIVE_NO_DATA, False),
        "SICK": (4, UNIVERSE_STATUS_ACTIVE, False),
        "FLAKY": (5, UNIVERSE_STATUS_ACTIVE, False),
    }


def test_track_symbol_failures_isolates_a_row_the_database_cannot_update(monkeypatch):
    engine, session_factory = _universe_rows(monkeypatch, [("AAPL", 2), ("MSFT", 2), ("DEAD", 4)])
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TRIGGER corrupt_msft BEFORE UPDATE ON stock_universe WHEN OLD.symbol = 'MSFT' "
            "BEGIN SELECT RAISE(ABORT, 'database disk image is malformed'); END"
        )

    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=["AAPL", "MSFT"],
        failures=["DEAD"],
        failure_details={"DEAD": _NO_DATA},
    )

    assert _universe_state(session_factory) == {
        "AAPL": (0, UNIVERSE_STATUS_ACTIVE, True),
        "MSFT": (2, UNIVERSE_STATUS_ACTIVE, False),
        "DEAD": (5, UNIVERSE_STATUS_INACTIVE_NO_DATA, False),
    }


def test_track_symbol_failures_normalizes_lowercase_symbols(monkeypatch):
    _engine, session_factory = _universe_rows(monkeypatch, [("AAPL", 2), ("DEAD", 4), ("SICK", 1)])

    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=[" aapl "],
        failures=["dead", "sick"],
        failure_details={"dead": _NO_DATA, "sick": "HTTP Error 500"},
    )

    assert _universe_state(session_factory) == {
        "AAPL": (0, UNIVERSE_STATUS_ACTIVE, True),
        "DEAD": (5, UNIVERSE_STATUS_INACTIVE_NO_DATA, False),
        "SICK": (2, UNIVERSE_STATUS_ACTIVE, False),
    }


def test_track_symbol_failures_mixed_transient_and_no_data_matches_universe_service(
    monkeypatch,
):
    _engine, session_factory = _universe_rows(
        monkeypatch, [("TRANSIENT_THEN_NODATA", 0), ("NODATA_THEN_TRANSIENT", 0)]
    )
    cache = _ThresholdOnlyPriceCache()

    for _ in range(4):
        _track_symbol_failures(
            cache,
            successes=[],
            failures=["TRANSIENT_THEN_NODATA", "NODATA_THEN_TRANSIENT"],
            failure_details={
                "TRANSIENT_THEN_NODATA": "HTTP Error 500",
                "NODATA_THEN_TRANSIENT": _NO_DATA,
            },
        )

    _track_symbol_failures(
        cache,
        successes=[],
        failures=["TRANSIENT_THEN_NODATA", "NODATA_THEN_TRANSIENT"],
        failure_details={
            "TRANSIENT_THEN_NODATA": _NO_DATA,
            "NODATA_THEN_TRANSIENT": "HTTP Error 500",
        },
    )

    assert _universe_state(session_factory) == {
        "TRANSIENT_THEN_NODATA": (5, UNIVERSE_STATUS_INACTIVE_NO_DATA, False),
        "NODATA_THEN_TRANSIENT": (5, UNIVERSE_STATUS_ACTIVE, False),
    }


def test_track_symbol_failures_deduplicates_normalized_symbols_in_both_paths(monkeypatch):
    # Bulk path: duplicate normalized failure increments once (3 -> 4, stays active).
    _engine, session_factory = _universe_rows(monkeypatch, [("AAA", 3)])
    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=[],
        failures=["aaa", " AAA "],
        failure_details={"aaa": _NO_DATA},
    )
    assert _universe_state(session_factory) == {"AAA": (4, UNIVERSE_STATUS_ACTIVE, False)}

    # Corruption fallback path: duplicate normalized failure also increments once (3 -> 4, stays active).
    engine2, session_factory2 = _universe_rows(monkeypatch, [("AAA", 3), ("BAD", 0)])
    with engine2.begin() as conn:
        conn.exec_driver_sql(
            "CREATE TRIGGER corrupt_bad BEFORE UPDATE ON stock_universe WHEN OLD.symbol = 'BAD' "
            "BEGIN SELECT RAISE(ABORT, 'database disk image is malformed'); END"
        )
    _track_symbol_failures(
        _ThresholdOnlyPriceCache(),
        successes=["BAD"],
        failures=["aaa", " AAA "],
        failure_details={"aaa": _NO_DATA},
    )
    assert _universe_state(session_factory2) == {
        "AAA": (4, UNIVERSE_STATUS_ACTIVE, False),
        "BAD": (0, UNIVERSE_STATUS_ACTIVE, False),
    }


def test_get_many_without_redis_uses_bulk_database_fallback(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=lambda: MagicMock())
    service._redis_client = None
    expected_df = _price_df(date(2026, 3, 18), 123.0)

    bulk_db_lookup = MagicMock(return_value={"AAPL": (expected_df, date(2026, 3, 18))})
    monkeypatch.setattr(service, "_get_many_from_database", bulk_db_lookup)
    monkeypatch.setattr(service, "get_historical_data", MagicMock(side_effect=AssertionError("per-symbol fallback should not run")))
    monkeypatch.setattr(service, "_get_expected_data_date", lambda market=None: date(2026, 3, 18))
    monkeypatch.setattr("app.services.price_cache_service.get_eastern_now", lambda: datetime(2026, 3, 18, 17, 0, 0))

    result = service.get_many(["AAPL"], period="2y")

    bulk_db_lookup.assert_called_once_with(["AAPL"], "2y")
    assert result["AAPL"] is expected_df


def test_get_many_reads_the_symbol_keys(monkeypatch):
    import app.services.price_cache_service as module

    closes = list(range(200))
    data = pd.DataFrame(
        {
            "Open": closes,
            "High": [value + 1 for value in closes],
            "Low": [value - 1 for value in closes],
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=pd.date_range(end="2026-03-18", periods=200),
    )
    fake_redis = _FakeRedis([encode_frame(data), json.dumps({"needs_refresh_after_close": False}), None, None])
    service = PriceCacheService(redis_client=fake_redis, session_factory=lambda: MagicMock())

    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    monkeypatch.setattr(module, "get_eastern_now", lambda: datetime(2026, 3, 18, 17, 0, 0))
    monkeypatch.setattr(service, "_get_expected_data_date", lambda market=None: date(2026, 3, 18))

    result = service.get_many(["0700.HK"], period="2y", market_by_symbol={"0700.HK": "HK"})

    assert result["0700.HK"] is not None
    assert fake_redis.pipeline_instance.keys == [
        "price:0700.HK:recent",
        "price:0700.HK:fetch_meta",
        "price:HK:0700.HK:fetch_meta",
        "price:US:0700.HK:fetch_meta",
    ]


def test_bulk_fallback_writes_fetched_prices_to_symbol_market_scope(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    service._redis_client = object()

    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="0700.HK",
            market="HK",
            exchange="HKEX",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    db.commit()
    db.close()

    monkeypatch.setattr(service, "_get_many_from_database", lambda symbols, period, **_kwargs: {"0700.HK": (None, None)})

    def fake_fetch(self, symbols, period="2y", start_batch_size=None, market=None):
        assert market == "HK"
        return {
            "0700.HK": {
                "symbol": "0700.HK",
                "price_data": _price_df(date(2026, 3, 18), 200.0),
                "info": None,
                "fundamentals": None,
                "has_error": False,
                "error": None,
            }
        }

    stored = []
    monkeypatch.setattr(BulkDataFetcher, "fetch_prices_in_batches", fake_fetch)
    monkeypatch.setattr(
        service,
        "store_batch_in_cache",
        lambda batch_data, also_store_db=True, market=None: stored.append((set(batch_data), market)),
    )

    result = service._resolve_bulk_fallback(
        ["0700.HK"],
        period="2y",
        calendar_markets={"0700.HK": "HK"},
        expected_by_market={"HK": date(2026, 3, 18)},
        now_et=datetime(2026, 3, 18, 17, 0, 0),
        market_by_symbol={"0700.HK": "HK"},
    )

    assert float(result["0700.HK"]["Close"].iloc[-1]) == 200.0
    assert stored == [({"0700.HK"}, "HK")]


def test_bulk_fallback_warms_fresh_db_hits_without_fetch_metadata(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    service._redis_client = object()

    db = TestingSessionLocal()
    db.add(
        StockUniverse(
            symbol="0700.HK",
            market="HK",
            exchange="HKEX",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        )
    )
    db.commit()
    db.close()

    fresh_df = _price_df(date(2026, 3, 18), 200.0)
    monkeypatch.setattr(service, "_get_many_from_database", lambda symbols, period, **_kwargs: {"0700.HK": (fresh_df, date(2026, 3, 18))})
    stored = {}

    class _Pipeline:
        def setex(self, key, _ttl, value):
            stored[key] = value

        def execute(self):
            return []

    service._redis_client = type("_Redis", (), {"pipeline": lambda self: _Pipeline()})()

    result = service._resolve_bulk_fallback(
        ["0700.HK"],
        period="2y",
        calendar_markets={"0700.HK": "HK"},
        expected_by_market={"HK": date(2026, 3, 18)},
        now_et=datetime(2026, 3, 18, 17, 0, 0),
    )

    assert result["0700.HK"] is fresh_df
    assert set(stored) == {"price:0700.HK:recent"}


def test_get_cached_only_fresh_requires_requested_session(monkeypatch):
    service = PriceCacheService(
        redis_client=None,
        session_factory=lambda: MagicMock(),
    )
    frame = _price_df(date(2026, 3, 20), 123.0)
    monkeypatch.setattr(
        service,
        "_get_from_database",
        lambda symbol, period: (frame, date(2026, 3, 20)),
    )
    monkeypatch.setattr(service, "_is_data_fresh", lambda _last, **_: True)
    monkeypatch.setattr(
        service,
        "_is_intraday_data_stale",
        lambda _symbol, **_: False,
    )

    assert service.get_cached_only_fresh(
        "AAPL",
        required_as_of_date=date(2026, 3, 19),
    ) is None
    assert service.get_cached_only_fresh(
        "AAPL",
        required_as_of_date=date(2026, 3, 20),
    ) is frame


def test_get_cached_only_fresh_required_session_bypasses_global_freshness(monkeypatch):
    service = PriceCacheService(
        redis_client=None,
        session_factory=lambda: MagicMock(),
    )
    frame = _price_df(date(2026, 3, 20), 123.0)
    monkeypatch.setattr(
        service,
        "_get_from_database",
        lambda symbol, period: (frame, date(2026, 3, 20)),
    )
    monkeypatch.setattr(service, "_is_data_fresh", lambda _last, **_: False)
    monkeypatch.setattr(
        service,
        "_is_intraday_data_stale",
        lambda _symbol, **_: False,
    )

    assert service.get_cached_only_fresh(
        "7203.T",
        required_as_of_date=date(2026, 3, 20),
    ) is frame


def test_get_many_cached_only_fresh_requires_requested_session(monkeypatch):
    service = PriceCacheService(
        redis_client=None,
        session_factory=lambda: MagicMock(),
    )
    complete = pd.concat(
        [
            _price_df(date(2026, 3, 19), 122.0),
            _price_df(date(2026, 3, 20), 123.0),
        ]
    )
    missing_target = _price_df(date(2026, 3, 20), 123.0)
    monkeypatch.setattr(
        service,
        "_get_many_from_database",
        lambda symbols, period, **_kwargs: {
            "AAPL": (complete, date(2026, 3, 20)),
            "MSFT": (missing_target, date(2026, 3, 20)),
        },
    )
    monkeypatch.setattr(service, "_is_data_fresh", lambda _last, **_: True)
    monkeypatch.setattr(
        service,
        "_is_intraday_data_stale",
        lambda _symbol, **_: False,
    )

    result = service.get_many_cached_only_fresh(
        ["AAPL", "MSFT"],
        required_as_of_date=date(2026, 3, 19),
    )

    assert result["AAPL"] is complete
    assert result["MSFT"] is None


def test_get_many_cached_only_fresh_required_session_bypasses_global_freshness(monkeypatch):
    service = PriceCacheService(
        redis_client=None,
        session_factory=lambda: MagicMock(),
    )
    frame = _price_df(date(2026, 3, 20), 123.0)
    missing_target = _price_df(date(2026, 3, 19), 122.0)
    monkeypatch.setattr(
        service,
        "_get_many_from_database",
        lambda symbols, period, **_kwargs: {
            "7203.T": (frame, date(2026, 3, 20)),
            "6758.T": (missing_target, date(2026, 3, 19)),
        },
    )
    monkeypatch.setattr(service, "_is_data_fresh", lambda _last, **_: False)
    monkeypatch.setattr(
        service,
        "_is_intraday_data_stale",
        lambda _symbol, **_: False,
    )

    result = service.get_many_cached_only_fresh(
        ["7203.T", "6758.T"],
        required_as_of_date=date(2026, 3, 20),
    )

    assert result["7203.T"] is frame
    assert result["6758.T"] is None


def test_get_many_cached_only_fresh_filters_stale_database_rows(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=lambda: MagicMock())
    fresh_df = _price_df(date(2026, 3, 18), 123.0)
    stale_df = _price_df(date(2026, 3, 17), 111.0)

    monkeypatch.setattr(
        service,
        "_get_many_from_database",
        lambda symbols, period, **_kwargs: {
            "AAPL": (fresh_df, date(2026, 3, 18)),
            "MSFT": (stale_df, date(2026, 3, 17)),
            "NVDA": (None, None),
        },
    )
    monkeypatch.setattr(service, "_is_data_fresh", lambda last_date, **_: last_date == date(2026, 3, 18))

    result = service.get_many_cached_only_fresh(["AAPL", "MSFT", "NVDA"], period="2y")

    assert result["AAPL"] is fresh_df
    assert result["MSFT"] is None
    assert result["NVDA"] is None


def test_get_many_cached_only_fresh_always_forwards_minimum_rows(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=lambda: MagicMock())
    bulk_db_lookup = MagicMock(return_value={})
    monkeypatch.setattr(service, "_get_many_from_database", bulk_db_lookup)

    service.get_many_cached_only_fresh(["AAPL"])

    bulk_db_lookup.assert_called_once_with(["AAPL"], "2y", since=None, minimum_rows=50)


def test_get_many_cached_only_forwards_minimum_rows(monkeypatch):
    service = PriceCacheService(redis_client=None, session_factory=lambda: MagicMock())
    bulk_db_lookup = MagicMock(return_value={})
    monkeypatch.setattr(service, "_get_many_from_database", bulk_db_lookup)

    service.get_many_cached_only(["AAPL"])
    service.get_many_cached_only(["IPO"], minimum_rows=1)

    assert [call.kwargs["minimum_rows"] for call in bulk_db_lookup.call_args_list] == [50, 1]


def test_get_many_from_database_chunks_large_symbol_sets(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    service = PriceCacheService(redis_client=None, session_factory=TestingSessionLocal)
    symbols = [f"SYM{i}" for i in range(5)]
    end_day = date.today()

    db = TestingSessionLocal()
    for symbol in symbols:
        for offset in range(60):
            day = end_day - timedelta(days=59 - offset)
            db.add(
                StockPrice(
                    symbol=symbol,
                    date=day,
                    open=10.0,
                    high=11.0,
                    low=9.0,
                    close=10.5,
                    volume=1000,
                    adj_close=10.5,
                )
            )
    db.commit()
    db.close()

    select_statements: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _capture_selects(conn, cursor, statement, parameters, context, executemany):
        if "FROM stock_prices" in statement:
            select_statements.append(statement)

    monkeypatch.setattr(settings, "price_cache_db_chunk_size", 2)

    result = service._get_many_from_database(symbols, "2y")

    assert [symbol for symbol, (df, _) in result.items() if df is not None] == symbols
    assert all(
        frame["Adj Close"].tolist() == [10.5] * 60
        for frame, _ in result.values()
    )
    assert len(select_statements) == 3


def test_get_from_database_includes_persisted_adjusted_close():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    testing_session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    service = PriceCacheService(redis_client=None, session_factory=testing_session)
    end_day = date.today()

    db = testing_session()
    for offset in range(60):
        db.add(
            StockPrice(
                symbol="AAA",
                date=end_day - timedelta(days=59 - offset),
                open=10.0,
                high=11.0,
                low=9.0,
                close=10.5,
                adj_close=9.5,
                volume=1_000,
            )
        )
    db.commit()
    db.close()

    frame, _ = service._get_from_database("AAA", "2y")

    assert frame is not None
    assert frame["Adj Close"].tolist() == [9.5] * 60


def test_force_refresh_stale_intraday_fetches_each_market_with_its_provider_plan(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.tasks.cache_tasks as module

    _patch_cache_tasks_session_factory(monkeypatch, module, TestingSessionLocal)

    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol=symbol,
                market=market,
                exchange=exchange,
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
            for symbol, market, exchange in (
                ("AAPL", "US", "XNAS"),
                ("0700.HK", "HK", "XHKG"),
                ("005930.KS", "KR", "XKRX"),
            )
        ]
    )
    db.commit()
    db.close()

    class _StubPriceCache:
        @staticmethod
        def get_stale_intraday_symbols():
            return ["AAPL", "0700.HK", "005930.KS"]

        @staticmethod
        def store_refreshed_batch(batch_data):
            return None

    fetched = []

    def fake_fetch(
        self,
        symbols,
        period="2y",
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        del self, period, start_batch_size, progress_callback
        fetched.append((tuple(symbols), market))
        return {symbol: _success_result(symbol) for symbol in symbols}

    monkeypatch.setattr("app.wiring.bootstrap.get_price_cache", lambda: _StubPriceCache())
    monkeypatch.setattr(
        "app.services.bulk_data_fetcher.BulkDataFetcher.fetch_prices_in_batches",
        fake_fetch,
    )

    result = _force_refresh_stale_intraday_impl(task=None, symbols=None)

    assert sorted(fetched) == [
        (("005930.KS",), "KR"),
        (("0700.HK",), "HK"),
        (("AAPL",), "US"),
    ]
    assert result["refreshed"] == 3


def test_force_refresh_stale_intraday_counts_a_failed_store_as_failures_only(monkeypatch):
    """A store that raises persisted nothing: count each symbol failed once, none refreshed."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.tasks.cache_tasks as module

    _patch_cache_tasks_session_factory(monkeypatch, module, TestingSessionLocal)

    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol=symbol,
                market="US",
                exchange="XNAS",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            )
            for symbol in ("AAPL", "MSFT")
        ]
    )
    db.commit()
    db.close()

    class _FailingStoreCache:
        @staticmethod
        def get_stale_intraday_symbols():
            return ["AAPL", "MSFT"]

        @staticmethod
        def store_refreshed_batch(batch_data):
            raise RuntimeError("commit failed")

    def fake_fetch(self, symbols, **_kwargs):
        del self
        return {
            symbol: _success_result(symbol) if symbol == "AAPL" else {"has_error": True, "error": "not found"}
            for symbol in symbols
        }

    monkeypatch.setattr("app.wiring.bootstrap.get_price_cache", lambda: _FailingStoreCache())
    monkeypatch.setattr(
        "app.services.bulk_data_fetcher.BulkDataFetcher.fetch_prices_in_batches",
        fake_fetch,
    )

    result = _force_refresh_stale_intraday_impl(task=None, symbols=None)

    assert result["refreshed"] == 0
    assert result["failed"] == 2
    assert sorted(result["failed_symbols"]) == ["AAPL", "MSFT"]


def test_force_refresh_stale_intraday_skips_inactive_symbols(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

    import app.tasks.cache_tasks as module

    _patch_cache_tasks_session_factory(monkeypatch, module, TestingSessionLocal)

    db = TestingSessionLocal()
    db.add_all(
        [
            StockUniverse(
                symbol="AAPL",
                exchange="NASDAQ",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                status_reason="active",
            ),
            StockUniverse(
                symbol="DEAD",
                exchange="NASDAQ",
                is_active=False,
                status=UNIVERSE_STATUS_INACTIVE_NO_DATA,
                status_reason="inactive",
            ),
        ]
    )
    db.commit()
    db.close()

    refreshed_batches = []

    class _StubPriceCache:
        @staticmethod
        def get_stale_intraday_symbols():
            return ["AAPL", "DEAD"]

        @staticmethod
        def store_refreshed_batch(batch_data):
            refreshed_batches.append(set(batch_data))

    fetched_batches = []

    def fake_fetch(
        self,
        symbols,
        period="2y",
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        del self, period, start_batch_size, market, progress_callback
        fetched_batches.append(list(symbols))
        return {symbol: _success_result(symbol) for symbol in symbols}

    monkeypatch.setattr(
        "app.wiring.bootstrap.get_price_cache",
        lambda: _StubPriceCache(),
    )
    monkeypatch.setattr(
        "app.services.bulk_data_fetcher.BulkDataFetcher.fetch_prices_in_batches",
        fake_fetch,
    )

    result = _force_refresh_stale_intraday_impl(task=None, symbols=None)

    assert fetched_batches == [["AAPL"]]
    assert refreshed_batches == [{"AAPL"}]
    assert result["total"] == 1
    assert result["refreshed"] == 1

"""#543: the yfinance fundamentals batch loop starts no batch after the deadline."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import app.services.bulk_data_fetcher as bulk_module
from app.services.bulk_data_fetcher import BulkDataFetcher


class _NoYahoo:
    def __getattr__(self, name):
        raise AssertionError(f"yfinance.{name} used after the deadline")


def test_no_fundamentals_batch_starts_after_the_deadline(monkeypatch):
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(bulk_module, "yf", _NoYahoo())
    fetcher = BulkDataFetcher.__new__(BulkDataFetcher)

    results = fetcher.fetch_batch_fundamentals(
        ["A", "B", "C", "D"],
        batch_size=2,
        delay_between_batches=0,
        delay_per_ticker=0,
        deadline=30.0,
    )

    assert results == {}


def test_a_batch_stops_at_the_deadline_between_symbols(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: clock.now)
    fetched = []

    class _SlowTicker:
        def __init__(self, symbol):
            self._symbol = symbol

        @property
        def info(self):
            fetched.append(self._symbol)
            clock.now += 10.0
            return {"marketCap": 1_000_000}

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _SlowTicker(s) for s in symbols.split()}),
    )
    progress = []
    fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait=lambda *a, **k: None))

    results = fetcher.fetch_batch_fundamentals(
        ["A", "B", "C", "D"],
        batch_size=4,
        include_quarterly=False,
        delay_between_batches=0,
        delay_per_ticker=0,
        progress_callback=lambda done, total: progress.append((done, total)),
        deadline=15.0,
    )

    assert fetched == ["A", "B"]
    assert sorted(results) == ["A", "B"]
    assert progress == [(2, 4)]


def test_deadline_before_first_symbol_releases_half_open_probe_without_reopening(monkeypatch):
    from unittest.mock import MagicMock
    import app.services.provider_circuit_breaker as breaker_module

    # First monotonic() check (before breaker.check) is before the deadline;
    # the second check (before symbol 0) is past it.
    times = iter([10.0, 20.0])
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _NoYahoo() for s in symbols.split()}),
    )
    breaker = MagicMock()
    breaker.acquire_probe.return_value = ("half_open_probe", "tok-1")
    monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)
    fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait=lambda *a, **k: None))

    results = fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=2,
        include_quarterly=False,
        delay_between_batches=0,
        delay_per_ticker=0,
        market="US",
        deadline=15.0,
    )

    assert results == {}
    breaker.record_429.assert_not_called()
    breaker.record_success.assert_not_called()
    breaker.release_probe.assert_called_once_with("yfinance", "US", probe_token="tok-1")


def test_cancellation_releases_half_open_probe_in_fundamentals_and_prices(monkeypatch):
    from unittest.mock import patch
    import app.services.provider_circuit_breaker as breaker_module
    from app.services.provider_circuit_breaker import ProviderCircuitBreaker

    class _FakeLeaseLost(BaseException):
        pass

    with patch("app.services.provider_circuit_breaker.settings") as s:
        s.circuit_breaker_enabled = True
        s.circuit_breaker_threshold = 1
        s.circuit_breaker_cooldown_us = 0
        breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
        monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)
        fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait=lambda *a, **k: None, wait_for_market=lambda *a, **k: None))

        # Fundamentals path
        breaker.record_429("yfinance", "US")
        monkeypatch.setattr(bulk_module, "_new_yf_tickers", lambda _s: (_ for _ in ()).throw(_FakeLeaseLost("lost")))
        with pytest.raises(_FakeLeaseLost):
            fetcher.fetch_batch_fundamentals(["AAPL"], batch_size=1, delay_between_batches=0, delay_per_ticker=0, market="US")
        state, token = breaker.acquire_probe("yfinance", "US")
        assert state == "half_open_probe"
        breaker.release_probe("yfinance", "US", probe_token=token)

        # Prices path
        monkeypatch.setattr(
            fetcher,
            "_fetch_price_batch_with_retries",
            lambda *_a, **_k: (_ for _ in ()).throw(_FakeLeaseLost("lost")),
        )
        with pytest.raises(_FakeLeaseLost):
            fetcher._fetch_yfinance_prices_in_batches(["AAPL"], period="1y", start_batch_size=1, market="US")
        state, _ = breaker.acquire_probe("yfinance", "US")
        assert state == "half_open_probe"


def test_phase1_skips_waits_after_deadline_and_skips_final_batch_backoff(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: clock.now)
    sleeps = []
    monkeypatch.setattr(bulk_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    waits = []

    class _RateLimitedTicker:
        @property
        def info(self):
            clock.now += 20.0
            raise RuntimeError("429 Too Many Requests")

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _RateLimitedTicker() for s in symbols.split()}),
    )
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(
            wait=lambda *a, **k: waits.append("wait"),
            wait_for_market=lambda *a, **k: waits.append("wait_for_market"),
        )
    )

    fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=2,
        include_quarterly=False,
        delay_between_batches=5.0,
        delay_per_ticker=1.0,
        deadline=15.0,
    )

    # A's fetch advanced clock to 20s (>= 15s deadline), so inter-ticker wait and final-batch backoff are skipped.
    assert waits == []
    assert sleeps == []


def test_inter_ticker_wait_error_after_deadline_preserves_completed_and_omits_unstarted(monkeypatch):
    from app.services.rate_limiter import RateLimitTimeoutError

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: clock.now)

    class _OkTicker:
        @property
        def info(self):
            clock.now = 10.0
            return {"marketCap": 1_000_000}

    def timeout_after_deadline(*_args, **_kwargs):
        clock.now = 20.0
        raise RateLimitTimeoutError("timed out at deadline")

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _OkTicker() for s in symbols.split()}),
    )
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(wait=timeout_after_deadline, wait_for_market=timeout_after_deadline)
    )

    results = fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=2,
        include_quarterly=False,
        delay_between_batches=0,
        delay_per_ticker=1.0,
        deadline=15.0,
    )

    assert list(results) == ["A"]
    assert results["A"]["market_cap"] == 1_000_000


def test_inter_batch_wait_respects_deadline(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: clock.now)
    waits = []

    class _SlowBatchTicker:
        @property
        def info(self):
            clock.now += 20.0
            return {"marketCap": 1_000_000}

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _SlowBatchTicker() for s in symbols.split()}),
    )
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(
            wait=lambda *a, **k: waits.append((a, k)),
            wait_for_market=lambda *a, **k: waits.append((a, k)),
        )
    )

    results = fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=1,
        include_quarterly=False,
        delay_between_batches=5.0,
        delay_per_ticker=0,
        deadline=15.0,
    )

    assert list(results) == ["A"]
    assert waits == []


def test_early_rate_limit_timeout_under_deadline_preserves_completed_results(monkeypatch):
    from app.services.rate_limiter import RateLimitTimeoutError

    # Clock stays strictly before deadline=15.0 when wait_all fast-fails because
    # the next slot does not fit the remaining budget.
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: 10.0)

    class _OkTicker:
        @property
        def info(self):
            return {"marketCap": 1_000_000}

    def fast_fail_wait(*_args, **_kwargs):
        raise RateLimitTimeoutError("slot exceeds remaining deadline")

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _OkTicker() for s in symbols.split()}),
    )
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(wait=fast_fail_wait, wait_for_market=fast_fail_wait)
    )

    # Inter-ticker fast-fail keeps A and omits unstarted B.
    ticker_results = fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=2,
        include_quarterly=False,
        delay_between_batches=0,
        delay_per_ticker=1.0,
        deadline=15.0,
    )
    assert list(ticker_results) == ["A"]
    assert ticker_results["A"]["market_cap"] == 1_000_000

    # Inter-batch fast-fail keeps batch 1 (A) and omits unstarted batch 2 (B).
    batch_results = fetcher.fetch_batch_fundamentals(
        ["A", "B"],
        batch_size=1,
        include_quarterly=False,
        delay_between_batches=5.0,
        delay_per_ticker=0,
        deadline=15.0,
    )
    assert list(batch_results) == ["A"]
    assert batch_results["A"]["market_cap"] == 1_000_000

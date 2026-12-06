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
    breaker.check.return_value = "half_open_probe"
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
    breaker.release_probe.assert_called_once_with("yfinance", "US")

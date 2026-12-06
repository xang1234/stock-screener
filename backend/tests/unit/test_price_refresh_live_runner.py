from __future__ import annotations

from types import SimpleNamespace

import pytest
from celery.exceptions import SoftTimeLimitExceeded


def test_live_price_refresh_runner_raises_interruption_with_partial_summary():
    from app.services.price_refresh_live_runner import (
        LivePriceRefreshRunner,
        LivePriceRefreshRunnerDependencies,
        PriceRefreshExecutionError,
    )
    from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind

    fetch_calls = []

    def fetch_with_backoff(
        _bulk_fetcher,
        symbols,
        *,
        period,
        market,
        progress_callback=None,
    ):
        del period, market, progress_callback
        fetch_calls.append(tuple(symbols))
        if len(fetch_calls) == 2:
            raise SoftTimeLimitExceeded()
        return {
            symbol: {
                "has_error": False,
                "price_data": SimpleNamespace(empty=False),
            }
            for symbol in symbols
        }

    class _FakePriceCache:
        def store_refreshed_batch(self, *_args, **_kwargs):
            pass

    class _FakeReporter:
        def publish_progress(self, *_args, **_kwargs):
            pass

    class _FakeLock:
        def extend_lock(self, *_args, **_kwargs):
            pass

    runner = LivePriceRefreshRunner(
        LivePriceRefreshRunnerDependencies(
            fetch_with_backoff=fetch_with_backoff,
            track_symbol_failures=lambda *_args, **_kwargs: None,
            data_fetch_lock_factory=lambda: _FakeLock(),
            raise_if_transient_database_error=lambda _exc: None,
        )
    )

    with pytest.raises(PriceRefreshExecutionError) as raised:
        runner.run(
            task=SimpleNamespace(request=SimpleNamespace(id="task-1")),
            bulk_fetcher=object(),
            price_cache=_FakePriceCache(),
            db=object(),
            jobs=(
                PriceRefreshJob(
                    kind=PriceRefreshJobKind.STALE,
                    symbols=("A", "B"),
                    period="7d",
                ),
            ),
            total=2,
            batch_size=1,
            market="JP",
            effective_market="JP",
            activity_lifecycle="bootstrap",
            symbol_markets={"A": "JP", "B": "JP"},
            activity_reporter=_FakeReporter(),
        )

    assert isinstance(raised.value.cause, SoftTimeLimitExceeded)
    assert raised.value.summary.total == 2
    assert raised.value.summary.processed == 1
    assert raised.value.summary.refreshed == 1
    assert raised.value.summary.failed == 0


def test_live_price_refresh_runner_progress_counts_only_refreshed_symbols():
    from app.services.price_refresh_live_runner import (
        LivePriceRefreshRunner,
        LivePriceRefreshRunnerDependencies,
    )
    from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind

    def fetch_with_backoff(_bulk_fetcher, symbols, *, period, market, progress_callback=None):
        del period, market
        progress_callback(len(symbols))
        return {
            symbol: (
                {"has_error": True, "error": "rate limited"}
                if symbol == "A"
                else {"has_error": False, "price_data": SimpleNamespace(empty=False)}
            )
            for symbol in symbols
        }

    class _FakePriceCache:
        def store_refreshed_batch(self, *_args, **_kwargs):
            pass

    published = []

    class _FakeReporter:
        def publish_progress(self, *_args, current, refreshed, failed, **_kwargs):
            published.append((current, refreshed, failed))

    class _FakeLock:
        def extend_lock(self, *_args, **_kwargs):
            pass

    runner = LivePriceRefreshRunner(
        LivePriceRefreshRunnerDependencies(
            fetch_with_backoff=fetch_with_backoff,
            track_symbol_failures=lambda *_args, **_kwargs: None,
            data_fetch_lock_factory=lambda: _FakeLock(),
            raise_if_transient_database_error=lambda _exc: None,
        )
    )

    runner.run(
        task=SimpleNamespace(request=SimpleNamespace(id="task-1")),
        bulk_fetcher=object(),
        price_cache=_FakePriceCache(),
        db=object(),
        jobs=(
            PriceRefreshJob(kind=PriceRefreshJobKind.STALE, symbols=("A", "B"), period="7d"),
        ),
        total=2,
        batch_size=1,
        market="US",
        effective_market="US",
        activity_lifecycle="daily_refresh",
        symbol_markets={"A": "US", "B": "US"},
        activity_reporter=_FakeReporter(),
    )

    # (current, refreshed, failed): mid-batch, then after each batch. A failed.
    assert published == [(1, 0, 0), (1, 0, 1), (2, 0, 1), (2, 1, 1)]


def test_live_price_refresh_runner_progress_adds_to_finished_batches_when_symbols_are_skipped():
    from app.services.price_refresh_live_runner import (
        LivePriceRefreshRunner,
        LivePriceRefreshRunnerDependencies,
    )
    from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind

    def fetch_with_backoff(_bulk_fetcher, symbols, *, period, market, progress_callback=None):
        del period, market
        progress_callback(len(symbols) - 1)  # Yahoo skipped one symbol in each batch
        return {s: {"has_error": False, "price_data": SimpleNamespace(empty=False)} for s in symbols}

    class _FakePriceCache:
        def store_refreshed_batch(self, *_args, **_kwargs):
            pass

    published = []

    class _FakeReporter:
        def publish_progress(self, *_args, current, refreshed, failed, **_kwargs):
            published.append(current)

    class _FakeLock:
        def extend_lock(self, *_args, **_kwargs):
            pass

    LivePriceRefreshRunner(
        LivePriceRefreshRunnerDependencies(
            fetch_with_backoff=fetch_with_backoff,
            track_symbol_failures=lambda *_args, **_kwargs: None,
            data_fetch_lock_factory=lambda: _FakeLock(),
            raise_if_transient_database_error=lambda _exc: None,
        )
    ).run(
        task=SimpleNamespace(request=SimpleNamespace(id="task-1")),
        bulk_fetcher=object(),
        price_cache=_FakePriceCache(),
        db=object(),
        jobs=(
            PriceRefreshJob(kind=PriceRefreshJobKind.STALE, symbols=("A", "B", "C", "D"), period="7d"),
        ),
        total=4,
        batch_size=2,
        market="US",
        effective_market="US",
        activity_lifecycle="daily_refresh",
        symbol_markets={s: "US" for s in "ABCD"},
        activity_reporter=_FakeReporter(),
    )

    # Mid-batch-2 progress builds on batch 1's 2 instead of stalling at it.
    assert published == [1, 2, 3, 4]


def test_live_price_refresh_runner_extends_lock_during_a_slow_batch(monkeypatch):
    import time

    from app.services.price_refresh_live_runner import (
        LivePriceRefreshRunner,
        LivePriceRefreshRunnerDependencies,
    )
    from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)

    def fetch_with_backoff(_bulk_fetcher, symbols, *, period, market, progress_callback=None):
        del period, market
        # One 400s batch: longer than the 300s lock TTL.
        for elapsed in (0, 30, 70, 100, 140, 390):
            clock.now = 1000.0 + elapsed
            progress_callback(1)
        clock.now = 1400.0
        return {s: {"has_error": False, "price_data": SimpleNamespace(empty=False)} for s in symbols}

    class _FakePriceCache:
        def store_refreshed_batch(self, *_args, **_kwargs):
            pass

    class _FakeReporter:
        def publish_progress(self, *_args, **_kwargs):
            pass

    extended_at = []

    class _FakeLock:
        def extend_lock(self, task_id, ttl, *, market):
            extended_at.append((clock.now - 1000.0, task_id, ttl, market))

    LivePriceRefreshRunner(
        LivePriceRefreshRunnerDependencies(
            fetch_with_backoff=fetch_with_backoff,
            track_symbol_failures=lambda *_args, **_kwargs: None,
            data_fetch_lock_factory=lambda: _FakeLock(),
            raise_if_transient_database_error=lambda _exc: None,
        )
    ).run(
        task=SimpleNamespace(request=SimpleNamespace(id="task-1")),
        bulk_fetcher=object(),
        price_cache=_FakePriceCache(),
        db=object(),
        jobs=(PriceRefreshJob(kind=PriceRefreshJobKind.STALE, symbols=("A",), period="7d"),),
        total=1,
        batch_size=1,
        market="HK",
        effective_market="HK",
        activity_lifecycle="daily_refresh",
        symbol_markets={"A": "HK"},
        activity_reporter=_FakeReporter(),
    )

    # Mid-batch renewals at most once a minute, then the end-of-batch renewal.
    assert [at for at, *_ in extended_at] == [0, 70, 140, 390, 400]
    assert {tuple(rest) for _, *rest in extended_at} == {("task-1", 300, "HK")}


def test_live_price_refresh_runner_retries_lock_extension_after_transient_error(monkeypatch):
    import app.services.price_refresh_live_runner as runner_module
    from app.services.price_refresh_live_runner import (
        LivePriceRefreshRunner,
        LivePriceRefreshRunnerDependencies,
    )
    from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(runner_module.time, "monotonic", lambda: clock.now)

    def fetch_with_backoff(_bulk_fetcher, symbols, *, period, market, progress_callback=None):
        del period, market
        for elapsed in (0, 5):
            clock.now = 1000.0 + elapsed
            try:
                progress_callback(1)
            except RuntimeError:
                # Matches BulkDataFetcher._report_price_progress catching transient Exception.
                pass
        return {s: {"has_error": False, "price_data": SimpleNamespace(empty=False)} for s in symbols}

    class _FakePriceCache:
        def store_refreshed_batch(self, *_args, **_kwargs):
            pass

    class _FakeReporter:
        def publish_progress(self, *_args, **_kwargs):
            pass

    attempts = []

    class _FlakyLock:
        def extend_lock(self, task_id, ttl, *, market):
            del task_id, ttl, market
            attempts.append(clock.now - 1000.0)
            if len(attempts) == 1:
                raise RuntimeError("redis blip")

    LivePriceRefreshRunner(
        LivePriceRefreshRunnerDependencies(
            fetch_with_backoff=fetch_with_backoff,
            track_symbol_failures=lambda *_args, **_kwargs: None,
            data_fetch_lock_factory=lambda: _FlakyLock(),
            raise_if_transient_database_error=lambda _exc: None,
        )
    ).run(
        task=SimpleNamespace(request=SimpleNamespace(id="task-1")),
        bulk_fetcher=object(),
        price_cache=_FakePriceCache(),
        db=object(),
        jobs=(PriceRefreshJob(kind=PriceRefreshJobKind.STALE, symbols=("A",), period="7d"),),
        total=1,
        batch_size=1,
        market="HK",
        effective_market="HK",
        activity_lifecycle="daily_refresh",
        symbol_markets={"A": "HK"},
        activity_reporter=_FakeReporter(),
    )

    # First attempt at t=0 fails; second callback at t=5s retries immediately instead of waiting 60s.
    assert attempts == [0.0, 5.0, 5.0]


def test_retry_scheduler_skips_permanent_no_price_data_failures():
    from app.services.price_refresh_live_runner import PriceRefreshRetryScheduler

    calls = []
    scheduler = PriceRefreshRetryScheduler(
        schedule_failed_symbol_retry=lambda **kwargs: calls.append(kwargs)
    )

    scheduler.schedule(
        ["0143.T", "7203.T"],
        failure_kinds={
            "0143.T": "no_price_data",
            "7203.T": "rate_limit",
        },
        effective_market="JP",
        symbol_markets={"0143.T": "JP", "7203.T": "JP"},
        activity_lifecycle="bootstrap",
    )

    assert calls == [
        {
            "symbols": ["7203.T"],
            "market": "JP",
            "attempt": 1,
            "countdown": 30,
        }
    ]

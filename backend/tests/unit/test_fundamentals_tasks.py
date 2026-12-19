from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from celery.exceptions import Reject, Retry, SoftTimeLimitExceeded


def _patch_serialized_lock(monkeypatch):
    import app.services.provider_snapshot_service as provider_snapshot_module

    fake_lock = MagicMock()
    fake_lock.acquire.return_value = (True, False)
    fake_lock.release.return_value = True
    monkeypatch.setattr(
        "app.wiring.bootstrap.get_data_fetch_lock",
        lambda: fake_lock,
    )
    fake_coordination = MagicMock()
    fake_coordination.acquire_market_workload.return_value = (True, False)
    fake_coordination.release_market_workload.return_value = True
    fake_coordination.acquire_external_fetch.return_value = (True, False)
    fake_coordination.release_external_fetch.return_value = True
    monkeypatch.setattr(
        "app.wiring.bootstrap.get_workload_coordination",
        lambda: fake_coordination,
    )
    monkeypatch.setattr(
        provider_snapshot_module.settings,
        "market_data_source_mode",
        "live_only",
    )


def test_refresh_all_fundamentals_retries_transient_outer_failures(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: (_ for _ in ()).throw(ConnectionError("provider down")))

    retry_calls = []

    def fake_retry(*args, **kwargs):
        retry_calls.append(kwargs)
        raise Retry("retry")

    monkeypatch.setattr(module.refresh_all_fundamentals, "retry", fake_retry)
    module.refresh_all_fundamentals.request.id = "task-123"
    module.refresh_all_fundamentals.request.retries = 0

    with pytest.raises(Retry):
        module.refresh_all_fundamentals.run()

    fake_db.rollback.assert_called_once()
    assert retry_calls[0]["max_retries"] == 2
    assert retry_calls[0]["countdown"] == 60
    assert module.refresh_all_fundamentals.soft_time_limit == 7200


def test_refresh_all_fundamentals_retry_survives_activity_publish_failure(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: (_ for _ in ()).throw(ConnectionError("provider down")))
    monkeypatch.setattr(
        module,
        "mark_market_activity_failed",
        MagicMock(side_effect=RuntimeError("activity store unavailable")),
    )

    retry_calls = []

    def fake_retry(*args, **kwargs):
        retry_calls.append(kwargs)
        raise Retry("retry")

    monkeypatch.setattr(module.refresh_all_fundamentals, "retry", fake_retry)
    module.refresh_all_fundamentals.request.id = "task-123"
    module.refresh_all_fundamentals.request.retries = 0

    with pytest.raises(Retry):
        module.refresh_all_fundamentals.run()

    assert retry_calls[0]["countdown"] == 60


def test_refresh_all_fundamentals_reraises_soft_time_limit(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: (_ for _ in ()).throw(SoftTimeLimitExceeded()))

    with pytest.raises(SoftTimeLimitExceeded):
        module.refresh_all_fundamentals.run()

    fake_db.rollback.assert_called_once()


def test_refresh_all_fundamentals_reraises_nested_soft_time_limit(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)

    fake_cache = MagicMock()
    fake_cache.get_fundamentals.side_effect = SoftTimeLimitExceeded()
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: fake_cache)

    with pytest.raises(SoftTimeLimitExceeded):
        module.refresh_all_fundamentals.run()

    fake_db.rollback.assert_called_once()


def test_refresh_all_fundamentals_publishes_market_activity(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(
        module,
        "get_fundamentals_cache",
        lambda: SimpleNamespace(get_fundamentals=lambda *args, **kwargs: {"symbol": "AAPL"}),
    )
    monkeypatch.setattr(module, "get_ticker_validation_service", lambda: MagicMock())
    monkeypatch.setattr(
        module.calculate_eps_rating_percentiles,
        "delay",
        lambda: SimpleNamespace(id="eps-task-id"),
    )

    started = []
    completed = []
    monkeypatch.setattr(module, "mark_market_activity_started", lambda *args, **kwargs: started.append(kwargs))
    monkeypatch.setattr(module, "mark_market_activity_completed", lambda *args, **kwargs: completed.append(kwargs))

    result = module.refresh_all_fundamentals.run(market="US")

    assert result["updated"] == 1
    assert started[0]["stage_key"] == "fundamentals"
    assert started[0]["lifecycle"] == "weekly_refresh"
    assert completed[0]["stage_key"] == "fundamentals"
    assert completed[0]["market"] == "US"


def test_refresh_all_fundamentals_prefers_github_weekly_bundle(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    fake_query = MagicMock()
    fake_query.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    # Unscoped runs add an enabled-markets filter (#414).
    fake_query.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(symbol="AAPL", market="US")
    ]
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(
        module,
        "get_provider_snapshot_service",
        lambda: SimpleNamespace(
            sync_weekly_reference_from_github=lambda db, market, hydrate_cache, hydrate_mode: {
                "status": "success",
                "source": "github",
                "market": market,
                "source_revision": "fundamentals_v1_us:20260418120000",
                "import": {"rows": 1, "hydrated_symbols": 1},
            }
        ),
    )
    monkeypatch.setattr(
        module,
        "get_fundamentals_cache",
        lambda: (_ for _ in ()).throw(AssertionError("legacy live fetch should not run")),
    )
    monkeypatch.setattr(
        module.calculate_eps_rating_percentiles,
        "delay",
        lambda: SimpleNamespace(id="eps-task-id"),
    )

    started = []
    completed = []
    monkeypatch.setattr(module, "mark_market_activity_started", lambda *args, **kwargs: started.append(kwargs))
    monkeypatch.setattr(module, "mark_market_activity_completed", lambda *args, **kwargs: completed.append(kwargs))

    result = module.refresh_all_fundamentals.run(market="US")

    assert result["status"] == "success"
    assert result["source"] == "github"
    assert result["eps_rating_task_id"] == "eps-task-id"
    assert started[0]["stage_key"] == "fundamentals"
    assert completed[0]["stage_key"] == "fundamentals"


def test_refresh_all_fundamentals_publishes_running_progress(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    stocks = [SimpleNamespace(symbol=f"SYM{i}", market="US") for i in range(30)]
    fake_query = MagicMock()
    fake_query.filter.return_value.filter.return_value.all.return_value = stocks
    fake_query.filter.return_value.all.return_value = stocks
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(
        module,
        "get_fundamentals_cache",
        lambda: SimpleNamespace(get_fundamentals=lambda *args, **kwargs: {"symbol": kwargs.get("symbol", "SYM")}),
    )
    monkeypatch.setattr(module, "get_ticker_validation_service", lambda: MagicMock())
    monkeypatch.setattr(
        module.calculate_eps_rating_percentiles,
        "delay",
        lambda: SimpleNamespace(id="eps-task-id"),
    )

    progress_updates = []
    monkeypatch.setattr(module, "mark_market_activity_progress", lambda *args, **kwargs: progress_updates.append(kwargs))

    result = module.refresh_all_fundamentals.run(market="US")

    assert result["updated"] == 30
    assert progress_updates
    assert progress_updates[0]["market"] == "US"
    assert progress_updates[0]["stage_key"] == "fundamentals"
    assert all(update["total"] == 30 for update in progress_updates)
    assert any(update["current"] < update["total"] for update in progress_updates)
    assert any(update["percent"] > 0 for update in progress_updates)


def test_refresh_all_fundamentals_progress_counts_failed_iterations(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    fake_db = MagicMock()
    stocks = [SimpleNamespace(symbol=f"SYM{i}", market="US") for i in range(30)]
    fake_query = MagicMock()
    fake_query.filter.return_value.filter.return_value.all.return_value = stocks
    fake_query.filter.return_value.all.return_value = stocks
    fake_db.query.return_value = fake_query
    monkeypatch.setattr(module, "SessionLocal", lambda: fake_db)
    _patch_serialized_lock(monkeypatch)

    fake_cache = MagicMock()
    fake_cache.get_fundamentals.side_effect = RuntimeError("provider unavailable")
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: fake_cache)

    validation_service = MagicMock()
    validation_service.classify_error.return_value = ("provider_error", "provider unavailable")
    monkeypatch.setattr(module, "get_ticker_validation_service", lambda: validation_service)
    monkeypatch.setattr(
        module.calculate_eps_rating_percentiles,
        "delay",
        lambda: SimpleNamespace(id="eps-task-id"),
    )

    progress_updates = []
    monkeypatch.setattr(module, "mark_market_activity_progress", lambda *args, **kwargs: progress_updates.append(kwargs))

    result = module.refresh_all_fundamentals.run(market="US")

    assert result["failed"] == 30
    assert progress_updates
    assert any(update["current"] < update["total"] for update in progress_updates)
    assert progress_updates[-1]["current"] == 30
    assert progress_updates[-1]["total"] == 30


# ── #414: fundamentals refreshes stay inside runtime-enabled markets ─────

_UNIVERSE = (("AAPL", "US"), ("0700.HK", "HK"), ("7203.T", "JP"))


def _universe_session_factory():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.stock_universe import UNIVERSE_STATUS_ACTIVE, StockUniverse

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = factory()
    for symbol, market in _UNIVERSE:
        db.add(StockUniverse(
            symbol=symbol, market=market, exchange="X", is_active=True,
            status=UNIVERSE_STATUS_ACTIVE, status_reason="active",
        ))
    db.commit()
    db.close()
    return factory


def _runtime_markets(monkeypatch, *enabled, primary="US"):
    import app.services.runtime_preferences_service as prefs

    monkeypatch.setattr(
        prefs,
        "runtime_preferences_now",
        lambda: SimpleNamespace(primary_market=primary, enabled_markets=list(enabled)),
    )
    monkeypatch.setattr(
        prefs, "is_market_enabled_now", lambda market: market is None or market.upper() in enabled
    )


def _prepare_refresh(monkeypatch, module, *, github_markets=None, github_statuses=None):
    _patch_serialized_lock(monkeypatch)
    monkeypatch.setattr(module, "SessionLocal", _universe_session_factory())
    monkeypatch.setattr(module, "get_ticker_validation_service", lambda: MagicMock())
    monkeypatch.setattr(
        module.calculate_eps_rating_percentiles, "delay", lambda: SimpleNamespace(id="eps")
    )
    for name in (
        "mark_market_activity_started",
        "mark_market_activity_completed",
        "mark_market_activity_failed",
        "mark_market_activity_progress",
    ):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None)
    synced = github_markets if github_markets is not None else []
    statuses = github_statuses or {}
    monkeypatch.setattr(
        module,
        "get_provider_snapshot_service",
        lambda: SimpleNamespace(
            sync_weekly_reference_from_github=(
                lambda db, market, **kwargs: synced.append(market)
                or {"status": statuses.get(market, "missing"), "market": market}
            )
        ),
    )


def _recording_cache(fetched):
    return SimpleNamespace(
        get_fundamentals=lambda symbol, **kwargs: fetched.append(symbol) or {"symbol": symbol}
    )


def test_unscoped_fundamentals_refresh_skips_disabled_markets(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    _runtime_markets(monkeypatch, "US", "HK")
    _prepare_refresh(monkeypatch, module)
    fetched: list[str] = []
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: _recording_cache(fetched))

    result = module.refresh_all_fundamentals.run()

    assert sorted(fetched) == ["0700.HK", "AAPL"]
    assert result["total_stocks"] == 2


def test_scoped_refresh_fails_open_when_preferences_unreadable(monkeypatch):
    """An unreadable preference must not abort a scoped refresh (documented fail-open)."""
    import app.services.runtime_preferences_service as prefs
    import app.tasks.fundamentals_tasks as module

    def _unreadable(*args, **kwargs):
        raise ValueError("Unsupported market 'XX'")

    monkeypatch.setattr(prefs, "runtime_preferences_now", _unreadable)
    monkeypatch.setattr(prefs, "is_market_enabled_now", _unreadable)
    _prepare_refresh(monkeypatch, module)
    fetched: list[str] = []
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: _recording_cache(fetched))

    module.refresh_all_fundamentals.run(market="HK")

    assert fetched == ["0700.HK"]


@pytest.mark.parametrize(
    "statuses, expected_fetch",
    [
        ({"HK": "success", "US": "up_to_date"}, []),       # every enabled bundle synced: done
        ({"HK": "success", "US": "missing"}, ["AAPL"]),    # only the unsynced market is fetched
    ],
)
def test_unscoped_github_sync_covers_every_enabled_market(monkeypatch, statuses, expected_fetch):
    """The GitHub fast path must not complete an unscoped refresh after syncing only the primary market."""
    import app.tasks.fundamentals_tasks as module

    _runtime_markets(monkeypatch, "HK", "US", primary="HK")
    synced: list[str] = []
    _prepare_refresh(monkeypatch, module, github_markets=synced, github_statuses=statuses)
    fetched: list[str] = []
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: _recording_cache(fetched))

    module.refresh_all_fundamentals.run()

    assert sorted(synced) == ["HK", "US"]
    assert sorted(fetched) == expected_fetch


def test_unscoped_refresh_uses_primary_market_when_us_disabled(monkeypatch):
    """A non-US install must not sync US reference data."""
    import app.tasks.fundamentals_tasks as module

    _runtime_markets(monkeypatch, "HK", primary="HK")
    synced: list[str] = []
    _prepare_refresh(monkeypatch, module, github_markets=synced)
    fetched: list[str] = []
    monkeypatch.setattr(module, "get_fundamentals_cache", lambda: _recording_cache(fetched))

    module.refresh_all_fundamentals.run()

    assert synced == ["HK"]
    assert fetched == ["0700.HK"]


class _FakeRedis:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def set(self, key, value, ex=None):
        assert ex
        self.values[key] = value.encode()

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)


def _prepare_sliced_refresh(monkeypatch, module, redis_client, *, seconds_per_symbol):
    """Three US symbols, a worker-run task and a clock that only a fetch advances."""
    monkeypatch.setattr(
        "tests.unit.test_fundamentals_tasks._UNIVERSE",
        (("CCC", "US"), ("AAA", "US"), ("BBB", "US")),
    )
    _runtime_markets(monkeypatch, "US")
    _prepare_refresh(monkeypatch, module)
    monkeypatch.setattr(module, "get_coordination_redis_client", lambda: redis_client)
    task = module.refresh_all_fundamentals
    monkeypatch.setattr(task.request, "called_directly", False)
    monkeypatch.setattr(task.request, "retries", 0)
    monkeypatch.setattr(task.request, "headers", None)
    clock = SimpleNamespace(now=1_000_000.0)
    monkeypatch.setattr(
        module, "time", SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now)
    )
    fetched: list[str] = []

    def fetch(symbol, **_kwargs):
        clock.now += seconds_per_symbol
        fetched.append(symbol)
        return {"symbol": symbol}

    monkeypatch.setattr(
        module, "get_fundamentals_cache", lambda: SimpleNamespace(get_fundamentals=fetch)
    )
    retries: list[dict] = []

    def fake_retry(**kwargs):
        retries.append(kwargs)
        raise Retry("retry")

    monkeypatch.setattr(task, "retry", fake_retry)
    return task, fetched, retries


def test_refresh_too_long_for_one_run_continues_until_every_symbol_is_done(monkeypatch):
    """#708: a ~10,000-symbol refresh never finished inside the two-hour limit."""
    import app.tasks.fundamentals_tasks as module

    redis_client = _FakeRedis()
    task, fetched, retries = _prepare_sliced_refresh(
        monkeypatch, module, redis_client, seconds_per_symbol=module.REFRESH_SLICE_SECONDS
    )

    for _ in range(2):
        with pytest.raises(Retry):
            task.run(market="US")
        # What Celery does with the retry before the next run.
        task.request.retries += 1
        task.request.headers = retries[-1]["headers"]
    result = task.run(market="US")

    assert fetched == ["AAA", "BBB", "CCC"]
    assert result["total_stocks"] == 3
    assert redis_client.values == {}  # the next weekly refresh starts over
    assert retries[0]["countdown"] == module.REFRESH_CONTINUATION_DELAY_SECONDS
    # Continuing spends none of the failure retries.
    with pytest.raises(Retry):
        module._retry_transient_failure(task, "refresh", ConnectionError("down"))
    assert retries[-1]["countdown"] == 60
    assert retries[-1]["max_retries"] == 2 + 2


def test_interrupted_refresh_resumes_after_the_last_checkpoint(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    redis_client = _FakeRedis()
    task, fetched, _ = _prepare_sliced_refresh(
        monkeypatch, module, redis_client, seconds_per_symbol=1
    )
    monkeypatch.setattr(module, "REFRESH_CHECKPOINT_EVERY_STOCKS", 1)

    def die_on_bbb(symbol, **_kwargs):
        if symbol == "BBB":
            raise SoftTimeLimitExceeded()
        fetched.append(symbol)
        return {"symbol": symbol}

    working_cache = module.get_fundamentals_cache
    monkeypatch.setattr(
        module, "get_fundamentals_cache", lambda: SimpleNamespace(get_fundamentals=die_on_bbb)
    )
    with pytest.raises(SoftTimeLimitExceeded):
        task.run(market="US")
    monkeypatch.setattr(module, "get_fundamentals_cache", working_cache)
    task.run(market="US")

    assert fetched == ["AAA", "BBB", "CCC"]


def test_a_continuation_that_cannot_be_queued_fails_the_task(monkeypatch):
    """Returning normally would run the rest of the bootstrap chain on partial data."""
    import app.tasks.fundamentals_tasks as module

    task, _, _ = _prepare_sliced_refresh(
        monkeypatch, module, _FakeRedis(), seconds_per_symbol=module.REFRESH_SLICE_SECONDS
    )
    monkeypatch.setattr(task, "retry", MagicMock(side_effect=Reject("broker down")))

    with pytest.raises(RuntimeError, match="Could not queue"):
        task.run(market="US")


def test_a_synced_bundle_discards_the_checkpoint(monkeypatch):
    import app.tasks.fundamentals_tasks as module

    redis_client = _FakeRedis()
    task, fetched, _ = _prepare_sliced_refresh(
        monkeypatch, module, redis_client, seconds_per_symbol=module.REFRESH_SLICE_SECONDS
    )
    with pytest.raises(Retry):
        task.run(market="US")
    assert redis_client.values

    _prepare_refresh(monkeypatch, module, github_statuses={"US": "success"})
    task.run(market="US")

    assert redis_client.values == {}
    assert fetched == ["AAA"]


def test_progress_is_kept_per_market_when_another_market_drops_out(monkeypatch):
    """HK's bundle arriving between two runs must not restart US."""
    import app.tasks.fundamentals_tasks as module

    task, fetched, _ = _prepare_sliced_refresh(
        monkeypatch, module, _FakeRedis(), seconds_per_symbol=module.REFRESH_SLICE_SECONDS
    )
    monkeypatch.setattr(
        "tests.unit.test_fundamentals_tasks._UNIVERSE",
        (("0700.HK", "HK"), ("AAA", "US"), ("BBB", "US")),
    )
    _runtime_markets(monkeypatch, "US", "HK")
    _prepare_refresh(monkeypatch, module)
    for _ in range(2):
        with pytest.raises(Retry):
            task.run()

    _prepare_refresh(monkeypatch, module, github_statuses={"HK": "success"})
    task.run()

    assert fetched == ["0700.HK", "AAA", "BBB"]


@pytest.mark.parametrize("redis_client, direct", [(None, False), (_FakeRedis(), True)])
def test_refresh_that_cannot_continue_runs_in_one_piece(monkeypatch, redis_client, direct):
    """Retrying without a stored checkpoint would loop over the same symbols forever,
    and the static site build calls the task outside a worker."""
    import app.tasks.fundamentals_tasks as module

    task, fetched, retries = _prepare_sliced_refresh(
        monkeypatch, module, redis_client, seconds_per_symbol=module.REFRESH_SLICE_SECONDS
    )
    monkeypatch.setattr(task.request, "called_directly", direct)

    task.run(market="US")

    assert fetched == ["AAA", "BBB", "CCC"]
    assert retries == []


def test_eps_rating_percentiles_rank_each_market_separately(monkeypatch, universe_session):
    """A HK stock must not be ranked against US stocks, and its cache entry is HK's."""
    import app.tasks.fundamentals_tasks as module
    from app.models.stock import StockFundamental
    from app.models.stock_universe import StockUniverse
    from app.services.eps_rating_service import EPSRatingService

    universe_session.add_all(
        [
            StockUniverse(symbol="AAA", market="US"),
            StockUniverse(symbol="BBB", market="US"),
            StockUniverse(symbol="0001.HK", market="HK"),
            StockUniverse(symbol="0002.HK", market="HK"),
            # ORPHAN has no universe row: it ranks with US, the default market.
            *[
                StockFundamental(symbol=symbol, eps_raw_score=score)
                for symbol, score in {
                    "AAA": 10.0,
                    "BBB": 20.0,
                    "ORPHAN": 5.0,
                    "0001.HK": 1.0,
                    "0002.HK": 2.0,
                }.items()
            ],
        ]
    )
    universe_session.commit()
    invalidated = []
    monkeypatch.setattr(module, "SessionLocal", lambda: universe_session)
    monkeypatch.setattr(module, "get_eps_rating_service", EPSRatingService)
    monkeypatch.setattr(
        module,
        "get_fundamentals_cache",
        lambda: SimpleNamespace(
            invalidate_cache=lambda symbol, market=None: invalidated.append((symbol, market))
        ),
    )

    result = module.calculate_eps_rating_percentiles.run()

    assert result["stocks_updated"] == 5
    ratings = dict(universe_session.query(StockFundamental.symbol, StockFundamental.eps_rating))
    assert ratings == {"ORPHAN": 0, "AAA": 33, "BBB": 66, "0001.HK": 0, "0002.HK": 50}
    assert sorted(invalidated) == [
        ("0001.HK", "HK"),
        ("0001.HK", "US"),
        ("0002.HK", "HK"),
        ("0002.HK", "US"),
        ("AAA", "US"),
        ("BBB", "US"),
        ("ORPHAN", "US"),
    ]

"""Runtime activity owner recovery and stale-row tests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base

import app.models.app_settings  # noqa: F401


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _bootstrap_status(*, required, primary="US", enabled=None, state="ready"):
    return SimpleNamespace(
        bootstrap_required=required,
        empty_system=False,
        primary_market=primary,
        enabled_markets=enabled or [primary],
        bootstrap_state=state,
        supported_markets=["US", "HK", "JP", "TW"],
    )


class _FakeLock:
    def __init__(self, tasks=None):
        self._tasks = tasks or {}

    def get_current_task(self, market=None):
        return self._tasks.get(market)


def _persist_activity_row(db_session, payload):
    from app.models.app_settings import AppSetting
    from app.services.market_activity_service import (
        MARKET_ACTIVITY_KEY_PREFIX,
        RUNTIME_ACTIVITY_CATEGORY,
    )

    db_session.add(
        AppSetting(
            key=f"{MARKET_ACTIVITY_KEY_PREFIX}{payload['market']}",
            value=json.dumps(payload),
            category=RUNTIME_ACTIVITY_CATEGORY,
            description=f"Latest runtime activity state for {payload['market']}",
        )
    )
    db_session.commit()


def _persisted_running_record(
    *,
    stage_key: str,
    task_name: str,
    task_id: str,
    message: str,
):
    from app.services.runtime_activity_contract import (
        PersistedRuntimeActivity,
        RuntimeActivityRecord,
    )

    record = RuntimeActivityRecord.create(
        market="US",
        lifecycle="daily_refresh",
        stage_key=stage_key,
        status="running",
        task_name=task_name,
        task_id=task_id,
        message=message,
        updated_at="2026-06-23T05:00:00+00:00",
    )
    return PersistedRuntimeActivity.from_record(record).to_payload()


def _persisted_running_price_record(*, task_id: str):
    return _persisted_running_record(
        stage_key="prices",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        task_id=task_id,
        message="Refreshing market prices",
    )


def test_stale_running_activity_allows_new_task_owner_to_start(db_session, monkeypatch):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="old-task"),
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock())
    monkeypatch.setattr(
        module,
        "_utcnow_iso",
        lambda: "2026-06-23T06:00:00+00:00",
    )

    result = module.mark_market_activity_started(
        db_session,
        market="US",
        stage_key="prices",
        lifecycle="daily_refresh",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        task_id="new-task",
        message="Refreshing market prices",
    )

    assert result["status"] == "running"
    assert result["task_id"] == "new-task"
    assert result["updated_at"] == "2026-06-23T06:00:00+00:00"


def test_stale_running_activity_does_not_override_when_old_owner_is_live(
    db_session,
    monkeypatch,
):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="old-task"),
    )
    monkeypatch.setattr(
        module,
        "get_data_fetch_lock",
        lambda: _FakeLock({"US": {"task_id": "old-task"}}),
    )
    monkeypatch.setattr(
        module,
        "_utcnow_iso",
        lambda: "2026-06-23T06:00:00+00:00",
    )

    result = module.mark_market_activity_started(
        db_session,
        market="US",
        stage_key="prices",
        lifecycle="daily_refresh",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        task_id="new-task",
        message="Refreshing market prices",
    )

    assert result["status"] == "running"
    assert result["task_id"] == "old-task"


def test_stale_us_activity_does_not_override_when_old_owner_has_shared_lock(
    db_session,
    monkeypatch,
):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="old-task"),
    )
    monkeypatch.setattr(
        module,
        "get_data_fetch_lock",
        lambda: _FakeLock({None: {"task_id": "old-task"}}),
    )
    monkeypatch.setattr(
        module,
        "_utcnow_iso",
        lambda: "2026-06-23T06:00:00+00:00",
    )

    result = module.mark_market_activity_started(
        db_session,
        market="US",
        stage_key="prices",
        lifecycle="daily_refresh",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        task_id="new-task",
        message="Refreshing market prices",
    )

    assert result["status"] == "running"
    assert result["task_id"] == "old-task"


def test_runtime_activity_status_uses_shared_lock_progress_for_us_activity(
    db_session,
    monkeypatch,
):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="shared-task"),
    )
    monkeypatch.setattr(
        module,
        "get_runtime_bootstrap_status",
        lambda _db: _bootstrap_status(required=False, enabled=["US"], state="ready"),
    )
    monkeypatch.setattr(
        module,
        "get_data_fetch_lock",
        lambda: _FakeLock(
            {
                None: {
                    "task_id": "shared-task",
                    "current": 60,
                    "total": 100,
                    "progress": 60.0,
                    "last_heartbeat": "2026-06-23T05:59:00+00:00",
                }
            }
        ),
    )

    payload = module.get_runtime_activity_status(db_session)

    us_market = next(item for item in payload["markets"] if item["market"] == "US")
    assert us_market["status"] == "running"
    assert us_market["current"] == 60
    assert us_market["total"] == 100
    assert us_market["percent"] == 60.0
    assert us_market["updated_at"] == "2026-06-23T05:59:00+00:00"


def test_runtime_activity_status_marks_orphaned_running_row_stale(
    db_session,
    monkeypatch,
):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="old-task"),
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock())
    monkeypatch.setattr(
        module,
        "get_runtime_bootstrap_status",
        lambda _db: _bootstrap_status(required=False, enabled=["US"], state="ready"),
    )

    payload = module.get_runtime_activity_status(db_session)

    us_market = next(item for item in payload["markets"] if item["market"] == "US")
    assert us_market["status"] == "stale"
    assert "No live data-fetch lock owns task old-task" in us_market["message"]
    assert payload["summary"]["status"] == "warning"
    assert payload["summary"]["active_market_count"] == 0


class _FakeWorkload:
    def __init__(self, holders=None, *, error=None):
        self._holders = holders or {}
        self._error = error

    def get_market_workload_holder(self, market):
        if self._error is not None:
            raise self._error
        return self._holders.get(market)


def _persisted_running_group_record(task_id="old-group-task"):
    return _persisted_running_record(
        stage_key="groups",
        task_name="app.tasks.group_rank_tasks.calculate_daily_group_rankings",
        task_id=task_id,
        message="Calculating group rankings",
    )


def _us_status(db_session, monkeypatch):
    from app.services import market_activity_service as module

    monkeypatch.setattr(
        module,
        "get_runtime_bootstrap_status",
        lambda _db: _bootstrap_status(required=False, enabled=["US"], state="ready"),
    )
    payload = module.get_runtime_activity_status(db_session)
    return next(item for item in payload["markets"] if item["market"] == "US")


def _start_new_group_owner(db_session):
    from app.services import market_activity_service as module

    return module.mark_market_activity_started(
        db_session,
        market="US",
        stage_key="groups",
        lifecycle="daily_refresh",
        task_name="app.tasks.group_rank_tasks.calculate_daily_group_rankings",
        task_id="new-group-task",
        message="Calculating group rankings",
    )


def test_workload_stage_whose_lease_is_live_is_not_stale_or_replaced(db_session, monkeypatch):
    from app.services import market_activity_service as module

    _persist_activity_row(db_session, _persisted_running_group_record())
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock())
    monkeypatch.setattr(
        module,
        "get_workload_coordination",
        lambda: _FakeWorkload({"US": {"task_id": "old-group-task"}}),
    )
    monkeypatch.setattr(module, "_utcnow_iso", lambda: "2026-06-23T06:00:00+00:00")

    assert _us_status(db_session, monkeypatch)["status"] == "running"
    assert module.reconcile_stale_market_activities(db_session) == 0
    assert _start_new_group_owner(db_session)["task_id"] == "old-group-task"


def test_workload_stage_without_a_live_lease_is_stale_replaceable_and_reconciled(
    db_session, monkeypatch
):
    """Break caught: every market's row stuck at running/scan for weeks after
    its worker died, because only prices/options rows were ever checked."""
    from app.services import market_activity_service as module

    _persist_activity_row(db_session, _persisted_running_group_record())
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock())
    monkeypatch.setattr(module, "get_workload_coordination", lambda: _FakeWorkload())
    monkeypatch.setattr(module, "_utcnow_iso", lambda: "2026-06-23T06:00:00+00:00")
    now = module.parse_activity_timestamp("2026-06-23T06:00:00+00:00")

    us_market = _us_status(db_session, monkeypatch)
    assert us_market["status"] == "stale"
    assert "No live market workload lease owns task old-group-task" in us_market["message"]

    assert module.reconcile_stale_market_activities(db_session, now=now) == 1
    us_market = _us_status(db_session, monkeypatch)
    assert (us_market["status"], us_market["stage_key"], us_market["task_id"]) == (
        "failed",
        "groups",
        "old-group-task",
    )
    assert us_market["message"] == (
        "Calculating group rankings - interrupted: "
        "no live worker lease owns task old-group-task."
    )
    assert module.reconcile_stale_market_activities(db_session, now=now) == 0


def test_stale_workload_stage_without_a_live_lease_allows_a_new_owner(db_session, monkeypatch):
    from app.services import market_activity_service as module

    _persist_activity_row(db_session, _persisted_running_group_record())
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock())
    monkeypatch.setattr(module, "get_workload_coordination", lambda: _FakeWorkload())
    monkeypatch.setattr(module, "_utcnow_iso", lambda: "2026-06-23T06:00:00+00:00")

    assert _start_new_group_owner(db_session)["task_id"] == "new-group-task"


def test_unreadable_workload_leases_never_close_a_running_stage(db_session, monkeypatch):
    from app.services import market_activity_service as module

    _persist_activity_row(db_session, _persisted_running_group_record())
    monkeypatch.setattr(
        module,
        "get_workload_coordination",
        lambda: _FakeWorkload(error=ConnectionError("redis down")),
    )

    assert _us_status(db_session, monkeypatch)["status"] == "running"
    assert module.reconcile_stale_market_activities(db_session) == 0
    assert _us_status(db_session, monkeypatch)["status"] == "running"


@pytest.mark.parametrize(
    ("stage_key", "lock_tasks", "workload_holders", "closed"),
    [
        ("scan", {}, {}, 1),
        ("prices", {}, {}, 1),
        ("prices", {"US": {"task_id": "old-task"}}, {}, 0),
        # Market RS holds no lease, so a long activation cannot be told from a dead one.
        ("market_rs", {}, {}, 0),
    ],
    ids=["dead-scan", "dead-prices", "live-prices", "market-rs-has-no-lease"],
)
def test_reconcile_closes_only_stale_rows_no_lease_holds(
    db_session, monkeypatch, stage_key, lock_tasks, workload_holders, closed
):
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        _persisted_running_record(
            stage_key=stage_key, task_name=f"{stage_key}_task", task_id="old-task", message="Working"
        ),
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock(lock_tasks))
    monkeypatch.setattr(module, "get_workload_coordination", lambda: _FakeWorkload(workload_holders))

    assert module.reconcile_stale_market_activities(db_session) == closed


def test_reconcile_leaves_a_recently_updated_running_row(db_session, monkeypatch):
    from app.services import market_activity_service as module

    _persist_activity_row(db_session, _persisted_running_group_record())
    monkeypatch.setattr(module, "get_workload_coordination", lambda: _FakeWorkload())
    just_after = module.parse_activity_timestamp("2026-06-23T05:10:00+00:00")

    assert module.reconcile_stale_market_activities(db_session, now=just_after) == 0


def test_runtime_activity_status_logs_lock_lookup_failure(
    db_session,
    monkeypatch,
    caplog,
):
    from app.services import market_activity_service as module

    class FailingLock:
        def get_current_task(self, market=None):
            raise RuntimeError("redis unavailable")

    _persist_activity_row(
        db_session,
        _persisted_running_price_record(task_id="old-task"),
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: FailingLock())
    monkeypatch.setattr(
        module,
        "get_runtime_bootstrap_status",
        lambda _db: _bootstrap_status(required=False, enabled=["US"], state="ready"),
    )

    payload = module.get_runtime_activity_status(db_session)

    us_market = next(item for item in payload["markets"] if item["market"] == "US")
    assert us_market["status"] == "running"
    assert "Runtime activity lock lookup failed" in caplog.text
    assert "old-task" in caplog.text


@pytest.mark.parametrize(
    ("lock_tasks", "expected_owner"),
    [({}, "new-options"), ({"US": {"task_id": "old-options"}}, "old-options")],
    ids=["orphaned-owner-replaced", "live-owner-kept"],
)
def test_stale_options_side_record_recovers_only_without_a_live_owner(
    db_session, monkeypatch, lock_tasks, expected_owner
):
    """A killed Options worker must not leave its side record running forever."""
    from app.models.app_settings import AppSetting
    from app.services import market_activity_service as module

    payload = _persisted_running_record(
        stage_key="options",
        task_name="daily-us-options-analytics",
        task_id="old-options",
        message="Refreshing Options Command Center",
    )
    db_session.add(
        AppSetting(
            key=f"{module.MARKET_ACTIVITY_KEY_PREFIX}US:options",
            value=json.dumps(payload),
            category=module.RUNTIME_ACTIVITY_CATEGORY,
        )
    )
    db_session.commit()
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock(lock_tasks))
    monkeypatch.setattr(module, "_utcnow_iso", lambda: "2026-06-23T06:00:00+00:00")

    result = module.mark_market_activity_started(
        db_session,
        market="US",
        stage_key="options",
        lifecycle="daily_refresh",
        task_name="daily-us-options-analytics",
        task_id="new-options",
        message="Refreshing Options Command Center",
    )

    assert result["task_id"] == expected_owner


def test_reconcile_keeps_live_official_universe_refresh_holding_data_fetch_lock(
    db_session, monkeypatch
):
    """Official non-US universe refreshes hold DataFetchLock, not market_workload."""
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        {
            **_persisted_running_record(
                stage_key="universe",
                task_name="app.tasks.universe_tasks.refresh_official_market_universe",
                task_id="hk-universe-1",
                message="Refreshing HK universe",
            ),
            "market": "HK",
        },
    )
    monkeypatch.setattr(
        module,
        "get_data_fetch_lock",
        lambda: _FakeLock({"HK": {"task_id": "hk-universe-1"}}),
    )
    monkeypatch.setattr(module, "get_workload_coordination", lambda: _FakeWorkload({}))
    monkeypatch.setattr(
        "app.services.task_registry_service.still_in_broker",
        lambda task_ids, *, cache=True: {task_id: False for task_id in task_ids},
    )
    stale_now = datetime(2026, 6, 23, 6, 0, tzinfo=timezone.utc)

    assert module.reconcile_stale_market_activities(db_session, now=stale_now) == 0
    stored = module._load_market_activity(db_session, "HK")
    assert stored["status"] == "running"
    assert stored["task_id"] == "hk-universe-1"


def test_reconcile_keeps_unscoped_fundamentals_refresh_holding_shared_lease_on_non_us_primary(
    db_session, monkeypatch
):
    """Unscoped refresh_all_fundamentals holds the shared (None) workload lease
    while recording activity under the installation's primary market (e.g. HK)."""
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        {
            **_persisted_running_record(
                stage_key="fundamentals",
                task_name="app.tasks.fundamentals_tasks.refresh_all_fundamentals",
                task_id="shared-fundamentals-1",
                message="Refreshing fundamentals",
            ),
            "market": "HK",
        },
    )
    monkeypatch.setattr(
        module,
        "get_workload_coordination",
        lambda: _FakeWorkload({None: {"task_id": "shared-fundamentals-1"}}),
    )
    monkeypatch.setattr(
        "app.services.task_registry_service.still_in_broker",
        lambda task_ids, *, cache=True: {task_id: False for task_id in task_ids},
    )
    stale_now = datetime(2026, 6, 23, 6, 0, tzinfo=timezone.utc)

    assert module.reconcile_stale_market_activities(db_session, now=stale_now) == 0
    assert module._load_market_activity(db_session, "HK")["status"] == "running"

    # A different task holding the shared lease must not keep this row alive.
    monkeypatch.setattr(
        module,
        "get_workload_coordination",
        lambda: _FakeWorkload({None: {"task_id": "other-task"}}),
    )
    assert module.reconcile_stale_market_activities(db_session, now=stale_now) == 1
    assert module._load_market_activity(db_session, "HK")["status"] == "failed"


def test_reconcile_preserves_stale_activity_with_same_id_retry_in_broker(
    db_session, monkeypatch
):
    """An official universe refresh waiting on a Celery retry releases its lock
    while its retry message stays in the broker."""
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        {
            **_persisted_running_record(
                stage_key="universe",
                task_name="app.tasks.universe_tasks.refresh_official_market_universe",
                task_id="hk-universe-retry-1",
                message="Refreshing HK universe",
            ),
            "market": "HK",
        },
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock({}))
    monkeypatch.setattr(
        "app.services.task_registry_service.still_in_broker",
        lambda task_ids, *, cache=True: {task_id: True for task_id in task_ids},
    )
    stale_now = datetime(2026, 6, 23, 6, 0, tzinfo=timezone.utc)

    assert module.reconcile_stale_market_activities(db_session, now=stale_now) == 0
    assert module._load_market_activity(db_session, "HK")["status"] == "running"


def test_verified_live_same_id_retry_resumes_after_reconciliation_only_failure(
    db_session, monkeypatch
):
    """Even if reconciliation marked a stale row failed during a retry gap, a
    verified live retry with the same task_id can resume and complete it; a
    genuine task failure or an unowned retry cannot."""
    from app.services import market_activity_service as module

    _persist_activity_row(
        db_session,
        {
            **_persisted_running_record(
                stage_key="universe",
                task_name="app.tasks.universe_tasks.refresh_official_market_universe",
                task_id="hk-universe-retry-2",
                message="Refreshing HK universe",
            ),
            "market": "HK",
        },
    )
    monkeypatch.setattr(module, "get_data_fetch_lock", lambda: _FakeLock({}))
    monkeypatch.setattr(
        "app.services.task_registry_service.still_in_broker",
        lambda task_ids, *, cache=True: {task_id: False for task_id in task_ids},
    )
    stale_now = datetime(2026, 6, 23, 6, 0, tzinfo=timezone.utc)
    assert module.reconcile_stale_market_activities(db_session, now=stale_now) == 1
    assert module._load_market_activity(db_session, "HK")["status"] == "failed"

    # Without holding the lock, the same task_id cannot overwrite the failure.
    module.mark_market_activity_started(
        db_session,
        market="HK",
        stage_key="universe",
        lifecycle="weekly_refresh",
        task_name="app.tasks.universe_tasks.refresh_official_market_universe",
        task_id="hk-universe-retry-2",
        message="Unowned retry",
    )
    assert module._load_market_activity(db_session, "HK")["status"] == "failed"

    # Once the retry acquires the lock, it cleanly resumes running and completes.
    monkeypatch.setattr(
        module,
        "get_data_fetch_lock",
        lambda: _FakeLock({"HK": {"task_id": "hk-universe-retry-2"}}),
    )
    module.mark_market_activity_started(
        db_session,
        market="HK",
        stage_key="universe",
        lifecycle="weekly_refresh",
        task_name="app.tasks.universe_tasks.refresh_official_market_universe",
        task_id="hk-universe-retry-2",
        message="Retrying HK universe",
    )
    assert module._load_market_activity(db_session, "HK")["status"] == "running"

    module.mark_market_activity_completed(
        db_session,
        market="HK",
        stage_key="universe",
        lifecycle="weekly_refresh",
        task_name="app.tasks.universe_tasks.refresh_official_market_universe",
        task_id="hk-universe-retry-2",
        message="HK universe refreshed",
    )
    stored = module._load_market_activity(db_session, "HK")
    assert stored["status"] == "completed"
    assert stored["message"] == "HK universe refreshed"


def test_reconcile_does_not_overwrite_a_completion_committed_mid_pass(
    tmp_path, monkeypatch
):
    """Two-session race: a worker that commits completed while reconcile checks
    Redis must keep its committed completion."""
    from app.services import market_activity_service as module

    db_url = f"sqlite:///{tmp_path / 'activity_race.db'}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    reconciler_db = factory()
    worker_db = factory()
    try:
        _persist_activity_row(
            reconciler_db,
            _persisted_running_record(
                stage_key="scan",
                task_name="app.interfaces.tasks.feature_store_tasks.build_daily_snapshot",
                task_id="scan-race-1",
                message="Running market scan",
            ),
        )

        class _RacingCoordination:
            def get_market_workload_holder(self, market=None):
                module.mark_market_activity_completed(
                    worker_db,
                    market="US",
                    stage_key="scan",
                    lifecycle="daily_refresh",
                    task_name="app.interfaces.tasks.feature_store_tasks.build_daily_snapshot",
                    task_id="scan-race-1",
                    message="Scan completed",
                )
                return None

        monkeypatch.setattr(
            module, "get_workload_coordination", lambda: _RacingCoordination()
        )
        monkeypatch.setattr(module, "_utcnow_iso", lambda: "2026-06-23T06:00:00+00:00")

        assert module.reconcile_stale_market_activities(reconciler_db) == 0
        worker_db.expire_all()
        stored = module._load_market_activity(worker_db, "US")
        assert stored["status"] == "completed"
        assert stored["message"] == "Scan completed"
    finally:
        reconciler_db.close()
        worker_db.close()
        engine.dispose()

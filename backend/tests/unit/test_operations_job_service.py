"""Unit tests for the Operations job inventory service."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import threading
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest
import redis

from app.services import operations_job_service
from app.services.operations_job_service import OperationsJobService, _JobRecord
from app.services.runtime_activity_contract import progress_mode


def _queued_message(*, task_id: str, task_name: str, args: list | None = None, kwargs: dict | None = None) -> bytes:
    body = base64.b64encode(
        json.dumps([args or [], kwargs or {}, {"callbacks": None, "errbacks": None, "chain": None, "chord": None}]).encode()
    ).decode()
    payload = {
        "body": body,
        "headers": {
            "id": task_id,
            "task": task_name,
        },
        "properties": {
            "correlation_id": task_id,
            "body_encoding": "base64",
        },
    }
    return json.dumps(payload).encode()


class _FakeBroker:
    def __init__(self, messages_by_queue: dict[str, list[bytes]]) -> None:
        self.messages_by_queue = {
            queue: list(messages)
            for queue, messages in messages_by_queue.items()
        }

    def lrange(self, queue_name: str, _start: int, _end: int) -> list[bytes]:
        return list(self.messages_by_queue.get(queue_name, []))

    def lrem(self, queue_name: str, _count: int, raw: bytes) -> int:
        queue = self.messages_by_queue.get(queue_name, [])
        try:
            queue.remove(raw)
        except ValueError:
            return 0
        return 1


class _FakeInspect:
    def stats(self):
        return {}

    def active(self):
        return {}

    def reserved(self):
        return {}

    def scheduled(self):
        return {}

    def active_queues(self):
        return {}


class _ConcurrentOnlyInspect:
    """Answers only once all five broadcasts are in flight at the same time."""

    def __init__(self) -> None:
        self._all_in_flight = threading.Barrier(5, timeout=5)

    def _reply(self):
        self._all_in_flight.wait()
        return {}

    def stats(self):
        return self._reply()

    def active(self):
        return self._reply()

    def reserved(self):
        return self._reply()

    def scheduled(self):
        return self._reply()

    def active_queues(self):
        return self._reply()


def test_inspect_jobs_broadcasts_its_five_commands_together():
    # Each broadcast waits out its whole timeout; one after another, five of
    # them made every Operations poll take five timeouts.
    service = OperationsJobService()
    inspect = _ConcurrentOnlyInspect()
    service._inspect = lambda connection=None: inspect

    assert service._inspect_jobs() == ([], [], set())


def test_concurrent_job_listings_cannot_deadlock_the_broker_pool(monkeypatch):
    # Control.broadcast holds the connection it broadcasts on while
    # Mailbox._publish takes another from the broker pool for its producer. On
    # Redis, ten broadcasts can hold every pooled connection before any reaches
    # its producer; the gate makes that interleaving happen every time.
    from contextlib import contextmanager

    from celery import Celery
    from kombu.pidbox import Mailbox

    pool_limit = 10
    app = Celery("inspect-pool-check", broker="memory://", set_as_current=False)
    app.conf.broker_pool_limit = pool_limit
    monkeypatch.setattr(operations_job_service, "celery_app", app)

    arrived = []
    all_waiting = threading.Event()
    lock = threading.Lock()
    acquire_producer = Mailbox.producer_or_acquire

    @contextmanager
    def gated_producer(self, producer=None, channel=None):
        with lock:
            arrived.append(1)
            if len(arrived) >= pool_limit:
                all_waiting.set()
        all_waiting.wait(timeout=5)
        with acquire_producer(self, producer, channel) as acquired:
            yield acquired

    monkeypatch.setattr(Mailbox, "producer_or_acquire", gated_producer)
    service = OperationsJobService()
    listings = []
    threads = [
        threading.Thread(target=lambda: listings.append(service._inspect_jobs()), daemon=True)
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert len(arrived) == 15
    assert listings == [([], [], set())] * 3


def _lease_snapshot(*, external_holder=None, market_holders=None):
    return {
        "external_fetch_global": external_holder,
        "market_workload": market_holders or {"US": None, "HK": None, "JP": None, "TW": None},
    }


def test_list_jobs_marks_data_fetch_queue_as_waiting_for_global_external_lease():
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker(
        {
            "data_fetch_hk": [
                _queued_message(
                    task_id="fetch-hk-1",
                    task_name="app.tasks.cache_tasks.smart_refresh_cache",
                    kwargs={"market": "HK"},
                )
            ]
        }
    )
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: []
    service._job_backend.get_status = MagicMock(return_value=None)

    lock = MagicMock()
    lock.get_current_task.return_value = None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = {
            "task_id": "fetch-us-1",
            "task_name": "app.tasks.cache_tasks.smart_refresh_cache",
        }
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {
            "US": None,
            "HK": None,
            "JP": None,
            "TW": None,
        }

        payload = service.list_jobs(MagicMock())

    assert payload["jobs"][0]["task_id"] == "fetch-hk-1"
    assert payload["jobs"][0]["state"] == "waiting"
    assert payload["jobs"][0]["wait_reason"] == "waiting_for_external_fetch_global"
    assert any(queue["queue"] == "data_fetch_hk" and queue["depth"] == 1 for queue in payload["queues"])


def test_list_jobs_surfaces_stuck_lock_holder_without_worker_inspect():
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: []
    service._job_backend.get_status = MagicMock(return_value=None)

    stale_heartbeat = (datetime.now(timezone.utc) - timedelta(minutes=45)).isoformat()
    started_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

    lock = MagicMock()
    lock.get_current_task.side_effect = lambda market=None: {
        "task_id": "fetch-us-lock",
        "task_name": "app.tasks.cache_tasks.smart_refresh_cache",
        "started_at": started_at,
        "last_heartbeat": stale_heartbeat,
        "lock_key": "data_fetch_job_lock:us",
    } if market == "US" else None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {
            "US": None,
            "HK": None,
            "JP": None,
            "TW": None,
        }

        payload = service.list_jobs(MagicMock())

    stuck_job = next(job for job in payload["jobs"] if job["task_id"] == "fetch-us-lock")
    assert stuck_job["state"] == "stuck"
    assert stuck_job["cancel_strategy"] == "force_cancel_refresh"
    assert stuck_job["queue"] == "data_fetch_us"


def _minutes_ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


@pytest.mark.parametrize(
    ("activity_status", "minutes_since_progress", "heartbeat", "expected_state", "expected_strategy"),
    [
        ("running", 45, None, "stuck", "force_cancel_refresh"),
        ("running", 1, None, "running", "unsupported"),
        # A retry keeps its task id, and the reducer drops its running writes
        # after a failed one, so a failed record's age says nothing.
        ("failed", 45, None, "running", "unsupported"),
        # A killed price refresh can leave its heartbeat for the next holder.
        ("running", 1, _minutes_ago(150), "running", "unsupported"),
    ],
)
def test_lock_holder_without_price_heartbeat_is_judged_by_its_activity_progress(
    activity_status, minutes_since_progress, heartbeat, expected_state, expected_strategy
):
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: [
        {
            "market": "US",
            "stage_key": "fundamentals",
            "status": activity_status,
            "task_name": "app.tasks.fundamentals_tasks.refresh_all_fundamentals",
            "task_id": "fundamentals-us",
            "updated_at": _minutes_ago(minutes_since_progress),
        }
    ]
    service._job_backend.get_status = MagicMock(return_value=None)

    lock = MagicMock()
    lock.get_current_task.side_effect = lambda market=None: {
        "task_id": "fundamentals-us",
        "task_name": "refresh_all_fundamentals",
        "started_at": _minutes_ago(120),
        "last_heartbeat": heartbeat,
        "lock_key": "data_fetch_job_lock:us",
    } if market == "US" else None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {
            "US": None,
            "HK": None,
            "JP": None,
            "TW": None,
        }

        payload = service.list_jobs(MagicMock())

    job = next(job for job in payload["jobs"] if job["task_id"] == "fundamentals-us")
    assert job["state"] == expected_state
    assert job["cancel_strategy"] == expected_strategy


def _list_jobs_with_market_holders(service, market_holders):
    lock = MagicMock()
    lock.get_current_task.return_value = None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {
            "US": None,
            "HK": None,
            "JP": None,
            "TW": None,
            **market_holders,
        }

        return service.list_jobs(MagicMock())


@pytest.mark.parametrize(
    ("stage_key", "task_name"),
    [
        ("scan", "app.interfaces.tasks.feature_store_tasks.build_daily_snapshot"),
        ("market_rs", "app.tasks.market_rs_tasks.bootstrap_balanced_market_rs"),
    ],
)
def test_orphaned_market_job_stage_lists_on_its_market_jobs_queue(stage_key, task_name):
    """Break caught: a stuck scan or Market RS row listed on data_fetch_us,
    sending the operator to the wrong worker."""
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: [
        {
            "market": "US",
            "stage_key": stage_key,
            "status": "running",
            "task_name": task_name,
            "task_id": f"{stage_key}-us",
            "updated_at": _minutes_ago(45),
        }
    ]
    service._job_backend.get_status = MagicMock(return_value=None)

    payload = _list_jobs_with_market_holders(service, {})

    job = next(job for job in payload["jobs"] if job["task_id"] == f"{stage_key}-us")
    assert (job["state"], job["queue"]) == ("stale", "market_jobs_us")


@pytest.mark.parametrize(
    ("market", "task_id", "task_name", "minutes_ago", "ttl_seconds", "expected"),
    [
        pytest.param(
            "US",
            "market-job-1",
            "app.tasks.group_rank_tasks.calculate_daily_group_rankings",
            45,
            5400,
            {"state": "stale", "queue": "market_jobs_us"},
            id="orphaned_market_lease_is_stale",
        ),
        pytest.param(
            "HK",
            "scan-hk-1",
            "app.tasks.scan_tasks.run_bulk_scan",
            50,
            120,
            {"state": "stuck", "queue": "user_scans_hk"},
            id="near_expiry_market_lease_is_stuck",
        ),
        pytest.param(
            "US",
            "fetch-us-1",
            "app.tasks.cache_tasks.smart_refresh_cache",
            5,
            6000,
            {"queue": "data_fetch_us"},
            id="data_fetch_task_keeps_data_fetch_queue_label",
        ),
    ],
)
def test_list_jobs_reports_market_lease_holders(market, task_id, task_name, minutes_ago, ttl_seconds, expected):
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: []
    service._job_backend.get_status = MagicMock(return_value=None)

    payload = _list_jobs_with_market_holders(
        service,
        {
            market: {
                "task_id": task_id,
                "task_name": task_name,
                "started_at": (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat(),
                "ttl_seconds": ttl_seconds,
            }
        },
    )

    lease_job = next(job for job in payload["jobs"] if job["task_id"] == task_id)
    assert {key: lease_job[key] for key in expected} == expected


def test_list_jobs_surfaces_runtime_activity_progress_fields():
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: [
        {
            "market": "US",
            "lifecycle": "bootstrap",
            "stage_key": "prices",
            "stage_label": "Price Refresh",
            "status": "running",
            "progress_mode": "determinate",
            "percent": 42.0,
            "current": 420,
            "total": 1000,
            "message": "Batch 5/12 · refreshing prices",
            "task_name": "app.tasks.cache_tasks.smart_refresh_cache",
            "task_id": "task-us",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    ]
    service._job_backend.get_status = MagicMock(return_value=None)

    lock = MagicMock()
    lock.get_current_task.return_value = None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {
            "US": None,
            "HK": None,
            "JP": None,
            "TW": None,
        }

        payload = service.list_jobs(MagicMock())

    job = next(job for job in payload["jobs"] if job["task_id"] == "task-us")
    assert job["progress_mode"] == "determinate"
    assert job["percent"] == 42.0
    assert job["current"] == 420
    assert job["total"] == 1000
    assert job["message"] == "Batch 5/12 · refreshing prices"


def test_progress_mode_keeps_active_100_percent_indeterminate():
    assert progress_mode("running", 100.0, 3750, 3750) == "indeterminate"
    assert progress_mode("waiting", None, 3750, 3750) == "indeterminate"
    assert progress_mode("stale", 100.0, 3750, 3750) == "indeterminate"
    assert progress_mode("completed", 100.0, 3750, 3750) == "determinate"


class _InspectWithRunningTask(_FakeInspect):
    def active(self):
        return {
            "datafetch-global@host": [
                {
                    "id": "task-fetch-us",
                    "name": "app.tasks.cache_tasks.smart_refresh_cache",
                    "kwargs": {"market": "US"},
                    "delivery_info": {"routing_key": "data_fetch_us"},
                    "time_start": datetime.now(timezone.utc).timestamp(),
                }
            ]
        }

    def active_queues(self):
        return {
            "datafetch-global@host": [
                {"name": "data_fetch_us"},
            ]
        }

    def stats(self):
        return {"datafetch-global@host": {}}


_BACKEND_PRICE_PROGRESS = SimpleNamespace(
    status="running",
    current=50,
    total=200,
    percent=25.0,
    message="Batch 1/4 · refreshing prices",
)


@pytest.mark.parametrize(
    ("runtime_progress", "backend_status", "expected"),
    [
        pytest.param(
            None,
            _BACKEND_PRICE_PROGRESS,
            {
                "progress_mode": "determinate",
                "percent": 25.0,
                "current": 50,
                "total": 200,
                "message": "Batch 1/4 · refreshing prices",
            },
            id="falls_back_to_job_backend_progress_for_active_worker_task",
        ),
        pytest.param(
            {"progress_mode": "indeterminate", "message": "Batch 1/4 · refreshing prices"},
            None,
            {"progress_mode": "determinate", "current": 50, "total": 200, "message": "Batch 1/4 · refreshing prices"},
            id="recomputes_runtime_progress_mode_from_counts",
        ),
        pytest.param(
            {"progress_mode": "determinate", "message": None},
            _BACKEND_PRICE_PROGRESS,
            {"progress_mode": "determinate", "message": "Batch 1/4 · refreshing prices"},
            id="reads_backend_message_even_when_runtime_counts_are_determinate",
        ),
    ],
)
def test_list_jobs_resolves_active_worker_task_progress(runtime_progress, backend_status, expected):
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _InspectWithRunningTask()
    runtime_records = []
    if runtime_progress is not None:
        runtime_records.append(
            {
                "market": "US",
                "lifecycle": "bootstrap",
                "stage_key": "prices",
                "stage_label": "Price Refresh",
                "status": "running",
                "percent": None,
                "current": 50,
                "total": 200,
                "task_name": "app.tasks.cache_tasks.smart_refresh_cache",
                "task_id": "task-fetch-us",
                "updated_at": datetime.now(timezone.utc).isoformat(),
                **runtime_progress,
            }
        )
    service._runtime_activity_records = lambda _db: runtime_records
    service._job_backend.get_status = MagicMock(return_value=backend_status)

    payload = _list_jobs_with_market_holders(service, {})

    job = next(job for job in payload["jobs"] if job["task_id"] == "task-fetch-us")
    assert {key: job[key] for key in expected} == expected


def test_cancel_job_removes_queued_task_and_revokes():
    service = OperationsJobService()
    raw = _queued_message(
        task_id="queued-1",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        kwargs={"market": "US"},
    )
    broker = _FakeBroker({"data_fetch_us": [raw]})
    service._broker = lambda: broker
    service._record_cancel_action = lambda *args, **kwargs: None
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="queued-1",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        queue="data_fetch_us",
        market="US",
        state="queued",
        worker=None,
        age_seconds=None,
        wait_reason=None,
        heartbeat_lag_seconds=None,
        cancel_strategy="revoke_and_remove_from_queue",
    )

    with patch.object(service, "broker_queue_names", return_value=["data_fetch_us"]), patch(
        "app.services.operations_job_service.celery_app.control.revoke"
    ) as mock_revoke:
        result = service.cancel_job(MagicMock(), "queued-1")

    assert result["status"] == "accepted"
    assert broker.messages_by_queue["data_fetch_us"] == []
    mock_revoke.assert_called_once_with("queued-1", terminate=False)


def test_cancel_job_uses_scan_cancel_strategy_for_running_scan():
    service = OperationsJobService()
    service._record_cancel_action = lambda *args, **kwargs: None
    service._cancel_scan = lambda _db, scan_id: ("accepted", f"cancelled:{scan_id}")
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="scan-task-1",
        task_name="app.tasks.scan_tasks.run_bulk_scan",
        queue="user_scans_hk",
        market="HK",
        state="running",
        worker="userscans-hk@host",
        age_seconds=10.0,
        wait_reason=None,
        heartbeat_lag_seconds=None,
        cancel_strategy="scan_cancel",
        args=["scan-001", ["0700.HK"], {"min_price": 10}],
        kwargs={"market": "HK"},
    )

    result = service.cancel_job(MagicMock(), "scan-task-1")

    assert result["status"] == "accepted"
    assert result["cancel_strategy"] == "scan_cancel"
    assert result["message"] == "cancelled:scan-001"


def test_cancel_scan_queues_bootstrap_publish_instead_of_building_inline():
    scans = MagicMock()
    scans.get_by_scan_id.return_value = SimpleNamespace(status="running")
    uow = MagicMock()
    uow.__enter__.return_value = uow
    uow.scans = scans

    with (
        patch("app.infra.db.uow.SqlUnitOfWork", return_value=uow),
        patch("app.services.ui_snapshot_service.safe_publish_scan_bootstrap") as mock_publish,
        patch("app.tasks.scan_tasks.publish_scan_bootstrap_snapshots.apply_async") as mock_enqueue,
    ):
        status, _ = OperationsJobService()._cancel_scan(MagicMock(), "scan-001")

    assert status == "accepted"
    scans.update_status.assert_called_once_with("scan-001", "cancelled")
    mock_publish.assert_not_called()
    mock_enqueue.assert_called_once_with(args=["scan-001"], retry=False, connection=ANY)


def test_cancel_job_force_releases_market_lease_for_stale_market_job():
    service = OperationsJobService()
    service._record_cancel_action = lambda *args, **kwargs: None
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="market-job-1",
        task_name="app.tasks.group_rank_tasks.calculate_daily_group_rankings",
        queue="market_jobs_us",
        market="US",
        state="stale",
        worker=None,
        age_seconds=3600,
        wait_reason=None,
        heartbeat_lag_seconds=None,
        cancel_strategy="force_release_market_lease",
    )

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination:
        mock_get_coordination.return_value.release_market_workload.return_value = True

        result = service.cancel_job(MagicMock(), "market-job-1")

    assert result["status"] == "accepted"
    assert result["cancel_strategy"] == "force_release_market_lease"
    mock_get_coordination.return_value.release_market_workload.assert_called_once_with("market-job-1", market="US")


def test_force_cancel_refresh_releases_scoped_lock_and_coordination_leases():
    service = OperationsJobService()
    service._record_cancel_action = lambda *args, **kwargs: None
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="fetch-us-lock",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        queue="data_fetch_us",
        market="US",
        state="stuck",
        worker=None,
        age_seconds=7200,
        wait_reason=None,
        heartbeat_lag_seconds=7200,
        cancel_strategy="force_cancel_refresh",
    )

    lock = MagicMock()
    lock.get_any_current_task.return_value = {
        "task_id": "fetch-us-lock",
        "task_name": "app.tasks.cache_tasks.smart_refresh_cache",
        "last_heartbeat": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        "lock_key": "data_fetch_job_lock:us",
    }
    price_cache = MagicMock()

    with patch("app.services.operations_job_service.get_data_fetch_lock", return_value=lock), patch(
        "app.services.operations_job_service.get_workload_coordination"
    ) as mock_get_coordination, patch(
        "app.wiring.bootstrap.get_price_cache", return_value=price_cache
    ):
        result = service.cancel_job(MagicMock(), "fetch-us-lock")

    assert result["status"] == "accepted"
    lock.force_release.assert_called_once_with(market="us")
    mock_get_coordination.return_value.release_market_workload.assert_called_once_with("fetch-us-lock", market="us")
    mock_get_coordination.return_value.release_external_fetch.assert_called_once_with("fetch-us-lock")
    price_cache.clear_warmup_heartbeat.assert_called_once_with(market="us")


def test_cancel_job_refuses_when_the_strategy_changed_since_the_operator_saw_it():
    service = OperationsJobService()
    audit = MagicMock()
    service._record_cancel_action = audit
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="queued-1",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        queue="data_fetch_us",
        market="US",
        state="reserved",
        worker="datafetch@host",
        age_seconds=None,
        wait_reason=None,
        heartbeat_lag_seconds=None,
        cancel_strategy="revoke",
    )

    with patch("app.services.operations_job_service.celery_app.control.revoke") as mock_revoke:
        result = service.cancel_job(
            MagicMock(), "queued-1", expected_strategy="revoke_and_remove_from_queue"
        )

    assert result["status"] == "conflict"
    assert "reserved" in result["message"]
    mock_revoke.assert_not_called()
    audit.assert_not_called()


class _QueryOnlyInspect:
    """Fails the test if the lookup falls back to the full inventory."""

    def __init__(self, replies):
        self.replies = replies
        self.queried = []

    def query_task(self, task_id):
        self.queried.append(task_id)
        return self.replies

    def __getattr__(self, name):
        raise AssertionError(f"cancel lookup must not call inspect.{name}()")


def test_find_job_record_asks_workers_about_one_task_only():
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    inspect = _QueryOnlyInspect(
        {
            "general@host": {
                "task-1": [
                    "reserved",
                    {
                        "id": "task-1",
                        "name": "app.tasks.breadth_tasks.calculate_daily_breadth",
                        "args": [],
                        "kwargs": {"market": "US"},
                        "delivery_info": {"routing_key": "market_jobs_us"},
                    },
                ]
            },
            "other@host": {},
        }
    )
    service._inspect = lambda connection=None: inspect

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination:
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {"US": None}
        record = service._find_job_record(MagicMock(), "task-1")

    assert inspect.queried == ["task-1"]
    assert record.state == "reserved"
    assert record.cancel_strategy == "revoke"
    assert record.queue == "market_jobs_us"


def test_find_job_record_prefers_the_worker_state_over_a_broker_duplicate():
    """A redelivered task can be in the broker list and on a worker at once;
    list_jobs shows the worker state, so the lookup must too (no false 409)."""
    service = OperationsJobService()
    raw = _queued_message(task_id="task-1", task_name="app.tasks.cache_tasks.smart_refresh_cache")
    service._broker = lambda: _FakeBroker({"celery": [raw]})
    service._inspect = lambda connection=None: _QueryOnlyInspect(
        {"general@host": {"task-1": ["reserved", {
            "id": "task-1", "name": "app.tasks.cache_tasks.smart_refresh_cache",
            "args": [], "kwargs": {}, "delivery_info": {"routing_key": "celery"},
        }]}}
    )

    with patch.object(service, "broker_queue_names", return_value=["celery"]), patch(
        "app.services.operations_job_service.get_workload_coordination"
    ) as mock_get_coordination:
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {}
        record = service._find_job_record(MagicMock(), "task-1")

    assert record.state == "reserved"
    assert record.cancel_strategy == "revoke"


def test_list_jobs_marks_rows_with_an_accepted_cancel_request():
    service = OperationsJobService()
    raw = _queued_message(
        task_id="scan-task-1",
        task_name="app.tasks.scan_tasks.run_bulk_scan",
        kwargs={"market": "US"},
    )
    service._broker = lambda: _FakeBroker({"user_scans_us": [raw]})
    service._inspect = lambda connection=None: _FakeInspect()
    service._runtime_activity_records = lambda _db: []

    def _action(task_id, outcome, timestamp, strategy="scan_cancel"):
        return SimpleNamespace(value=json.dumps({
            "task_id": task_id, "strategy": strategy, "outcome": outcome, "timestamp": timestamp,
        }))

    db = MagicMock()
    db.query.return_value.filter.return_value.filter.return_value.all.return_value = [
        _action("scan-task-1", "accepted", "2026-10-13T10:00:00+00:00"),
        _action("scan-task-1", "accepted", "2026-10-13T10:05:00+00:00"),
        _action("scan-task-1", "blocked", "2026-10-13T10:09:00+00:00", strategy="revoke"),
        SimpleNamespace(value="not json"),
    ]
    lock = MagicMock()
    lock.get_current_task.return_value = None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock", return_value=lock
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {"US": None}
        payload = service.list_jobs(db)

    job = next(job for job in payload["jobs"] if job["task_id"] == "scan-task-1")
    assert job["cancel_requested_at"] == "2026-10-13T10:05:00+00:00"
    assert job["cancel_requested_strategy"] == "scan_cancel"


def test_force_actions_do_not_mark_rows_cancel_requested():
    db = MagicMock()
    db.query.return_value.filter.return_value.filter.return_value.all.return_value = [
        SimpleNamespace(value=json.dumps({
            "task_id": "lease-1", "strategy": "force_release_market_lease",
            "outcome": "accepted", "timestamp": "2026-10-13T10:00:00+00:00",
        })),
    ]

    assert OperationsJobService()._cancel_requests(db) == {}


_ETA_REQUEST = {
    "id": "eta-1",
    "name": "app.tasks.cache_tasks.smart_refresh_cache",
    "args": [],
    "kwargs": {"market": "US"},
    "delivery_info": {"routing_key": "data_fetch_us"},
}


def test_eta_scheduled_job_lists_and_resolves_as_revoke():
    """An ETA task is held by a worker, not in the broker list or worker
    requests: the listing and the cancel lookup must agree it is revoked."""

    class _EtaInspect(_FakeInspect):
        def scheduled(self):
            return {"datafetch@host": [{"eta": "2026-10-14T00:00:00", "request": _ETA_REQUEST}]}

        def query_task(self, _task_id):
            return {"datafetch@host": {}}

    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({})
    service._inspect = lambda connection=None: _EtaInspect()
    service._runtime_activity_records = lambda _db: []
    lock = MagicMock()
    lock.get_current_task.return_value = None

    with patch("app.services.operations_job_service.get_workload_coordination") as mock_get_coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock", return_value=lock
    ):
        mock_get_coordination.return_value.get_external_fetch_holder.return_value = None
        mock_get_coordination.return_value.get_market_workload_holders.return_value = {"US": None}
        listed = next(job for job in service.list_jobs(MagicMock())["jobs"] if job["task_id"] == "eta-1")
        record = service._find_job_record(MagicMock(), "eta-1")

    assert listed["cancel_strategy"] == "revoke"
    assert record is not None
    assert record.cancel_strategy == "revoke"


def test_scan_cancel_resolves_scan_id_from_task_id_for_lease_only_rows():
    service = OperationsJobService()
    service._record_cancel_action = lambda *args, **kwargs: None
    cancelled = []
    service._cancel_scan = lambda _db, scan_id: cancelled.append(scan_id) or ("accepted", "ok")
    service._find_job_record = lambda _db, _task_id: _JobRecord(
        task_id="scan-task-9",
        task_name="app.tasks.scan_tasks.run_bulk_scan",
        queue="user_scans_us",
        market="US",
        state="running",
        worker=None,
        age_seconds=60,
        wait_reason=None,
        heartbeat_lag_seconds=None,
        cancel_strategy="scan_cancel",
        args=[],
        kwargs={"market": "US"},
        source="market_lease",
    )
    db = MagicMock()
    db.query.return_value.filter.return_value.scalar.return_value = "scan-009"

    result = service.cancel_job(db, "scan-task-9", expected_strategy="scan_cancel")

    assert result["status"] == "accepted"
    assert cancelled == ["scan-009"]


RELEASE = "app.tasks.daily_market_pipeline_tasks.release_daily_market_pipeline_claim"


def _stage_message(task_id, task_name, *, kwargs=None, errbacks=None, chain=None) -> bytes:
    body = base64.b64encode(json.dumps(
        [[], kwargs or {}, {"callbacks": None, "errbacks": errbacks, "chain": chain, "chord": None}]
    ).encode()).decode()
    return json.dumps({
        "body": body,
        "headers": {"id": task_id, "task": task_name},
        "properties": {"correlation_id": task_id, "body_encoding": "base64"},
    }).encode()


def _release_sig(market="US", token="tok-1"):
    return {"task": RELEASE, "args": [], "kwargs": {"market": market, "token": token}, "immutable": True}


def _remove(raw, queue="data_fetch_us", task_id="stage-1"):
    service = OperationsJobService()
    broker = _FakeBroker({queue: [raw]})
    service._broker = lambda: broker
    with patch.object(service, "broker_queue_names", return_value=[queue]), patch(
        "app.services.operations_job_service.celery_app.control.revoke"
    ), patch("app.services.operations_job_service.get_workload_coordination") as coordination:
        removed, _ = service._remove_queued_task(task_id=task_id)
    return removed, coordination.return_value


def test_removing_a_queued_pipeline_stage_releases_its_chain_claim():
    # Revoking a queued stage fires no errback, so without this the market's
    # pipeline reads Skipped until the claim's 20h expiry (#602).
    raw = _stage_message(
        "stage-1", "app.tasks.cache_tasks.smart_refresh_cache",
        kwargs={"market": "US"}, errbacks=[_release_sig()],
    )

    removed, coordination = _remove(raw)

    assert removed is True
    coordination.release_pipeline_chain.assert_called_once_with("tok-1", market="US")


def test_chain_claim_is_read_from_a_real_celery_stage_message():
    """Guards the embed format against Celery itself, not a hand-built body:
    the first stage of a chain with link_error carries the release in errbacks."""
    from celery import chain
    from kombu.serialization import dumps

    from app.celery_app import celery_app
    from app.tasks.daily_market_pipeline_tasks import release_daily_market_pipeline_claim

    release = release_daily_market_pipeline_claim.si(market="US", token="a" * 32)
    pipeline = chain(
        celery_app.signature("app.tasks.cache_tasks.smart_refresh_cache", kwargs={"market": "US"}),
        celery_app.signature("app.tasks.group_rank_tasks.calculate_daily_group_rankings", kwargs={"market": "US"}),
        release,
    )
    steps, _ = pipeline.prepare_steps((), {}, pipeline.tasks, link_error=release)
    first = steps[-1]
    message = celery_app.amqp.as_task_v2(
        "stage-1", first.task, kwargs=first.kwargs,
        errbacks=first.options.get("link_error"), chain=list(reversed(steps[:-1])),
    )
    _, _, body = dumps(message.body, "json")
    raw = json.dumps({
        "body": base64.b64encode(body.encode() if isinstance(body, str) else body).decode(),
        "headers": message.headers,
        "properties": {"body_encoding": "base64"},
    }).encode()

    record = OperationsJobService()._parse_queue_message(raw, "data_fetch_us")

    assert record.chain_claim == ("US", "a" * 32)


def test_removing_the_queued_release_stage_itself_releases_the_claim():
    raw = _stage_message("stage-1", RELEASE, kwargs={"market": "HK", "token": "tok-9"})

    _, coordination = _remove(raw, queue="market_jobs_hk")

    coordination.release_pipeline_chain.assert_called_once_with("tok-9", market="HK")


def test_removing_an_ordinary_queued_task_releases_no_claim():
    raw = _stage_message("stage-1", "app.tasks.cache_tasks.cleanup_orphaned_scans")

    _, coordination = _remove(raw, queue="celery")

    coordination.release_pipeline_chain.assert_not_called()


def test_a_failed_claim_release_does_not_undo_the_removal():
    raw = _stage_message("stage-1", "app.tasks.cache_tasks.smart_refresh_cache", errbacks=[_release_sig()])
    service = OperationsJobService()
    broker = _FakeBroker({"data_fetch_us": [raw]})
    service._broker = lambda: broker
    with patch.object(service, "broker_queue_names", return_value=["data_fetch_us"]), patch(
        "app.services.operations_job_service.celery_app.control.revoke"
    ), patch("app.services.operations_job_service.get_workload_coordination") as coordination:
        coordination.return_value.release_pipeline_chain.side_effect = ConnectionError("redis down")
        removed, _ = service._remove_queued_task(task_id="stage-1")

    assert removed is True
    assert broker.messages_by_queue["data_fetch_us"] == []


def test_a_failed_revoke_after_removal_still_releases_the_claim():
    raw = _stage_message("stage-1", "app.tasks.cache_tasks.smart_refresh_cache", errbacks=[_release_sig()])
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker({"data_fetch_us": [raw]})
    with patch.object(service, "broker_queue_names", return_value=["data_fetch_us"]), patch(
        "app.services.operations_job_service.celery_app.control.revoke", side_effect=ConnectionError("broker")
    ), patch("app.services.operations_job_service.get_workload_coordination") as coordination:
        try:
            service._remove_queued_task(task_id="stage-1")
        except ConnectionError:
            pass

    coordination.return_value.release_pipeline_chain.assert_called_once_with("tok-1", market="US")


def test_operator_release_is_owner_checked_and_audited():
    service = OperationsJobService()
    audit = MagicMock()
    service._record_cancel_action = audit
    with patch("app.services.operations_job_service.get_workload_coordination") as coordination:
        coordination.return_value.release_pipeline_chain.side_effect = [True, False]
        first = service.release_pipeline_chain(MagicMock(), "US", "tok-1")
        second = service.release_pipeline_chain(MagicMock(), "US", "tok-1")

    assert (first["status"], second["status"]) == ("accepted", "blocked")
    coordination.return_value.release_pipeline_chain.assert_called_with("tok-1", market="US")
    # Each release is audited intent-first (#613).
    assert [c.kwargs["outcome"] for c in audit.call_args_list] == [
        "requested", "accepted", "requested", "blocked",
    ]
    assert audit.call_args.kwargs["strategy"] == "release_pipeline_chain"


def test_lease_snapshot_lists_only_held_chain_claims():
    holder = {"task_name": "daily_market_pipeline", "task_id": "tok-1", "started_at": "x", "ttl_seconds": 100}
    with patch("app.services.operations_job_service.get_workload_coordination") as coordination:
        coordination.return_value.get_pipeline_chain_holders.return_value = {"US": holder, "HK": None}
        snapshot = OperationsJobService()._lease_snapshot()

    assert snapshot["pipeline_chain"] == {"US": holder}


ROSTER = "operations:worker_queues"
ROSTER_SINCE = "operations:worker_queues_since"


class _FakeHashRedis:
    """Bytes in, bytes out, like the binary-mode cache client."""

    def __init__(self, *, warm=True):
        self.hashes: dict[bytes, dict[bytes, bytes]] = {}
        self.values: dict[bytes, bytes] = {}
        if warm:
            # Kept long enough that every live worker has beaten since.
            self.set(ROSTER_SINCE, (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat())

    @staticmethod
    def _b(value):
        return value if isinstance(value, bytes) else str(value).encode()

    def hset(self, name, mapping):
        self.hashes.setdefault(self._b(name), {}).update(
            {self._b(k): self._b(v) for k, v in mapping.items()}
        )

    def hgetall(self, name):
        return dict(self.hashes.get(self._b(name), {}))

    def hdel(self, name, *keys):
        for key in keys:
            self.hashes.get(self._b(name), {}).pop(self._b(key), None)

    def set(self, name, value, nx=False):
        if nx and self._b(name) in self.values:
            return None
        self.values[self._b(name)] = self._b(value)
        return True

    def get(self, name):
        return self.values.get(self._b(name))


_NO_REDIS = object()


def _list_with_workers(messages_by_queue, active_queues, market_holders=None, *, stats=None, memory=None):
    """list_jobs with the given queued messages and worker replies. memory is
    the cache Redis holding the worker roster (_NO_REDIS: unavailable)."""
    service = OperationsJobService()
    service._broker = lambda: _FakeBroker(messages_by_queue)

    class _Inspect(_FakeInspect):
        def stats(self):
            return stats or {}

        def active_queues(self):
            return active_queues

    service._inspect = lambda connection=None: _Inspect()
    service._runtime_activity_records = lambda _db: []
    service._job_backend.get_status = MagicMock(return_value=None)
    lock = MagicMock()
    lock.get_current_task.return_value = None
    redis_client = None if memory is _NO_REDIS else (memory if memory is not None else _FakeHashRedis())
    with patch("app.services.operations_job_service.get_workload_coordination") as coordination, patch(
        "app.services.operations_job_service.get_data_fetch_lock",
        return_value=lock,
    ), patch("app.services.operations_job_service.get_coordination_redis_client", return_value=redis_client):
        coordination.return_value.get_external_fetch_holder.return_value = None
        coordination.return_value.get_market_workload_holders.return_value = market_holders or {}
        coordination.return_value.get_pipeline_chain_holders.return_value = {}
        return service.list_jobs(MagicMock())


def _jp_refresh():
    return _queued_message(
        task_id="fetch-jp-1",
        task_name="app.tasks.cache_tasks.smart_refresh_cache",
        kwargs={"market": "JP"},
    )


def _beat_once(memory, worker, queues):
    """One heartbeat from a worker, as its background thread sends it."""
    from app.services.operations_job_service import run_worker_queue_heartbeat

    stop = threading.Event()
    stop.set()
    with patch("app.services.operations_job_service.get_coordination_redis_client", return_value=memory):
        run_worker_queue_heartbeat(worker, queues, stop)


def _entry(seen_at, queues=("data_fetch_jp",)):
    return json.dumps({"queues": list(queues), "seen_at": seen_at.isoformat()})


def _consumers(payload):
    return {queue["queue"]: queue["consumers"] for queue in payload["queues"]}


def test_queued_job_on_a_queue_no_responding_worker_reads_says_so():
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"datafetch-global@h": [{"name": "data_fetch_us"}, {"name": "data_fetch_hk"}]},
    )

    job = payload["jobs"][0]
    assert job["task_id"] == "fetch-jp-1"
    assert job["wait_reason"] == "no_worker_for_queue"
    assert _consumers(payload)["data_fetch_jp"] == 0
    assert _consumers(payload)["data_fetch_us"] == 1


def test_no_worker_outranks_waiting_for_the_market_lease():
    # The lease frees eventually; with no worker the job still never runs.
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"datafetch-global@h": [{"name": "data_fetch_us"}]},
        market_holders={"JP": {"task_id": "other", "task_name": "x"}},
    )

    jobs = {job["task_id"]: job for job in payload["jobs"]}
    assert jobs["fetch-jp-1"]["state"] == "waiting"
    assert jobs["fetch-jp-1"]["wait_reason"] == "no_worker_for_queue"


def test_served_queue_keeps_no_wait_reason():
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"datafetch-jp@h": [{"name": "data_fetch_jp"}]},
    )

    assert payload["jobs"][0]["wait_reason"] is None


def test_no_inspect_reply_is_unknown_not_unserved():
    # A timed-out inspect (or a busy solo-pool worker) answers nothing; that
    # must not read as "no worker".
    payload = _list_with_workers({"data_fetch_jp": [_jp_refresh()]}, {})

    assert payload["jobs"][0]["wait_reason"] is None
    assert _consumers(payload)["data_fetch_jp"] is None


def test_a_busy_silent_worker_counts_by_its_heartbeat():
    # Local solo pool: one datafetch worker reads every data_fetch queue and
    # answers no inspect while it fetches; its heartbeat thread still runs.
    memory = _FakeHashRedis()
    _beat_once(memory, "datafetch-global@h", ["data_fetch_jp", "data_fetch_us"])

    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )

    assert payload["jobs"][0]["wait_reason"] is None
    assert _consumers(payload)["data_fetch_jp"] == 1


def test_a_worker_that_stopped_beating_drops_out_within_minutes():
    memory = _FakeHashRedis()
    memory.hset(ROSTER, {"datafetch-global@h": _entry(datetime.now(timezone.utc) - timedelta(minutes=6))})

    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )

    assert payload["jobs"][0]["wait_reason"] == "no_worker_for_queue"
    # Pruned, not just skipped: Docker worker names change on every restart.
    assert b"datafetch-global@h" not in memory.hgetall(ROSTER)


def test_a_lost_roster_reads_unknown_until_every_worker_could_beat():
    # The cache Redis was flushed while the solo datafetch worker is busy:
    # its entry is gone until its next beat, so zero cannot be asserted yet.
    memory = _FakeHashRedis(warm=False)

    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )

    assert payload["jobs"][0]["wait_reason"] is None
    assert _consumers(payload)["data_fetch_jp"] is None
    assert memory.get(ROSTER_SINCE) is not None

    # Two beats later every live worker has re-entered; JP has none.
    memory.set(ROSTER_SINCE, (datetime.now(timezone.utc) - timedelta(minutes=3)).isoformat())
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )
    assert payload["jobs"][0]["wait_reason"] == "no_worker_for_queue"


def test_a_worker_whose_queues_did_not_answer_makes_counts_unknown():
    # It answered stats but missed the active_queues broadcast, and has no
    # roster entry: it may read data_fetch_jp.
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        stats={"general@h": {}, "datafetch-global@h": {}},
    )

    assert payload["jobs"][0]["wait_reason"] is None
    assert _consumers(payload)["data_fetch_jp"] is None


def test_without_the_cache_redis_counts_are_unknown():
    # No roster means a busy silent worker cannot be ruled out.
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=_NO_REDIS,
    )

    assert payload["jobs"][0]["wait_reason"] is None


def test_worker_ready_starts_the_heartbeat_with_its_queues():
    from app.celery_app import _register_worker_queues

    sender = SimpleNamespace(
        hostname="datafetch-global@h",
        app=SimpleNamespace(
            amqp=SimpleNamespace(queues=SimpleNamespace(consume_from={"data_fetch_us": object(), "data_fetch_jp": object()}))
        ),
    )
    with patch("app.services.operations_job_service.start_worker_queue_heartbeat") as start:
        _register_worker_queues(sender)

    start.assert_called_once_with("datafetch-global@h", ["data_fetch_jp", "data_fetch_us"])


def test_worker_ready_registration_never_blocks_worker_start():
    from app.celery_app import _register_worker_queues

    with patch("app.services.operations_job_service.start_worker_queue_heartbeat") as start:
        _register_worker_queues(SimpleNamespace(hostname="w@h"))  # no app attribute

    start.assert_not_called()


def test_a_redis_error_does_not_stop_the_heartbeat():
    import redis

    failing = MagicMock()
    failing.hset.side_effect = redis.ConnectionError("down")
    _beat_once(failing, "datafetch-global@h", ["data_fetch_jp"])  # no raise


def test_a_worker_answering_with_no_queues_reads_none():
    # An explicit empty list is a known zero, not a missing reply.
    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"datafetch-global@h": []},
    )

    assert payload["jobs"][0]["wait_reason"] == "no_worker_for_queue"


def test_a_roster_entry_with_non_string_queues_is_ignored():
    memory = _FakeHashRedis()
    memory.hset(ROSTER, {"datafetch-global@h": json.dumps({"queues": [{}], "seen_at": datetime.now(timezone.utc).isoformat()})})

    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )

    assert payload["jobs"][0]["wait_reason"] == "no_worker_for_queue"


def test_a_corrupt_roster_entry_is_ignored():
    memory = _FakeHashRedis()
    memory.hset(ROSTER, {"datafetch-global@h": "not json"})

    payload = _list_with_workers(
        {"data_fetch_jp": [_jp_refresh()]},
        {"general@h": [{"name": "celery"}]},
        memory=memory,
    )

    assert payload["jobs"][0]["wait_reason"] == "no_worker_for_queue"


class _RosterRedis:
    def __init__(self, *, since, roster, worker_queues=None):
        self.since = since
        self.roster = roster
        self.worker_queues = worker_queues or {}

    def set(self, key, value, nx=False):
        return None

    def get(self, key):
        return self.since.isoformat().encode() if self.since else None

    def hgetall(self, key):
        return {
            name.encode(): json.dumps({
                "queues": self.worker_queues.get(name, ["q"]),
                "seen_at": seen_at.isoformat(),
            }).encode()
            for name, seen_at in self.roster.items()
        }


_ALL_ANSWERED = object()


def _held(
    *,
    active,
    reserved=_ALL_ANSWERED,
    scheduled=_ALL_ANSWERED,
    roster=None,
    roster_age_minutes=10,
    client=None,
    worker_queues=None,
    queues=None,
    ignore_workers=None,
):
    now = datetime.now(timezone.utc)
    answered = {} if active is None else {worker: [] for worker in active}
    inspect = MagicMock()
    inspect.active.return_value = active
    inspect.reserved.return_value = answered if reserved is _ALL_ANSWERED else reserved
    inspect.scheduled.return_value = answered if scheduled is _ALL_ANSWERED else scheduled
    client = client or _RosterRedis(
        since=now - timedelta(minutes=roster_age_minutes),
        roster={
            name: now - timedelta(seconds=age)
            for name, age in ({} if roster is None else roster).items()
        },
        worker_queues=worker_queues,
    )
    with patch(
        "app.services.operations_job_service.celery_app.control.inspect", return_value=inspect
    ), patch("app.services.operations_job_service.get_coordination_redis_client", return_value=client):
        return operations_job_service.held_task_ids(
            queues=queues, ignore_workers=ignore_workers
        )


def test_held_task_ids_reads_running_reserved_and_scheduled_tasks():
    assert _held(
        active={"a@1": [{"id": "running"}]},
        reserved={"a@1": [{"id": "reserved"}]},
        scheduled={"a@1": [{"request": {"id": "retrying"}}]},
        roster={"a@1": 10},
    ) == {"running", "reserved", "retrying"}


def test_held_task_ids_ignores_a_worker_that_stopped_beating():
    assert _held(active={"a@1": []}, roster={"a@1": 10, "killed@2": 301}) == set()


def test_held_task_ids_is_unknown_while_a_beating_worker_is_silent():
    assert _held(active={"a@1": []}, roster={"a@1": 10, "busy-solo@2": 30}) is None


def test_held_task_ids_is_unknown_while_a_stalled_worker_is_remembered():
    assert _held(active={"a@1": []}, roster={"a@1": 10, "stalled@2": 299}) is None


def test_held_task_ids_is_unknown_while_the_roster_is_young():
    assert _held(active={"a@1": []}, roster={"a@1": 10}, roster_age_minutes=1) is None


def test_held_task_ids_is_unknown_when_no_worker_answers():
    assert _held(active=None) is None


def test_held_task_ids_is_unknown_when_a_later_inspect_call_gets_no_reply():
    assert _held(active={"a@1": []}, reserved=None) is None
    assert _held(active={"a@1": []}, scheduled=None) is None


def test_held_task_ids_is_unknown_when_a_beating_worker_skips_one_inspect_call():
    assert _held(
        active={"a@1": [], "b@2": []},
        reserved={"a@1": []},
        scheduled={"a@1": [], "b@2": []},
        roster={"a@1": 10, "b@2": 10},
    ) is None


def test_held_task_ids_is_unknown_with_a_corrupt_roster_entry():
    client = _RosterRedis(since=datetime.now(timezone.utc) - timedelta(minutes=10), roster={})
    client.hgetall = lambda key: {b"a@1": b"not json"}

    assert _held(active={"a@1": []}, client=client) is None


def test_held_task_ids_is_unknown_when_the_roster_cannot_be_read():
    client = _RosterRedis(since=datetime.now(timezone.utc) - timedelta(minutes=10), roster={})
    client.hgetall = MagicMock(side_effect=redis.ConnectionError("down"))

    assert _held(active={"a@1": []}, client=client) is None


def test_held_task_ids_for_some_queues_ignores_a_silent_worker_on_other_queues():
    """Break caught: a busy social or general worker that skips inspect making
    every pipeline-stage liveness check unknown, so a dead chain is never freed."""
    busy_elsewhere = dict(
        active={"pipeline@1": [{"id": "stage"}]},
        roster={"pipeline@1": 10, "social@2": 10},
        worker_queues={"pipeline@1": ["market_jobs_us", "data_fetch_us"], "social@2": ["social_ingestion"]},
    )

    assert _held(**busy_elsewhere, queues={"market_jobs_us", "data_fetch_us"}) == {"stage"}
    assert _held(**busy_elsewhere) is None


def test_held_task_ids_for_some_queues_is_unknown_while_their_worker_is_silent():
    assert _held(
        active={"social@2": []},
        roster={"pipeline@1": 10, "social@2": 10},
        worker_queues={"pipeline@1": ["market_jobs_us"], "social@2": ["social_ingestion"]},
        queues={"market_jobs_us"},
    ) is None


def test_held_task_ids_ignores_silent_solo_reconciler_while_requiring_other_workers():
    """Break caught: a solo general worker executing reconcile_task_runs cannot
    answer its own inspect, which otherwise makes every pass return None."""
    # Other workers answered; only the executing solo reconciler is silent.
    assert _held(
        active={"datafetch@1": [{"id": "live-fetch"}]},
        roster={"general@1": 10, "datafetch@1": 10},
        ignore_workers={"general@1"},
    ) == {"live-fetch"}

    # Solo reconciler is the only live worker left (others stopped beating).
    assert _held(
        active=None,
        reserved=None,
        scheduled=None,
        roster={"general@1": 10, "killed@2": 301},
        ignore_workers={"general@1"},
    ) == set()

    # Another live worker is also silent -> still fails closed (None).
    assert _held(
        active=None,
        reserved=None,
        scheduled=None,
        roster={"general@1": 10, "busy-datafetch@2": 10},
        ignore_workers={"general@1"},
    ) is None

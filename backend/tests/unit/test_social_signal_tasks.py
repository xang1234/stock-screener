from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
from app.domain.social_signals.records import (
    SocialReadRequest,
    SocialRunResult,
    SocialSourceBatch,
    SocialSourceOutcome,
    SourceTestOutcome,
)
import pytest

from tests.unit.repositories.test_social_signal_writer import batch, store, writer


NOW = datetime(2026, 9, 7, 12, tzinfo=timezone.utc)


def test_all_social_tasks_route_only_to_dedicated_queue_and_schedule_is_six_hourly():
    from app.celery_app import _social_refresh_hour_expression, celery_app
    names = (
        "refresh_social_signals", "resume_social_analysis", "validate_social_source",
    )
    for name in names:
        task = f"app.interfaces.tasks.social_signal_tasks.{name}"
        assert celery_app.conf.task_routes[task] == {"queue": "social_ingestion"}
    entry = celery_app.conf.beat_schedule["social-signal-refresh-six-hourly"]
    assert entry["task"].endswith("refresh_social_signals")
    assert entry["options"] == {"queue": "social_ingestion"}
    assert str(entry["schedule"]) == "<crontab: 17 0,6,12,18 * * * (m/h/dM/MY/d)>"
    assert _social_refresh_hour_expression(3) == "0,3,6,9,12,15,18,21"


def test_scheduled_run_identity_uses_configured_refresh_cadence(monkeypatch):
    from app.config import settings
    from app.wiring.use_case_factories import _social_run_id

    monkeypatch.setattr(settings, "social_refresh_hours", 3)
    midnight = datetime(2026, 9, 7, 0, 17, tzinfo=timezone.utc)
    five_thirty = datetime(2026, 9, 7, 2, 30, tzinfo=timezone.utc)

    assert _social_run_id("scheduled", midnight) != _social_run_id(
        "scheduled", five_thirty
    )


def test_refresh_delivery_uses_runtime_use_case_and_schedules_only_analysis_pause(monkeypatch):
    from app.interfaces.tasks import social_signal_tasks as tasks
    from app.wiring import use_case_factories
    seen = []

    class UseCase:
        async def execute(self, origin, now):
            seen.append((origin, now))
            return SocialRunResult("run-1", "live", "deferred", False, (), ("analysis_incomplete",))

    monkeypatch.setattr(use_case_factories, "get_refresh_social_signals_use_case", lambda: UseCase())
    monkeypatch.setattr(tasks, "_schedule_resume", lambda run_id, now: seen.append(("resume", run_id, now)))
    result = tasks.refresh_social_signals.run("scheduled", NOW.isoformat())
    assert result["reason_codes"] == ["analysis_incomplete"]
    assert seen == [("scheduled", NOW), ("resume", "run-1", NOW)]


def test_off_delivery_is_a_noop_and_does_not_schedule_resume(monkeypatch):
    from app.interfaces.tasks import social_signal_tasks as tasks
    from app.wiring import use_case_factories

    class UseCase:
        async def execute(self, origin, now):
            return SocialRunResult("", "off", "skipped", False, (), ("social_runtime_unavailable",))

    monkeypatch.setattr(use_case_factories, "get_refresh_social_signals_use_case", lambda: UseCase())
    monkeypatch.setattr(tasks, "_schedule_resume", lambda *_: (_ for _ in ()).throw(AssertionError("scheduled")))
    assert tasks.refresh_social_signals.run()["processing_status"] == "skipped"


@pytest.mark.parametrize(("second_status", "expected"), [
    ("failed", "failed-collection"),
    ("pending", None),
])
def test_budget_resume_needs_one_collected_source_and_every_source_settled(
    db_session, monkeypatch, second_status, expected
):
    from sqlalchemy.orm import sessionmaker

    from app import database
    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSourceRegistry,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    registry = db_session.get(SocialSourceRegistry, 1)
    if registry is None:
        registry = SocialSourceRegistry(id=1, version=1)
        db_session.add(registry)
    elif registry.version is None:
        registry.version = 1
    registry.mode, registry.provider = "live", "official"
    db_session.add(SocialSignalRun(
        id="failed-collection", registry_id=1, registry_version=registry.version,
        mode="live", provider="official", status="running",
        source_outcomes_json={
            "1": {"read_status": "success"},
            "2": {"read_status": second_status},
        },
        application_progress_json={
            "sources": {"1": {}, "2": {}},
            "observations": {"1": {}, "2": {}},
        },
        feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
    ))
    db_session.commit()
    monkeypatch.setattr(
        database,
        "SessionLocal",
        sessionmaker(db_session.get_bind(), expire_on_commit=False),
    )

    assert tasks._latest_resumable_run(NOW) == expected


def test_budget_resume_ignores_generation_with_replay_descendant(
    db_session, monkeypatch
):
    from sqlalchemy.orm import sessionmaker

    from app import database
    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSourceRegistry,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    registry = db_session.get(SocialSourceRegistry, 1)
    if registry is None:
        registry = SocialSourceRegistry(id=1, version=1)
        db_session.add(registry)
    elif registry.version is None:
        registry.version = 1
    registry.mode, registry.provider = "live", "official"
    source_state = {
        "sources": {"1": {}, "2": {}},
        "observations": {"1": {}, "2": {}},
    }
    outcomes = {
        "1": {"read_status": "success"},
        "2": {"read_status": "success"},
    }
    db_session.add_all([
        SocialSignalRun(
            id="deferred-source", registry_id=1,
            registry_version=registry.version, mode="live", provider="official",
            status="running", source_outcomes_json=outcomes,
            application_progress_json=source_state, feature_run_ids_json={},
            exposure_dates_json={}, coverage_json={}, created_at=NOW,
        ),
        SocialSignalRun(
            id="published-replay", registry_id=1,
            registry_version=registry.version, mode="live", provider="official",
            status="published", source_outcomes_json=outcomes,
            application_progress_json={
                **source_state,
                "replay": {"saved_run_id": "deferred-source"},
            },
            feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
            created_at=NOW + timedelta(hours=1),
            completed_at=NOW + timedelta(hours=1),
            published_at=NOW + timedelta(hours=1),
        ),
    ])
    db_session.commit()
    monkeypatch.setattr(
        database,
        "SessionLocal",
        sessionmaker(db_session.get_bind(), expire_on_commit=False),
    )

    assert tasks._latest_resumable_run(NOW) is None


def test_budget_resume_ignores_generations_older_than_the_evidence_window(
    db_session, monkeypatch
):
    from sqlalchemy.orm import sessionmaker

    from app import database
    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSourceRegistry,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    registry = db_session.get(SocialSourceRegistry, 1)
    if registry is None:
        registry = SocialSourceRegistry(id=1, version=1)
        db_session.add(registry)
    elif registry.version is None:
        registry.version = 1
    registry.mode, registry.provider = "live", "official"

    def collected(run_id, age):
        return SocialSignalRun(
            id=run_id, registry_id=1, registry_version=registry.version,
            mode="live", provider="official", status="running",
            source_outcomes_json={"1": {"read_status": "success"}, "2": {"read_status": "success"}},
            application_progress_json={"sources": {"1": {}, "2": {}}, "observations": {"1": {}, "2": {}}},
            feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
            created_at=NOW - age,
        )

    db_session.add(collected("aged", timedelta(days=16)))
    db_session.commit()
    monkeypatch.setattr(
        database,
        "SessionLocal",
        sessionmaker(db_session.get_bind(), expire_on_commit=False),
    )

    assert tasks._latest_resumable_run(NOW) is None
    db_session.add(collected("recent", timedelta(days=1)))
    db_session.commit()
    assert tasks._latest_resumable_run(NOW) == "recent"


def test_budget_resume_skips_generations_older_than_the_latest_publication(
    db_session, monkeypatch
):
    from sqlalchemy.orm import sessionmaker

    from app import database
    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSourceRegistry,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    registry = db_session.get(SocialSourceRegistry, 1)
    if registry is None:
        registry = SocialSourceRegistry(id=1, version=1)
        db_session.add(registry)
    elif registry.version is None:
        registry.version = 1
    registry.mode, registry.provider = "live", "official"
    state = {"sources": {"1": {}, "2": {}}, "observations": {"1": {}, "2": {}}}
    outcomes = {"1": {"read_status": "success"}, "2": {"read_status": "failed"}}

    def run(run_id, status, hours, **progress):
        return SocialSignalRun(
            id=run_id, registry_id=1, registry_version=registry.version,
            mode="live", provider="official", status=status,
            source_outcomes_json=outcomes, application_progress_json={**state, **progress},
            feature_run_ids_json={}, exposure_dates_json={}, coverage_json={},
            created_at=NOW + timedelta(hours=hours),
        )

    db_session.add_all([
        run("stale", "running", 0),
        run("closed", "failed", -1, failure={"reason_code": "generation_superseded"}),
        run("analysis-failed", "failed", -2, failure={"reason_code": "analysis_failed", "work_ids": []}),
        run("published", "published", 1),
    ])
    db_session.commit()
    monkeypatch.setattr(
        database,
        "SessionLocal",
        sessionmaker(db_session.get_bind(), expire_on_commit=False),
    )

    assert tasks._latest_resumable_run(NOW) is None
    # A resume scheduled for the budget reset names its run explicitly.
    from app.wiring import use_case_factories
    monkeypatch.setattr(use_case_factories, "get_refresh_social_signals_use_case",
                        lambda: (_ for _ in ()).throw(AssertionError("replayed")))
    assert tasks.resume_social_analysis.run("stale") == {
        "status": "skipped", "reason_codes": ["generation_superseded"],
    }
    # A generation a later publication closed in state is skipped the same way.
    assert tasks.resume_social_analysis.run("closed") == {
        "status": "skipped", "reason_codes": ["generation_superseded"],
    }
    # An admin retry of the published generation itself still replays.
    with pytest.raises(AssertionError, match="replayed"):
        tasks.resume_social_analysis.run("published")
    # So does a deliberate retry of a generation whose own analysis failed.
    with pytest.raises(AssertionError, match="replayed"):
        tasks.resume_social_analysis.run("analysis-failed")


def test_source_task_returns_redacted_typed_outcome_without_outer_provider_retry(monkeypatch):
    from app.interfaces.tasks import social_signal_tasks as tasks
    from app.wiring import use_case_factories

    class UseCase:
        def execute(self, source_id, actor):
            return SourceTestOutcome("official", "provider_error", 0, NOW, "invalid_provider_schema")

    monkeypatch.setattr(use_case_factories, "get_validate_social_source_use_case", lambda: UseCase())
    result = tasks.validate_social_source.run(9, "admin")
    assert result == {
        "provider": "official", "status": "provider_error", "sample_count": 0,
        "tested_at": NOW.isoformat(), "reason_code": "invalid_provider_schema",
    }


class Redis:
    def __init__(self):
        self.values = {}
        self.ttls = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.values:
            return False
        self.values[key], self.ttls[key] = value, ex
        return True

    def ttl(self, key):
        return self.ttls.get(key, -2)

    def get(self, key):
        return self.values.get(key)

    def register_script(self, script):
        def release(*, keys, args):
            if self.values.get(keys[0]) == args[0]:
                del self.values[keys[0]]
                return 1
            return 0
        return release


def test_redis_lease_owner_cannot_be_released_by_another_worker():
    from app.services.social_signal_runtime_gate import RedisSocialSignalGate
    gate = RedisSocialSignalGate(Redis())
    assert gate.acquire("owner-a", 30)
    assert not gate.acquire("owner-b", 30)
    gate.release("owner-b")
    assert not gate.acquire("owner-b", 30)
    gate.release("owner-a")
    assert gate.acquire("owner-b", 30)


def test_llm_request_gate_serializes_callers_and_retains_start_spacing():
    from app.services.social_signal_runtime_gate import RedisSocialLLMRequestGate

    redis = Redis()
    first = RedisSocialLLMRequestGate(redis)
    second = RedisSocialLLMRequestGate(redis)

    assert first.acquire("owner-a", 600)
    assert not second.acquire("owner-b", 600)
    first.mark_started(5)
    first.release("owner-a")

    assert second.acquire("owner-b", 600)
    assert second.wait_seconds() == 5


def test_manual_cooldown_is_shared_but_separate_from_provider_lease():
    from app.services.social_signal_runtime_gate import RedisSocialSignalGate
    gate = RedisSocialSignalGate(Redis())
    assert gate.acquire_manual_cooldown("manual-1", 3600) == (True, 3600)
    assert gate.acquire_manual_cooldown("manual-2", 3600) == (False, 3600)
    assert gate.acquire("scheduled", 60) is True


def test_provider_cooldown_survives_provider_reconstruction_without_another_read():
    from app.services.social_signal_runtime_gate import (
        RedisSocialSignalGate,
        SharedCooldownSocialProvider,
    )

    request = SocialReadRequest(
        "request-1", "9", "123", "initial", NOW, 5, NOW - timedelta(days=14),
    )

    class RateLimitedProvider:
        def __init__(self):
            self.calls = 0

        def read_source(self, value):
            self.calls += 1
            return SocialSourceBatch(value, (), SocialSourceOutcome(
                "failed", "failed", "limited", ("rate_limited",), (),
                None, None, 0, None, "rate_limited",
                rate_limit_reset_at=NOW + timedelta(minutes=10),
            ))

    redis = Redis()
    first = RateLimitedProvider()
    initial = SharedCooldownSocialProvider(
        "official", first, RedisSocialSignalGate(redis), clock=lambda: NOW,
    ).read_source(request)
    second = RateLimitedProvider()
    replay = SharedCooldownSocialProvider(
        "official", second, RedisSocialSignalGate(redis), clock=lambda: NOW,
    ).read_source(request)

    assert initial.outcome.error_code == "rate_limited" and first.calls == 1
    assert replay.outcome.error_code == "rate_limited" and second.calls == 0
    assert replay.outcome.rate_limit_reset_at == NOW + timedelta(minutes=10)


def test_task_registry_rejects_manual_refresh_inside_shared_cooldown():
    from app.services.task_registry_service import TaskCooldownError, TaskRegistryService

    class Gate:
        def acquire_manual_cooldown(self, owner, ttl):
            return False, 47

    service = TaskRegistryService(social_gate=Gate())
    with pytest.raises(TaskCooldownError) as error:
        service.trigger_task("social-signal-refresh", object())
    assert error.value.retry_after == 47


def test_task_registry_releases_manual_cooldown_when_dispatch_fails(db_session):
    from app.services.social_signal_runtime_gate import RedisSocialSignalGate
    from app.services.task_registry_service import TaskRegistryService

    class BrokenTask:
        def apply_async(self, **_kwargs):
            raise RuntimeError("broker unavailable")

    gate = RedisSocialSignalGate(Redis())
    service = TaskRegistryService(social_gate=gate)
    service._task_imports["social-signal-refresh"] = BrokenTask()

    with pytest.raises(RuntimeError, match="broker unavailable"):
        service.trigger_task("social-signal-refresh", db_session)

    assert gate.acquire_manual_cooldown("next-attempt", 3600) == (True, 3600)


def test_scheduled_run_ids_collapse_duplicate_deliveries_within_one_cadence_slot():
    from app.wiring.use_case_factories import _social_run_id

    first = _social_run_id("scheduled", datetime(2026, 9, 7, 12, 18, tzinfo=timezone.utc))
    duplicate = _social_run_id("scheduled", datetime(2026, 9, 7, 13, 5, tzinfo=timezone.utc))
    next_slot = _social_run_id("scheduled", datetime(2026, 9, 7, 18, 18, tzinfo=timezone.utc))

    assert first == duplicate
    assert first != next_slot


def test_task_registry_projects_db_runtime_and_dispatches_manual_refresh_to_social_queue(db_session):
    from app.services.social_source_admin_service import SocialSourceAdminService
    from app.services.task_registry_service import TaskRegistryService

    admin = SocialSourceAdminService(db_session)
    admin.ensure_seed_sources()
    service = TaskRegistryService(social_gate=SimpleNamespace(
        acquire_manual_cooldown=lambda owner, ttl: (True, ttl)
    ))
    task = next(item for item in service.get_all_scheduled_tasks(db_session)
                if item["name"] == "social-signal-refresh")
    assert task["is_enabled"] is False

    db_session.rollback()
    runtime = admin.read_runtime()
    admin.apply_runtime("validation", "official", runtime.version, "admin")
    task = next(item for item in service.get_all_scheduled_tasks(db_session)
                if item["name"] == "social-signal-refresh")
    assert task["is_enabled"] is True

    calls = []
    service._task_imports["social-signal-refresh"] = SimpleNamespace(
        apply_async=lambda **kwargs: calls.append(kwargs) or SimpleNamespace(id="social-task-1")
    )
    result = service.trigger_task("social-signal-refresh", db_session)
    assert calls == [{
        "kwargs": {"origin": "manual"},
        "headers": None,
        "task_id": result["task_id"],
        "queue": "social_ingestion",
    }]


@pytest.mark.asyncio
async def test_manual_refresh_endpoint_returns_retry_after_during_cooldown(monkeypatch):
    from app.api.v1 import config, tasks as api
    from app.database import get_db
    from app.main import app
    from app.services import server_auth
    from app.services.task_registry_service import TaskCooldownError

    class Service:
        def trigger_task(self, task_name, db):
            raise TaskCooldownError(47)

    monkeypatch.setattr(api, "get_task_registry_service", lambda: Service())
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    app.dependency_overrides[get_db] = lambda: object()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/v1/tasks/social-signal-refresh/run",
                headers={"X-Admin-Key": "admin-secret"},
            )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "47"
    assert response.json()["detail"] == "manual_refresh_cooldown"


@pytest.mark.asyncio
async def test_generic_social_refresh_endpoint_requires_admin_key(monkeypatch):
    from app.api.v1 import config, tasks as api
    from app.database import get_db
    from app.main import app
    from app.services import server_auth

    class Service:
        called = False

        def trigger_task(self, task_name, db):
            self.called = True
            return {
                "task_id": "unexpected", "task_name": task_name,
                "status": "queued", "execution_id": 1, "message": "queued",
            }

    service = Service()
    monkeypatch.setattr(api, "get_task_registry_service", lambda: service)
    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(config.settings, "admin_api_key", "admin-secret")
    app.dependency_overrides[get_db] = lambda: object()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post("/api/v1/tasks/social-signal-refresh/run")
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 401
    assert service.called is False


def test_resume_scan_leaves_prepared_payload_unloaded_and_publish_still_reads_it(
    store, monkeypatch
):
    from dataclasses import replace
    from decimal import Decimal

    from sqlalchemy import event, inspect

    from app import database
    from app.domain.social_signals.records import SocialSnapshotRecord
    from app.infra.db.models.social_signals import SocialSignalRun
    from app.interfaces.tasks import social_signal_tasks as tasks

    def collected(w, run_id, hours):
        w.create_run(run_id, NOW + timedelta(hours=hours))
        for source in (1, 2):
            observed = batch(source, age=hours)
            w.persist_observations(replace(observed, posts=(), outcome=replace(
                observed.outcome, received_count=0,
                observed_oldest_at=None, observed_newest_at=None,
            )), run_id=run_id)

    w = writer(store)
    collected(w, "staged", 0)
    w.prepare_run("staged", (SocialSnapshotRecord(
        "staged", "AAA", "AAA", "US", "watch", Decimal("80"), None, None, (),
        ("post_cap",), NOW - timedelta(days=1), "AAA", "AAA",
    ),), NOW)
    collected(w, "collecting", -1)
    monkeypatch.setattr(database, "SessionLocal", store)
    loaded = []

    def record(target, _context):
        loaded.append(target)

    event.listen(SocialSignalRun, "load", record)
    try:
        assert tasks._latest_resumable_run(NOW) == "collecting"
    finally:
        event.remove(SocialSignalRun, "load", record)

    assert [run.id for run in loaded] == ["collecting"]
    assert "prepared_json" not in inspect(loaded[0]).dict
    with store() as db:
        version = db.get(SocialSignalRun, "staged").registry_version
    assert w.publish("staged", version).published is True
    assert w.read_run_inputs("staged").work_ids == ()


def attachment_replay_stack(tmp_path, monkeypatch):
    """A real refresh whose first list post carries an image, wired into the task."""
    import json
    from dataclasses import replace

    from app import database
    from app.domain.social_signals.records import SocialAttachmentRef
    from app.interfaces.tasks import social_signal_tasks as tasks
    from app.wiring import use_case_factories
    from tests.unit.use_cases.social_signals.test_refresh import (
        FixtureLLM,
        real_refresh,
    )

    class EvidenceLLM(FixtureLLM):
        def __init__(self):
            super().__init__()
            self.evidence = []

        async def completion(self, **kwargs):
            for post in json.loads(kwargs["messages"][1]["content"])["posts"]:
                self.evidence.append((post["post_id"], [item["text"] for item in post.get("evidence", ())]))
            return await super().completion(**kwargs)

    llm = EvidenceLLM()
    engine, sessions, writer, refresh = real_refresh(
        tmp_path, llm, run_id_factory=lambda origin, now: f"{origin}-{now:%H%M}",
    )
    provider = refresh.providers["official"]
    read = provider.read_source
    image = SocialAttachmentRef("image", "https://pbs.twimg.com/media/p1.jpg")

    def read_with_image(request):
        observed = read(request)
        return replace(observed, posts=tuple(
            replace(post, attachments=(image,)) if post.provider_post_id == "p-1" else post
            for post in observed.posts
        ))
    provider.read_source = read_with_image
    monkeypatch.setattr(database, "SessionLocal", sessions)
    monkeypatch.setattr(use_case_factories, "get_refresh_social_signals_use_case", lambda: refresh)
    monkeypatch.setattr(tasks, "_schedule_resume", lambda *_: (_ for _ in ()).throw(AssertionError("resume")))
    return engine, sessions, writer, refresh, provider, llm


def prepare_attachment(sessions, prepared_at, text):
    from app.models.theme import ContentAttachment

    with sessions.begin() as db:
        attachment = db.query(ContentAttachment).one()
        attachment.status, attachment.prepared_at = "complete", prepared_at
        attachment.original_text, attachment.prepared_text = "Nebius slide", text
        attachment.content_sha256, attachment.final_url = "a" * 64, attachment.url
        attachment.provenance = {"policy_version": "live-attachment-v1"}


@pytest.mark.parametrize("saved_status", ["published", "running", "staged", "failed"])
def test_attachment_evidence_replays_saved_reads_with_new_attachment_text_and_no_x_read(
    tmp_path, monkeypatch, saved_status
):
    import asyncio

    from sqlalchemy import select

    from app.infra.db.models.social_analysis import SocialExtractionWork
    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSignalRunPointer,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    engine, sessions, writer, refresh, provider, llm = attachment_replay_stack(tmp_path, monkeypatch)
    if saved_status == "running":
        # Analysis finished, but the worker died before publication.
        read = refresh.evidence_reader.read

        def interrupted(run_id, as_of):
            refresh.evidence_reader.read = read
            raise RuntimeError("worker lost")
        refresh.evidence_reader.read = interrupted
        with pytest.raises(RuntimeError, match="worker lost"):
            asyncio.run(refresh.execute("scheduled", NOW))
    elif saved_status == "staged":
        # Preparation finished and staged the run, then the worker died before publish.
        publish = writer.publish

        def interrupted_publish(*args, **kwargs):
            writer.publish = publish
            raise RuntimeError("worker lost during publish")
        writer.publish = interrupted_publish
        with pytest.raises(RuntimeError, match="worker lost during publish"):
            asyncio.run(refresh.execute("scheduled", NOW))
    elif saved_status == "failed":
        # Publication failed after staging, closing the collected run with publication_failed.
        inner_publish = writer._publish

        def failing_publish(*args, **kwargs):
            writer._publish = inner_publish
            raise RuntimeError("publication broke")
        writer._publish = failing_publish
        with pytest.raises(RuntimeError, match="publication broke"):
            asyncio.run(refresh.execute("scheduled", NOW))
    else:
        assert asyncio.run(refresh.execute("scheduled", NOW)).published is True
    with sessions() as db:
        assert db.get(SocialSignalRun, "scheduled-1200").status == saved_status
    text = "Nebius ($NBIS) is expanding AI cloud capacity."
    prepare_attachment(sessions, NOW + timedelta(minutes=30), text)
    later = NOW + timedelta(hours=1)
    writer.clock = lambda: later

    result = tasks.refresh_social_signals.run("attachment-evidence", later.isoformat())

    assert (result["run_id"], result["published"]) == ("attachment-evidence-1300", True)
    assert len(provider.requests) == 2  # Only the scheduled run read X.
    # Only the post whose attachment was prepared is analysed again, with its text.
    assert sorted(llm.evidence[:2]) == [("p-1", []), ("p-2", [])]
    assert llm.evidence[2:] == [("p-1", [text])]
    with sessions() as db:
        assert db.get(SocialSignalRunPointer, "latest_published").run_id == "attachment-evidence-1300"
        assert len(db.scalars(select(SocialExtractionWork)).all()) == 3
    engine.dispose()


def test_attachment_evidence_never_reads_x_without_a_saved_generation_to_replay(tmp_path, monkeypatch):
    import asyncio

    from celery.exceptions import MaxRetriesExceededError, Retry

    from app.infra.db.models.social_signals import SocialSignalRun
    from app.interfaces.tasks import social_signal_tasks as tasks

    engine, sessions, writer, refresh, provider, llm = attachment_replay_stack(tmp_path, monkeypatch)
    skipped = {"status": "skipped", "reason_codes": ["no_resumable_generation"]}

    assert tasks.refresh_social_signals.run("attachment-evidence", NOW.isoformat()) == skipped

    # A generation still reading its lists froze as_of before this attachment was prepared;
    # retry until collection settles instead of dropping the evidence or replaying older reads.
    assert asyncio.run(refresh.execute("scheduled", NOW)).published is True
    later = NOW + timedelta(hours=6)
    writer.clock = lambda: later
    writer.create_run("collecting", later)
    with sessions() as db:
        source_ids = sorted(int(sid) for sid in db.get(SocialSignalRun, "collecting").application_progress_json["sources"])
    writer.persist_observations(batch(source_ids[0], age=6), run_id="collecting")

    retry_calls = []
    real_retry = tasks.refresh_social_signals.retry

    def capture_retry(*args, **kwargs):
        retry_calls.append(kwargs)
        return real_retry(*args, **kwargs)

    monkeypatch.setattr(tasks.refresh_social_signals, "retry", capture_retry)
    text = "Nebius ($NBIS) added rack capacity during collection."
    prepare_attachment(sessions, later + timedelta(seconds=15), text)

    with pytest.raises(Retry):
        tasks.refresh_social_signals.run("attachment-evidence", (later + timedelta(seconds=20)).isoformat())
    assert retry_calls == [{"countdown": 30, "max_retries": 20}]
    assert len(provider.requests) == 2

    # Exhausting retries while collection never settles returns skipped instead of failing.
    monkeypatch.setattr(
        tasks.refresh_social_signals,
        "retry",
        lambda *args, **kwargs: (_ for _ in ()).throw(MaxRetriesExceededError()),
    )
    assert tasks.refresh_social_signals.run("attachment-evidence", (later + timedelta(minutes=10)).isoformat()) == {
        "status": "skipped",
        "reason_codes": ["collection_in_progress"],
    }
    assert len(provider.requests) == 2

    # Once the second list read settles, the retried replay uses the new generation and attachment text.
    writer.persist_observations(batch(source_ids[1], age=6), run_id="collecting")
    retry_at = later + timedelta(seconds=50)
    writer.clock = lambda: retry_at
    monkeypatch.setattr(tasks.refresh_social_signals, "retry", real_retry)
    result = tasks.refresh_social_signals.run("attachment-evidence", retry_at.isoformat())
    assert result["published"] is True
    assert len(provider.requests) == 2
    assert any(text in evidence for _, evidence in llm.evidence)
    with sessions() as db:
        replayed = db.get(SocialSignalRun, result["run_id"])
        assert replayed.application_progress_json["replay"]["saved_run_id"] == "collecting"
    engine.dispose()


def test_attachment_evidence_skips_saved_generations_from_other_provider_or_source_pins(
    tmp_path, monkeypatch
):
    import asyncio

    from sqlalchemy import select

    from app.infra.db.models.social_signals import (
        SocialSignalRun,
        SocialSourceConfiguration,
        SocialSourceRegistry,
    )
    from app.interfaces.tasks import social_signal_tasks as tasks

    engine, sessions, writer, refresh, provider, _ = attachment_replay_stack(tmp_path, monkeypatch)
    assert asyncio.run(refresh.execute("scheduled", NOW)).published is True
    skipped = {"status": "skipped", "reason_codes": ["no_resumable_generation"]}

    later = NOW + timedelta(hours=1)
    writer.clock = lambda: later
    with sessions.begin() as db:
        registry = db.get(SocialSourceRegistry, 1)
        registry.provider = "xui"
        registry.version += 1
    assert tasks.refresh_social_signals.run("attachment-evidence", later.isoformat()) == skipped

    with sessions.begin() as db:
        registry = db.get(SocialSourceRegistry, 1)
        registry.provider = "official"
        registry.version += 1
        source = db.scalars(select(SocialSourceConfiguration).order_by(SocialSourceConfiguration.content_source_id)).first()
        source.version += 1
    assert tasks.refresh_social_signals.run("attachment-evidence", (later + timedelta(minutes=5)).isoformat()) == skipped

    with sessions() as db:
        runs = db.scalars(select(SocialSignalRun)).all()
        assert [run.id for run in runs] == ["scheduled-1200"]
    assert len(provider.requests) == 2
    engine.dispose()

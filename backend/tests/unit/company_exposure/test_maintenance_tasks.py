"""Scheduled, provider-free maintenance on the exposure_research queue."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from sqlalchemy import func, select

from app.celery_app import _build_cache_warmup_beat_schedule
from app.models.company_exposure import (
    EvidenceTombstoneEvent,
    ExposureClaimRevision,
    ResearchProviderAttempt,
)
from app.services.company_exposure.holds import HoldRegistry
from app.services.company_exposure.providers import (
    ProviderInput,
    SubscriptionArtifactRunner,
    SubscriptionProvider,
    default_client_factory,
)
from app.services.company_exposure.resources import ResearchResources
from app.services.company_exposure.storage import OriginalStore
from app.tasks.company_exposure_tasks import (
    collect_exposure_evidence,
    refresh_exposure_holds,
)
from tests.fixtures.company_exposure.factory import (
    FakeGoTransport,
    FixedClock,
    verified_claim,
)
from tests.fixtures.company_exposure.research_harness import SHADOW

PREFIX = "app.tasks.company_exposure_tasks."
RUNBOOK = Path(__file__).resolve().parents[4] / "docs/runbooks/company-exposure-map.md"
PAST = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("entry", "task"),
    [
        ("company-exposure-work", "process_exposure_work"),
        ("company-exposure-holds", "refresh_exposure_holds"),
        ("company-exposure-evidence-gc", "collect_exposure_evidence"),
    ],
)
def test_beat_entries_target_the_research_queue_and_expire(entry, task, monkeypatch):
    monkeypatch.setenv("EXPOSURE_RESEARCH_MODE", "shadow")
    schedule = _build_cache_warmup_beat_schedule([])[entry]
    assert schedule["task"] == PREFIX + task
    assert schedule["options"]["queue"] == "exposure_research"
    # A message the worker reaches late is dropped instead of run stale.
    assert 0 < schedule["options"]["expires"] <= 3600
    assert f"`{entry}`" in RUNBOOK.read_text("utf-8")
    # Redis keeps expired messages until a consumer reads them, so with
    # research disabled (and usually no worker) Beat must not publish at all.
    monkeypatch.setenv("EXPOSURE_RESEARCH_MODE", "disabled")
    assert entry not in _build_cache_warmup_beat_schedule([])


def test_invalid_optional_exposure_knobs_do_not_block_beat_schedule_when_disabled(monkeypatch):
    monkeypatch.setenv("EXPOSURE_RESEARCH_MODE", "disabled")
    monkeypatch.setenv("EXPOSURE_LLM_DAILY_REQUEST_LIMIT", "not-an-int")

    schedule = _build_cache_warmup_beat_schedule([])
    assert "company-exposure-work" not in schedule


def test_beat_schedule_reads_exposure_research_mode_from_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("EXPOSURE_RESEARCH_MODE", raising=False)
    monkeypatch.setenv("EXPOSURE_LLM_DAILY_REQUEST_LIMIT", "not-an-int")
    (tmp_path / ".env").write_text("EXPOSURE_RESEARCH_MODE=shadow\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    schedule = _build_cache_warmup_beat_schedule([])
    assert "company-exposure-work" in schedule


@pytest.mark.case("R12")
@pytest.mark.exposure_layer("unit")
def test_hold_refresh_runs_with_research_disabled_and_calls_no_provider(dossier):
    stale = verified_claim(
        "role",
        passage=dossier.passages["role"],
        supported_as_of=PAST.replace(year=2020),
    )
    _, ref = dossier.persist(dossier.attempt(stale))
    (revision_id,) = ref.claim_revision_ids.values()
    dossier.db.commit()

    outcome = refresh_exposure_holds.run(session_factory=lambda: dossier.db)

    assert (outcome["status"], outcome["new_holds"]) == ("completed", 1)
    revision = dossier.db.get(ExposureClaimRevision, revision_id)
    held = HoldRegistry(dossier.db).active_kinds_for_claim(
        revision.claim_id, revision.id
    )
    assert held == {"stale"}
    attempts = select(func.count()).select_from(ResearchProviderAttempt)
    assert dossier.db.execute(attempts).scalar() == 0


def test_hold_refresh_closes_ended_periods(db_session):
    config = replace(SHADOW, daily_request_limit=10, daily_token_limit=100_000)
    resources = ResearchResources(db_session, config, clock=FixedClock(PAST).now)
    transport = FakeGoTransport()
    transport.queue_exception(httpx.ReadTimeout("read"))
    runner = SubscriptionArtifactRunner(
        db_session,
        resources,
        SubscriptionProvider(
            api_key="test-key",
            client_factory=default_client_factory(transport.transport),
        ),
    )
    result = runner.run(
        ProviderInput(
            operation="claim_review",
            messages=[{"role": "user", "content": "Passage: ..."}],
            input_hash="a" * 64,
            policy_hash="b" * 64,
            max_output_tokens=1000,
            logical_operation_key="claim_review:" + "a" * 64,
        )
    )
    db_session.commit()
    period, _ = config.allocation_period(PAST)

    outcome = refresh_exposure_holds.run(
        session_factory=lambda: db_session, config=config
    )

    assert outcome["closed_periods"] == [period]
    # The uncertain call held one request and one token reservation.
    assert outcome["expired_reservations"] == 2
    assert resources.read(result.ticket_id).state == "expired_uncertain"


def test_evidence_gc_removes_old_unreferenced_originals(db_session, tmp_path):
    root = tmp_path / "store"
    config = replace(SHADOW, document_store=str(root))
    store = OriginalStore(
        db_session,
        root,
        max_bytes=config.storage_max_bytes,
        min_free_bytes=0,
    )
    orphan = store.put(
        b"orphan", "text/plain", store.reserve(6, purpose="t", operation_key="o")
    )
    path = store.path_for(orphan.key)
    stamp = path.stat().st_mtime - 40 * 86400
    os.utime(path, (stamp, stamp))
    db_session.commit()

    outcome = collect_exposure_evidence.run(
        session_factory=lambda: db_session,
        config=replace(config, storage_min_free_bytes=0),
    )

    assert (outcome["removed_blobs"], outcome["reclaimed_bytes"]) == (1, 6)
    assert not path.exists()
    assert db_session.query(EvidenceTombstoneEvent).count() == 1


def test_hold_refresh_releases_storage_tickets_abandoned_mid_download(
    db_session, tmp_path
):
    config = replace(SHADOW, document_store=str(tmp_path / "store"))
    store = OriginalStore(
        db_session, config.document_store, max_bytes=10_000, min_free_bytes=0
    )
    abandoned = store.reserve(4_000, purpose="t", operation_key="dead-worker")
    db_session.commit()
    assert store.usage()["reserved_or_used_bytes"] == 4_000
    # Recent tickets belong to live downloads and are left alone.
    assert store.release_abandoned_reservations() == ()

    later = datetime.now(timezone.utc) + timedelta(hours=2)
    assert store.release_abandoned_reservations(as_of=later) == (
        abandoned.reservation_id,
    )
    db_session.commit()
    assert store.usage()["reserved_or_used_bytes"] == 0

    outcome = refresh_exposure_holds.run(
        session_factory=lambda: db_session, config=config
    )
    assert outcome["released_storage_reservations"] == 0

from collections import Counter
from datetime import timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.database import SessionLocal
from app.infra.db.models.social_analysis import SocialLLMAttempt, SocialLLMBudgetDay
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    LEASE_DURATION,
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy_runtime import (
    ProcessingRequest,
    ProviderAttempt,
    ProcessingRequestEvent,
    TaxonomyAuthority,
    TaxonomySourceRevisionLog,
)
from app.services.economic_exposure_extraction import ProviderOutcomeUncertain
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_fence import AuthorityWritesFenced
from app.services.economic_taxonomy_llm_provider import build_economic_taxonomy_provider
from app.services.economic_taxonomy_seed import seed_initial_dimensions
from app.tasks.economic_taxonomy_tasks import (
    POLICY_BUNDLE_VERSION,
    EconomicTaxonomyTaskService,
    build_default_economic_taxonomy_pipeline,
)
from scripts.requeue_economic_processing_requests import main, requeue
from tests.unit.test_economic_taxonomy_llm_provider import (
    NOW,
    outcomes,
    social_request,
    status_error,
)

EMPTY = {"status": "successful_empty", "candidates": []}


def terminal_revisions(request_id):
    with SessionLocal() as db:
        return db.execute(
            select(
                TaxonomySourceRevisionLog.revision_kind,
                TaxonomySourceRevisionLog.revision_number,
            )
            .where(
                TaxonomySourceRevisionLog.logical_source_key
                == f"processing_request:{request_id}"
            )
            .order_by(TaxonomySourceRevisionLog.revision_number)
        ).all()


def test_requeued_uncertain_request_reserves_again_and_completes(monkeypatch):
    request_id, service = social_request(monkeypatch, status_error(529), EMPTY)
    assert service.process(limit=1, worker_id="worker:test")["held"] == 1

    assert requeue(SessionLocal, NOW, apply=True) == Counter(
        {"provider_outcome_uncertain": 1}
    )
    result = service.process(limit=1, worker_id="worker:test")

    assert (result["processed"], result.get("reason")) == (1, None)
    assert outcomes(request_id) == (
        ("completed", "completed"),
        ["uncertain", "success"],
        [("uncertain", None), ("reconciled", Decimal("0.0002"))],
    )
    with SessionLocal() as db:
        keys = db.scalars(
            select(SocialLLMAttempt.logical_operation_key).order_by(SocialLLMAttempt.id)
        ).all()
    assert keys == [str(request_id), f"{request_id}:requeue-1"]
    assert terminal_revisions(request_id) == [("provider_outcome_uncertain", 1)]


def test_a_stale_worker_cannot_take_the_budget_operation_a_requeue_opens(monkeypatch):
    request_id, service = social_request(monkeypatch, status_error(529), EMPTY)
    service.process(limit=1, worker_id="worker:test")
    _provider, reservations = build_economic_taxonomy_provider(SessionLocal)

    with pytest.raises(ProviderOutcomeUncertain):
        reservations.reserve(
            attempt_key="stale-dispatch", logical_request_id=request_id, operation_kind="extract"
        )
    requeue(SessionLocal, NOW, apply=True)
    result = service.process(limit=1, worker_id="worker:test")

    assert (result["processed"], outcomes(request_id)[0]) == (1, ("completed", "completed"))


class WorkerDied(BaseException):
    """The worker process ends while its provider call is in flight."""


def test_a_request_whose_worker_died_mid_call_is_held_until_requeued(monkeypatch):
    sent = []
    request_id, service = social_request(monkeypatch, WorkerDied(), EMPTY, sent=sent)
    with pytest.raises(WorkerDied):
        service.process(limit=1, worker_id="worker:dead")
    later = NOW + LEASE_DURATION
    service.clock = lambda: later

    result = service.process(limit=1, worker_id="worker:test")

    assert (result["held"], result.get("reason")) == (1, None)
    assert outcomes(request_id) == (
        ("terminal_failure", "provider_outcome_uncertain"),
        [None],
        [("uncertain", None)],
    )
    assert len(sent) == 1

    assert requeue(SessionLocal, later, apply=True) == Counter(
        {"provider_outcome_uncertain": 1}
    )
    assert service.process(limit=1, worker_id="worker:test")["processed"] == 1
    assert outcomes(request_id)[0] == ("completed", "completed")
    assert len(sent) == 2
    with SessionLocal() as db:
        cut_off = db.scalar(select(SocialLLMAttempt).order_by(SocialLLMAttempt.id))
        reserved = sum(day.reserved_usd for day in db.scalars(select(SocialLLMBudgetDay)))
    assert reserved == cut_off.estimated_usd


CANDIDATE = {
    "status": "accepted_candidates",
    "candidates": [
        {
            "candidate_key": "memory-pricing",
            "display_name": "Memory pricing",
            "raw_facets": {"industry": "Memory"},
            "mechanism": "Higher memory prices lift producer margins.",
            "evidence_spans": ["Memory pricing rose 0."],
            "relationship_evidence": [],
            "exposure_support": "direct",
            "development_support": "present",
            "candidate_kind": "economic_exposure",
            "securities": [],
            "source_membership_keys": [],
        }
    ],
}


ACCEPTED = {"decisions": [{"candidate_key": "memory-pricing", "decision": "accepted"}]}


def deployed_service(clock, *, with_memory=False):
    """The deployed pipeline over a sealed processing head, with a Memory theme when asked."""
    with SessionLocal.begin() as db:
        repo = EconomicTaxonomyRepository(db)
        draft = repo.create_draft(actor="test", reason="processing head")
        seed_initial_dimensions(repo, draft.id, actor="test")
        if with_memory:
            memory = repo.create_theme(
                draft.id,
                display_name="Memory",
                definition="Memory semiconductor exposure.",
                mechanism="Memory supply and demand",
                lifecycle="established",
                lifecycle_policy_version="lifecycle-v1",
                actor="test",
            )
            repo.assign_facet(
                draft.id, memory.id, "industry", "memory_semiconductors", actor="test"
            )
        db.get(TaxonomyAuthority, 1).processing_taxonomy_version_id = repo.seal_draft(
            draft.id
        ).id
    return EconomicTaxonomyTaskService(
        SessionLocal,
        pipeline=build_default_economic_taxonomy_pipeline(SessionLocal, clock=clock),
        clock=clock,
    )


@pytest.mark.parametrize("new_claimer_reviewing", [False, True], ids=["idle", "reviewing"])
def test_a_worker_that_lost_its_lease_stops_before_its_next_provider_call(
    monkeypatch, new_claimer_reviewing
):
    sent, live = [], []

    def reclaimed_during_extract():
        with SessionLocal() as db:
            EconomicTaxonomyWorkRepository(db).claim_next(
                worker_id="worker:new", now=NOW + LEASE_DURATION
            )
            db.commit()
        if new_claimer_reviewing:
            _provider, reservations = build_economic_taxonomy_provider(SessionLocal)
            live.append(
                reservations.reserve(
                    attempt_key="new-review",
                    logical_request_id=request_id,
                    operation_kind="claim_review",
                )
            )
            live[0].mark_dispatched()
        return CANDIDATE

    request_id, _service = social_request(
        monkeypatch, reclaimed_during_extract, status_error(529), sent=sent
    )
    service = deployed_service(lambda: NOW)

    result = service.process(limit=1, worker_id="worker:slow")

    # The new claimer's call can still fail before dispatch and refund itself.
    for reservation in live:
        reservation.release_pre_dispatch()
    assert len(sent) == 1
    assert result["lease_lost"] == 1
    with SessionLocal() as db:
        request = db.get(ProcessingRequest, request_id)
        assert (request.status, request.lease_owner) == ("leased", "worker:new")


def test_a_slow_healthy_worker_keeps_its_lease_through_review(monkeypatch):
    now = NOW
    renewed_at = NOW + LEASE_DURATION - timedelta(minutes=1)
    seen = []

    def slow_extract():
        nonlocal now
        now = renewed_at
        return CANDIDATE

    def review_while_another_worker_polls():
        with SessionLocal() as db:
            expires_at = db.get(ProcessingRequest, request_id).lease_expires_at
            seen.append(expires_at.replace(tzinfo=timezone.utc))
            seen.append(
                EconomicTaxonomyWorkRepository(db).claim_next(
                    worker_id="worker:new", now=NOW + LEASE_DURATION
                )
            )
            db.rollback()
        return ACCEPTED

    request_id, _service = social_request(
        monkeypatch, slow_extract, review_while_another_worker_polls
    )
    service = deployed_service(lambda: now)

    result = service.process(limit=1, worker_id="worker:slow")

    assert seen == [renewed_at + LEASE_DURATION, None]
    assert (result["processed"], result["lease_lost"]) == (1, 0)
    assert outcomes(request_id)[0] == ("completed", "completed")


def test_a_worker_that_loses_its_lease_during_review_makes_no_resolve_call(monkeypatch):
    sent, new_lease = [], []

    def reclaimed_during_review():
        with SessionLocal() as db:
            request = EconomicTaxonomyWorkRepository(db).claim_next(
                worker_id="worker:new", now=NOW + LEASE_DURATION
            )
            new_lease.append((request.lease_token, request.lease_expires_at))
            db.commit()
        return ACCEPTED

    request_id, _service = social_request(
        monkeypatch, CANDIDATE, reclaimed_during_review, sent=sent
    )
    service = deployed_service(lambda: NOW, with_memory=True)

    result = service.process(limit=1, worker_id="worker:slow")

    assert len(sent) == 2
    assert result["lease_lost"] == 1
    with SessionLocal() as db:
        request = db.get(ProcessingRequest, request_id)
        assert (
            request.status,
            request.lease_owner,
            request.lease_token,
            request.lease_expires_at.replace(tzinfo=timezone.utc),
        ) == ("leased", "worker:new", *new_lease[0])
        assert not db.scalars(
            select(ProviderAttempt).where(ProviderAttempt.operation_kind == "resolve")
        ).all()


def test_requeued_request_that_fails_again_records_a_second_terminal_revision(
    monkeypatch,
):
    request_id, service = social_request(
        monkeypatch, status_error(529), status_error(529)
    )
    service.process(limit=1, worker_id="worker:test")
    requeue(SessionLocal, NOW, apply=True)

    result = service.process(limit=1, worker_id="worker:test")

    assert result["held"] == 1
    assert outcomes(request_id)[0] == ("terminal_failure", "provider_outcome_uncertain")
    assert terminal_revisions(request_id) == [
        ("provider_outcome_uncertain", 1),
        ("provider_outcome_uncertain", 2),
    ]


def _terminal_requests(db, codes):
    admission = EconomicSourceAdmissionService(db)
    work = EconomicTaxonomyWorkRepository(db)
    ids = {}
    for number, code in enumerate(codes):
        admitted = admission.admit_content(
            EvidenceAdmission(
                provider="x",
                canonical_item_id=f"requeue-{number}",
                capture_route="social",
                original_text=f"Post {number}",
                preparation_version="social-v1",
                available_at=NOW,
                evidence_channels=("narrative",),
            )
        )
        request = work.enqueue_request(
            source_lineage_id=admitted.source_lineage_id,
            evidence_packet_id=admitted.packet_id,
            policy_bundle_version=POLICY_BUNDLE_VERSION,
            available_at=NOW,
        )
        request.status = "completed" if code == "completed" else "terminal_failure"
        request.completion_code = code
        ids[code] = request.id
    return ids


def _authority(db):
    db.add(
        TaxonomyAuthority(
            id=1,
            mode="shadow",
            processing_head_revision=1,
            authority_epoch=7,
            writes_fenced=False,
            semantic_invalidation_revision=0,
            cutover_catch_up_cursor=[],
            rollback_state="ready",
        )
    )
    db.flush()


def _states():
    with SessionLocal() as db:
        return sorted(
            (row.completion_code if row.status != "retryable" else "requeued", row.status)
            for row in db.scalars(select(ProcessingRequest))
        )


CODES = (
    "provider_outcome_uncertain",
    "invalid_result_status",
    "invalid_provider_json",
    "claim_review_not_accepted",
    "provider_output_truncated",
    "completed",
)


def test_dry_run_counts_and_apply_is_bounded_and_idempotent(capsys):
    with SessionLocal.begin() as db:
        _authority(db)
        ids = _terminal_requests(db, CODES)
    before = _states()

    assert main([]) == 0
    assert "would requeue 3 terminal processing requests" in capsys.readouterr().out
    assert _states() == before

    first = requeue(SessionLocal, NOW, apply=True, limit=2)
    rest = requeue(SessionLocal, NOW, apply=True)

    assert (sum(first.values()), sum(rest.values())) == (2, 1)
    assert first + rest == Counter(CODES[:3])
    assert requeue(SessionLocal, NOW, apply=True) == Counter()

    assert _states() == [
        ("claim_review_not_accepted", "terminal_failure"),
        ("completed", "completed"),
        ("provider_output_truncated", "terminal_failure"),
        ("requeued", "retryable"),
        ("requeued", "retryable"),
        ("requeued", "retryable"),
    ]
    with SessionLocal() as db:
        events = db.execute(
            select(ProcessingRequestEvent.event_type, ProcessingRequestEvent.event_payload)
            .where(
                ProcessingRequestEvent.processing_request_id
                == ids["provider_outcome_uncertain"]
            )
            .order_by(ProcessingRequestEvent.sequence_number)
        ).all()
    assert events[-1] == ("retry_scheduled", {"reason": "operator_requeue"})


def test_completion_code_filter_and_fenced_authority(capsys):
    with SessionLocal.begin() as db:
        _authority(db)
        _terminal_requests(db, CODES)
        db.get(TaxonomyAuthority, 1).writes_fenced = True

    with pytest.raises(AuthorityWritesFenced):
        requeue(SessionLocal, NOW, apply=True)

    assert main(["--completion-code", "claim_review_not_accepted"]) == 0
    assert "would requeue 1 terminal processing requests" in capsys.readouterr().out
    assert ("requeued", "retryable") not in _states()

from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import select

from app.database import SessionLocal, engine
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import TaxonomyVersion
from app.models.economic_taxonomy_runtime import (
    ClassificationAttempt,
    ProcessingRequest,
    ReaderCapabilityManifest,
    TaxonomyAuthority,
)
from app.services.economic_exposure_extraction import (
    TerminalProviderError,
    UncertainProviderError,
)
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_benchmark import evaluate_benchmark
from app.services.economic_taxonomy_benchmark_export import (
    PRINCIPAL,
    CassetteMiss,
    CassetteProvider,
    Scenario,
    ScenarioStep,
    benchmark_actual,
    load_scenarios,
    point_head_at_anchor,
    run_case,
)
from app.services.economic_taxonomy_processor import SYSTEM_ACTOR
from app.services.economic_taxonomy_publication import (
    EconomicTaxonomyPublicationCoordinator,
)
from app.services.economic_taxonomy_seed import seed_governed_snapshot
from app.tasks.economic_taxonomy_tasks import EconomicTaxonomyTaskService

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="requires PostgreSQL writer fencing and shadow publication",
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"
COPPER = "copper_relationship_direction"


@pytest.fixture
def live_stand_in():
    """A seeded, sealed, shadow-published database, as the live clone starts."""

    coordinator = EconomicTaxonomyPublicationCoordinator
    with SessionLocal() as session:
        draft_id = seed_governed_snapshot(session, actor=PRINCIPAL.subject)
    with SessionLocal() as session:
        anchor = EconomicTaxonomyRepository(session).seal_draft(draft_id)
        capability = ReaderCapabilityManifest(
            backend_contract=coordinator.REQUIRED_BACKEND_CONTRACT,
            frontend_contract=coordinator.REQUIRED_FRONTEND_CONTRACT,
            migration_version=coordinator.REQUIRED_MIGRATION_VERSION,
            consumer_test_hash="benchmark-export-test",
            verified_by=PRINCIPAL.subject,
        )
        session.add(capability)
        session.commit()
        anchor_id, anchor_hash, capability_id = anchor.id, anchor.semantic_hash, capability.id
    publisher = coordinator(SessionLocal)
    prepared = publisher.prepare_generation(
        publisher.capture_cutoff(principal=PRINCIPAL),
        principal=PRINCIPAL,
        reader_capability_manifest_id=capability_id,
        target_mode="shadow",
    )
    publisher.publish_generation(prepared.id, principal=PRINCIPAL)
    return anchor_id, anchor_hash


def _copper():
    return load_scenarios(FIXTURES / "benchmark_scenarios.json")[COPPER]


def _cassette():
    return json.loads((FIXTURES / "benchmark_test_cassette.json").read_text())["entries"]


def test_a_head_the_processor_moved_returns_to_its_anchor(live_stand_in):
    anchor_id, anchor_hash = live_stand_in
    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        catch_up = TaxonomyVersion(
            parent_version_id=anchor_id,
            status="sealed",
            semantic_hash="pg-catch-up",
            created_by=SYSTEM_ACTOR,
            reason="processor catch-up",
        )
        session.add(catch_up)
        session.flush()
        authority.processing_taxonomy_version_id = catch_up.id
        revision = authority.processing_head_revision
        session.commit()

    assert point_head_at_anchor(SessionLocal) == anchor_hash

    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        assert authority.processing_taxonomy_version_id == anchor_id
        assert authority.processing_head_revision == revision + 1


def _admit_live_post(item_id):
    with SessionLocal() as session:
        admitted = EconomicSourceAdmissionService(session).admit_content(
            EvidenceAdmission(
                provider="news",
                canonical_item_id=item_id,
                capture_route="content_ingestion",
                original_text="A live post still waiting for classification.",
                preparation_version="live-v1",
                evidence_channels=("fundamental",),
            )
        )
        session.commit()
    return admitted.source_lineage_id


def test_copper_passes_on_replay_and_leaves_other_sources_work_alone(live_stand_in):
    _anchor_id, anchor_hash = live_stand_in
    _admit_live_post("live-backlog-post")
    EconomicTaxonomyTaskService(SessionLocal).discover(limit=10)
    undiscovered = _admit_live_post("live-undiscovered-post")

    run = run_case(SessionLocal, _copper(), provider=CassetteProvider(_cassette()))
    actual = benchmark_actual(anchor_hash, {COPPER: run.outcome})

    observed = actual["cases"][COPPER]
    assert observed["identities"] == ["theme:copper", "theme:copper-miners"]
    assert observed["relationships"] == [
        "theme:copper-miners|theme:copper|narrower",
        "theme:copper-miners|theme:copper|specialization",
        "theme:copper|theme:copper-miners|broader",
    ]
    assert run.taxonomy_hash == anchor_hash
    assert [step["alias"] for step in run.evidence["steps"]] == [
        "copper-demand",
        "copper-miners",
    ]
    report = evaluate_benchmark(
        json.loads((FIXTURES / "contract_cases.json").read_text()),
        actual,
        taxonomy_hash=anchor_hash,
        policy_bundle="economic-taxonomy-v1",
    )
    assert report["errors"] == []
    assert {"name": COPPER, "passed": True, "errors": []} in report["cases"]
    with SessionLocal() as session:
        backlog = session.scalars(
            select(ProcessingRequest).where(ProcessingRequest.status != "completed")
        ).all()
        assert [request.status for request in backlog] == ["pending"]
        assert session.scalar(
            select(ClassificationAttempt).where(
                ClassificationAttempt.processing_request_id == backlog[0].id
            )
        ) is None
        # The case's discovery reaches only its own sources.
        assert session.scalar(
            select(ProcessingRequest).where(
                ProcessingRequest.source_lineage_id == undiscovered
            )
        ) is None


def test_a_replay_miss_fails_the_case_run(live_stand_in):
    with pytest.raises(CassetteMiss):
        run_case(SessionLocal, _copper(), provider=CassetteProvider([]))


class _FailingExtract(CassetteProvider):
    def __init__(self, failure):
        super().__init__(_cassette())
        self.failure = failure

    def extract(self, **request):
        if isinstance(self.failure, Exception):
            raise self.failure
        return self.failure


@pytest.mark.parametrize(
    "failure",
    [
        TerminalProviderError("provider_output_truncated", actual_cost=Decimal(0)),
        UncertainProviderError("provider_outcome_uncertain"),
        {"status": "not_a_status", "candidates": [], "actual_cost": "0"},
    ],
    ids=["truncated", "uncertain", "invalid_answer"],
)
def test_a_step_that_does_not_settle_fails_the_case_run(live_stand_in, failure):
    with pytest.raises(RuntimeError, match="did not settle"):
        run_case(SessionLocal, _copper(), provider=_FailingExtract(failure))


class _HeldFirstClaim(CassetteProvider):
    """Mark the first post's claim a technical setup, which claim review holds."""

    def extract(self, **request):
        response = super().extract(**request)
        if request["evidence"]["original_text"].startswith("Copper demand"):
            for candidate in response["candidates"]:
                candidate["candidate_kind"] = "technical_setup"
        return response


def test_a_step_held_by_claim_review_settles_and_retracts_its_claim(live_stand_in):
    run = run_case(SessionLocal, _copper(), provider=_HeldFirstClaim(_cassette()))

    assert "claim:copper-demand" in run.outcome.retractions
    assert run.evidence["steps"][0]["completion_code"] == "claim_review_not_accepted"


class _EmptyExtract(CassetteProvider):
    def extract(self, **request):
        return {"status": "successful_empty", "candidates": [], "actual_cost": "0"}


def test_a_requeue_step_reclassifies_its_source_under_the_deployed_resolver(live_stand_in):
    # An empty classification leaves the head where it was, so only the policy
    # change keeps the requeue from completing from the first attempt.
    first = replace(_copper().steps[0], alias="policy-v1", resolver=False)
    requeue = ScenarioStep("policy-v2", first.source, first.family, None, requeue=True)

    run = run_case(
        SessionLocal, Scenario("reclassify", {}, (first, requeue)), provider=_EmptyExtract()
    )

    assert "source:copper-demand->attempt:policy-v2" in run.outcome.interpretation_selections
    assert run.outcome.retractions == ["source:copper-demand->attempt:policy-v1"]


@pytest.mark.parametrize(
    "earlier_text", ["An earlier capture.", None], ids=["other_packet", "same_packet"]
)
def test_a_scenario_source_with_earlier_history_is_refused(live_stand_in, earlier_text):
    scenario = _copper()
    admission = scenario.steps[0].admission
    # None admits the scenario's own post, so admission reuses that packet.
    earlier = replace(admission, original_text=earlier_text or admission.original_text)
    with SessionLocal() as session:
        EconomicSourceAdmissionService(session).admit_content(earlier)
        session.commit()

    with pytest.raises(RuntimeError, match="already has history"):
        run_case(SessionLocal, scenario, provider=CassetteProvider(_cassette()))

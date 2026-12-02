from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from app.database import SessionLocal
from app.infra.db.models.social_analysis import (
    EconomicSocialAssociation,
    EconomicSocialAssociationRevision,
    EconomicSocialAssociationSource,
    SocialExtractionWork,
)
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    OPERATOR_REQUEUE_REASON,
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy import (
    EconomicTheme,
    EconomicThemeAlias,
    EconomicThemeFacet,
    EconomicThemeRelationship,
    EconomicThemeRevision,
    TaxonomyVersion,
)
from app.models.economic_taxonomy_runtime import (
    ClaimAssignment,
    ClaimReviewArtifact,
    ClassificationAttempt,
    ClassificationAttemptEvent,
    ExtractionArtifact,
    ProcessingRequest,
    ProviderAttempt,
    ProviderAttemptEvent,
    TaxonomyAuthority,
    TaxonomySourceRevisionLog,
)
from app.models.stock_universe import StockUniverse
from app.models.theme import ContentItem
from app.services.economic_social_taxonomy_adapter import EconomicSocialTaxonomyAdapter
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_processor import (
    EconomicTaxonomyProcessor,
    ProviderResultUnavailable,
)
from app.services.economic_taxonomy_seed import seed_initial_dimensions
from app.services.economic_theme_resolution import InvalidResolution
from sqlalchemy import func, select

NOW = datetime(2026, 9, 21, 8, 0, tzinfo=timezone.utc)


class CrashAfterCommit:
    def __init__(self):
        self.raised = False

    def after(self, point: str):
        if point == "processing_head_commit" and not self.raised:
            self.raised = True
            raise RuntimeError("injected crash")


class AdvanceHeadAfterResolution:
    def __init__(self):
        self.advanced = False

    def after(self, point: str):
        if point != "resolution_complete" or self.advanced:
            return
        self.advanced = True
        with SessionLocal.begin() as session:
            authority = session.get(TaxonomyAuthority, 1)
            repo = EconomicTaxonomyRepository(session)
            draft = repo.clone_draft(
                authority.processing_taxonomy_version_id,
                actor="test:concurrent-writer",
                reason="advance while resolution is in flight",
            )
            memory_theme_id = session.scalar(
                select(EconomicTheme.id).order_by(EconomicTheme.created_at)
            )
            repo.add_alias(
                draft.id,
                memory_theme_id,
                "DRAM",
                actor="test:concurrent-writer",
            )
            sealed = repo.seal_draft(draft.id)
            authority.processing_taxonomy_version_id = sealed.id
            authority.processing_head_revision += 1


def _seed_head(db_session, *, with_memory: bool, extra_themes=()):
    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.create_draft(actor="test:author", reason="processor fixture")
    seed_initial_dimensions(repo, draft.id, actor="test:author")
    for name in extra_themes:
        repo.create_theme(
            draft.id,
            display_name=name,
            definition=f"{name} exposure.",
            mechanism=f"{name} supply and demand",
            lifecycle="established",
            lifecycle_policy_version="lifecycle-v1",
            actor="test:author",
        )
    memory = None
    if with_memory:
        memory = repo.create_theme(
            draft.id,
            display_name="Memory",
            definition="Memory semiconductor exposure.",
            mechanism="Memory supply and demand",
            lifecycle="established",
            lifecycle_policy_version="lifecycle-v1",
            actor="test:author",
        )
        repo.assign_facet(
            draft.id,
            memory.id,
            "industry",
            "memory_semiconductors",
            actor="test:author",
        )
    sealed = repo.seal_draft(draft.id)
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="shadow",
            processing_taxonomy_version_id=sealed.id,
            processing_head_revision=10,
            authority_epoch=3,
            writes_fenced=False,
            rollback_state="ready",
        )
    )
    db_session.commit()
    return sealed, memory


def _leased_request(db_session, *, item: str):
    admitted = EconomicSourceAdmissionService(db_session).admit_content(
        EvidenceAdmission(
            provider="x",
            canonical_item_id=item,
            capture_route="legacy",
            original_text="HBM demand rose.",
            preparation_version="prep-v1",
            captured_at=NOW,
            available_at=NOW,
        )
    )
    work = EconomicTaxonomyWorkRepository(db_session)
    work.enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    db_session.commit()
    leased = work.claim_next(worker_id=f"worker:{item}", now=NOW)
    db_session.commit()
    return leased


def _reviewed(
    db_session,
    request,
    candidate=None,
    *,
    candidates=None,
    status="accepted_candidates",
    extraction_policy_version="extract-v1",
    reviewed_at=None,
):
    accepted = (
        list(candidates)
        if candidates is not None
        else ([] if candidate is None else [candidate])
    )
    authority = db_session.get(TaxonomyAuthority, 1)
    facet_hash = EconomicTaxonomyRepository(db_session).facet_catalog_semantic_hash(
        authority.processing_taxonomy_version_id
    )
    extraction = ExtractionArtifact(
        evidence_packet_id=request.evidence_packet_id,
        extraction_policy_version=extraction_policy_version,
        result_status=status,
        result_payload={"status": status, "candidates": accepted},
        provider_response_hash="extract-hash",
    )
    db_session.add(extraction)
    db_session.flush()
    review = ClaimReviewArtifact(
        extraction_artifact_id=extraction.id,
        claim_review_policy_version="review-v1",
        facet_catalog_semantic_hash=facet_hash,
        result_status=status,
        result_payload={"status": status, "accepted": accepted, "held": []},
        provider_response_hash="review-hash",
        **({"created_at": reviewed_at} if reviewed_at is not None else {}),
    )
    db_session.add(review)
    db_session.commit()
    return review


def _candidate(name="HBM", facets=None):
    return {
        "candidate_key": name.casefold().replace(" ", "-"),
        "display_name": name,
        "raw_facets": facets or {"product": "HBM"},
        "mechanism": "Demand changes memory economics.",
        "evidence_spans": ["HBM demand rose."],
        "relationship_evidence": [],
        "exposure_support": "direct",
        "development_support": "present",
        "candidate_kind": "economic_exposure",
        "securities": [],
        "unknown_dimensions": [],
        "review_reasons": [],
    }


def _processor(*, fault=None):
    return EconomicTaxonomyProcessor(
        SessionLocal,
        resolver_policy_version="resolver-v1",
        naming_policy_version="naming-v1",
        derivation_policy_version="derive-v1",
        lifecycle_policy_version="lifecycle-v1",
        fault_injector=fault,
    )


def test_retry_after_processing_head_commit_reuses_identity(db_session):
    _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="crash-post")
    _reviewed(db_session, request, _candidate())
    fault = CrashAfterCommit()
    processor = _processor(fault=fault)

    with pytest.raises(RuntimeError, match="injected crash"):
        processor.process(request.id, request.lease_token)
    retried = processor.process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1
        assert (
            session.scalar(select(func.count()).select_from(ClassificationAttempt)) == 1
        )
        assert session.scalar(select(func.count()).select_from(ClaimAssignment)) == 1
        assert (
            session.scalar(select(func.count()).select_from(TaxonomySourceRevisionLog))
            == 1
        )
    assert retried.created_identity_count == 0
    assert retried.classification_attempt_count == 1
    assert retried.reused is True


def _requeue_and_claim(db_session, request):
    work = EconomicTaxonomyWorkRepository(db_session)
    work.retry(request.id, available_at=NOW, reason=OPERATOR_REQUEUE_REASON)
    db_session.commit()
    leased = work.claim_next(worker_id="worker:requeue", now=NOW)
    db_session.commit()
    assert leased.id == request.id
    return leased


def _classification_revisions(session, request_id):
    return session.scalars(
        select(TaxonomySourceRevisionLog.revision_number)
        .where(
            TaxonomySourceRevisionLog.logical_source_key
            == f"processing_request:{request_id}",
            TaxonomySourceRevisionLog.revision_kind == "classification_attempt",
        )
        .order_by(TaxonomySourceRevisionLog.revision_number)
    ).all()


def test_requeued_request_is_classified_from_its_new_review(db_session):
    _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="requeued-v2-post")
    _reviewed(db_session, request, status="successful_empty", reviewed_at=NOW)
    processor = _processor()
    first = processor.process(request.id, request.lease_token)

    leased = _requeue_and_claim(db_session, request)
    v2_review = _reviewed(
        db_session,
        leased,
        _candidate(),
        extraction_policy_version="extract-v2",
        reviewed_at=NOW + timedelta(hours=1),
    )
    result = processor.process(leased.id, leased.lease_token)

    with SessionLocal() as session:
        stored = session.get(ProcessingRequest, request.id)
        attempt = session.get(ClassificationAttempt, result.classification_attempt_id)
        assert (stored.status, stored.lease_token) == ("completed", None)
        assert stored.result_payload["classification_attempt_id"] == str(attempt.id)
        assert attempt.claim_review_artifact_id == v2_review.id
        assert attempt.id != first.classification_attempt_id
        assert session.scalar(select(func.count()).select_from(ClaimAssignment)) == 1
        assert _classification_revisions(session, request.id) == [1, 2]
    assert result.reused is False
    assert result.created_identity_count == 1


def test_requeued_request_with_unchanged_review_completes_from_its_attempt(
    db_session,
):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="requeued-unchanged-post")
    _reviewed(db_session, request, _candidate("Memory", {"industry": "Memory"}))
    processor = _processor()
    first = processor.process(request.id, request.lease_token)

    leased = _requeue_and_claim(db_session, request)
    result = processor.process(leased.id, leased.lease_token)

    with SessionLocal() as session:
        stored = session.get(ProcessingRequest, request.id)
        assert (stored.status, stored.lease_token) == ("completed", None)
        assert stored.result_payload["classification_attempt_id"] == str(
            first.classification_attempt_id
        )
        assert (
            session.scalar(select(func.count()).select_from(ClassificationAttempt)) == 1
        )
        assert session.scalar(select(func.count()).select_from(ClaimAssignment)) == 1
        assert _classification_revisions(session, request.id) == [1]
    assert result.classification_attempt_id == first.classification_attempt_id
    assert result.reused is True


def test_existing_identity_observation_does_not_advance_head(db_session):
    original, memory = _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="memory-post")
    _reviewed(db_session, request, _candidate("Memory", {"industry": "Memory"}))

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        assignment = session.scalar(select(ClaimAssignment))
        assert authority.processing_head_revision == 10
        assert authority.processing_taxonomy_version_id == original.id
        assert assignment.economic_theme_id == memory.id
    assert result.output_taxonomy_version_id is None
    assert result.created_identity_count == 0


def test_stale_head_attempt_is_retained_and_artifacts_are_reused(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="stale-post")
    review = _reviewed(
        db_session,
        request,
        _candidate("Memory", {"industry": "Memory"}),
    )

    result = _processor(fault=AdvanceHeadAfterResolution()).process(
        request.id, request.lease_token
    )

    with SessionLocal() as session:
        attempts = session.scalars(
            select(ClassificationAttempt).order_by(ClassificationAttempt.created_at)
        ).all()
        assert [row.result_status for row in attempts] == [
            "superseded_before_acceptance",
            "completed",
        ]
        assert {row.claim_review_artifact_id for row in attempts} == {review.id}
        assert len({row.input_taxonomy_version_id for row in attempts}) == 2
        assert session.get(TaxonomyAuthority, 1).processing_head_revision == 11
    assert result.classification_attempt_count == 2
    assert result.output_taxonomy_version_id is None


def test_head_advanced_after_claim_reconstructs_the_observed_input(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="pre-advanced-post")
    review = _reviewed(
        db_session,
        request,
        _candidate("Memory", {"industry": "Memory"}),
    )
    AdvanceHeadAfterResolution().after("resolution_complete")

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        attempts = session.scalars(
            select(ClassificationAttempt).order_by(ClassificationAttempt.created_at)
        ).all()
        assert [row.result_status for row in attempts] == [
            "superseded_before_acceptance",
            "completed",
        ]
        assert {row.claim_review_artifact_id for row in attempts} == {review.id}
        assert len({row.input_taxonomy_version_id for row in attempts}) == 2
    assert result.classification_attempt_count == 2


def test_supported_alias_and_facet_change_publish_without_new_identity(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="semantic-enrichment-post")
    _reviewed(
        db_session,
        request,
        _candidate("DRAM", {"industry": "Memory", "geography": "US"}),
    )

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        aliases = session.scalars(
            select(EconomicThemeAlias.alias).where(
                EconomicThemeAlias.taxonomy_version_id
                == authority.processing_taxonomy_version_id
            )
        ).all()
        facets = session.execute(
            select(
                EconomicThemeFacet.dimension_key,
                EconomicThemeFacet.normalized_value,
            ).where(
                EconomicThemeFacet.taxonomy_version_id
                == authority.processing_taxonomy_version_id
            )
        ).all()
        assert authority.processing_head_revision == 11
        assert aliases == ["DRAM"]
        assert ("geography", "us") in facets
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1
    assert result.output_taxonomy_version_id is not None
    assert result.created_identity_count == 0


def test_an_enriched_theme_still_takes_a_claim_with_another_incidental_facet(db_session):
    _seed_head(db_session, with_memory=True)
    for item, geography in (("enrich-us", "US"), ("enrich-jp", "JP")):
        request = _leased_request(db_session, item=item)
        _reviewed(
            db_session,
            request,
            _candidate("Memory", {"industry": "Memory", "geography": geography}),
        )
        _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1


def test_both_copper_miner_spellings_reuse_one_persisted_theme(db_session):
    _seed_head(db_session, with_memory=False)
    for item, industry in (("miners-long", "Copper miners"), ("miners-short", "miners")):
        request = _leased_request(db_session, item=item)
        _reviewed(
            db_session,
            request,
            _candidate("Copper miners", {"commodity": "Copper", "industry": industry}),
        )
        _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert len(session.scalars(select(EconomicTheme.id)).all()) == 1


def test_a_claim_named_like_a_merged_theme_resolves_to_its_target(db_session):
    from app.domain.economic_taxonomy.contracts import AdminPrincipal
    from app.services.economic_taxonomy_operations import (
        EconomicTaxonomyOperationService,
    )

    _seed_head(db_session, with_memory=False, extra_themes=("Copper",))
    copper_id = db_session.scalar(select(EconomicTheme.id))
    claim = _candidate("Copper miners", {"commodity": "Copper", "industry": "miners"})

    def classify(item):
        request = _leased_request(db_session, item=item)
        _reviewed(db_session, request, claim)
        result = _processor().process(request.id, request.lease_token)
        with SessionLocal() as session:
            theme_id = session.scalar(
                select(ClaimAssignment.economic_theme_id)
                .join(
                    ClassificationAttempt,
                    ClassificationAttempt.id
                    == ClaimAssignment.classification_attempt_id,
                )
                .where(ClassificationAttempt.processing_request_id == request.id)
            )
        return result, theme_id

    _created, miners_id = classify("miners-before-merge")
    assert miners_id != copper_id
    reviewer = AdminPrincipal(
        subject="admin:test",
        auth_method="admin_api_key",
        roles=frozenset({"taxonomy:review"}),
    )
    operations = EconomicTaxonomyOperationService(db_session)
    epoch = db_session.get(TaxonomyAuthority, 1).authority_epoch
    preview = operations.preview_operation(
        {
            "operation_kind": "merge",
            "source_theme_id": str(miners_id),
            "target_theme_id": str(copper_id),
        },
        principal=reviewer,
        expected_epoch=epoch,
    )
    operations.apply_operation(
        preview.preview_id,
        principal=reviewer,
        reason="Copper miners duplicates Copper.",
        expected_epoch=epoch,
    )
    db_session.commit()

    result, theme_id = classify("miners-after-merge")

    assert theme_id == copper_id
    assert result.created_identity_count == 0
    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 2


def test_plural_and_singular_claims_converge_on_one_theme(db_session):
    _seed_head(db_session, with_memory=False)
    heads = []
    for item, name in enumerate(["Data Center", "Data Centers"] * 2):
        request = _leased_request(db_session, item=f"data-center-{item}")
        _reviewed(db_session, request, _candidate(name, {"infrastructure": name}))
        _processor().process(request.id, request.lease_token)
        with SessionLocal() as session:
            heads.append(session.get(TaxonomyAuthority, 1).processing_head_revision)

    with SessionLocal() as session:
        version_id = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
        facets = session.scalars(
            select(EconomicThemeFacet.normalized_value).where(
                EconomicThemeFacet.taxonomy_version_id == version_id,
                EconomicThemeFacet.dimension_key == "infrastructure",
            )
        ).all()
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1
    # A new theme, then the plural alias, then nothing left to change.
    assert heads == [11, 12, 12, 12]
    assert facets == ["data_center"]


def test_both_spellings_of_a_new_theme_in_one_request_make_one_theme(db_session):
    _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="data-center-pair")
    _reviewed(
        db_session,
        request,
        candidates=[
            _candidate(name, {"infrastructure": name})
            for name in ("Data Center", "Data Centers")
        ],
    )

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1
        assigned = session.scalars(select(ClaimAssignment.economic_theme_id)).all()
    assert len(assigned) == 2 and len(set(assigned)) == 1
    assert result.created_identity_count == 1
    with SessionLocal() as session:
        head = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
        aliases = session.scalars(
            select(EconomicThemeAlias.alias).where(
                EconomicThemeAlias.taxonomy_version_id == head
            )
        ).all()
    assert "Data Centers" in aliases


@pytest.mark.parametrize(
    ("existing", "names", "kind"),
    (
        ("Data Center", ("AI Data Center", "AI Data Centers"), "specialization"),
        ("AI Data Center", ("Data Center", "Data Centers"), "broader"),
    ),
)
def test_both_spellings_under_one_existing_theme_link_to_it_once(
    db_session, existing, names, kind
):
    _seed_head(db_session, with_memory=False, extra_themes=(existing,))
    existing_id = db_session.scalar(select(EconomicTheme.id))
    request = _leased_request(db_session, item=f"{kind}-pair")
    _reviewed(
        db_session,
        request,
        candidates=[_candidate(name, {"infrastructure": name}) for name in names],
    )

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        new_id = session.scalar(select(ClaimAssignment.economic_theme_id))
        edges = [
            (row.source_theme_id, row.target_theme_id, row.kind)
            for row in _head_relationships(session)
        ]
    pair = (new_id, existing_id) if kind == "specialization" else (existing_id, new_id)
    assert edges == [(*pair, "specialization")]
    assert result.created_identity_count == 1


def _new_theme_facets():
    with SessionLocal() as session:
        version_id = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
        storage_id = session.scalar(
            select(EconomicThemeRevision.theme_id).where(
                EconomicThemeRevision.display_name == "Storage"
            )
        )
        rows = session.execute(
            select(EconomicThemeFacet.theme_id, EconomicThemeFacet.normalized_value).where(
                EconomicThemeFacet.taxonomy_version_id == version_id,
                EconomicThemeFacet.theme_id != storage_id,
            )
        ).all()
    by_theme: dict = {}
    for theme_id, value in rows:
        by_theme.setdefault(theme_id, set()).add(value)
    return sorted(sorted(values) for values in by_theme.values())


def test_reordered_words_under_one_existing_theme_stay_two_themes(db_session):
    _seed_head(db_session, with_memory=False, extra_themes=("Storage",))
    request = _leased_request(db_session, item="storage-reordered")
    _reviewed(
        db_session,
        request,
        candidates=[
            _candidate(name, {"product": name})
            for name in ("Storage Array", "Array Storage")
        ],
    )

    result = _processor().process(request.id, request.lease_token)

    assert result.created_identity_count == 2
    assert _new_theme_facets() == [["array_storage"], ["storage_array"]]


def test_both_spellings_under_one_existing_theme_keep_each_claims_facets(db_session):
    _seed_head(db_session, with_memory=False, extra_themes=("Storage",))
    request = _leased_request(db_session, item="storage-spellings")
    _reviewed(
        db_session,
        request,
        candidates=[
            _candidate("Storage Array", {"product": "Storage Array", "geography": "Japan"}),
            _candidate("Storage Arrays", {"product": "Storage Arrays", "geography": "Korea"}),
        ],
    )

    result = _processor().process(request.id, request.lease_token)

    assert result.created_identity_count == 1
    assert _new_theme_facets() == [["japan", "korea", "storage_array"]]


def test_one_name_from_two_facets_under_one_existing_theme_makes_one_theme(db_session):
    _seed_head(db_session, with_memory=False, extra_themes=("Copper Miners",))
    request = _leased_request(db_session, item="copper-two-facets")
    _reviewed(
        db_session,
        request,
        candidates=[
            {**_candidate("Copper", {"commodity": "Copper"}), "candidate_key": "c1"},
            {**_candidate("Copper", {"industry": "Copper"}), "candidate_key": "c2"},
        ],
    )

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 2
        assigned = session.scalars(select(ClaimAssignment.economic_theme_id)).all()
    assert len(assigned) == 2 and len(set(assigned)) == 1
    assert result.created_identity_count == 1


def test_multiple_new_themes_from_one_source_publish_one_version(db_session):
    _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="multi-post")
    _reviewed(
        db_session,
        request,
        candidates=[
            _candidate(),
            _candidate("Artificial Intelligence", {"technology": "AI"}),
        ],
    )

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        assert authority.processing_head_revision == 11
        assert session.scalar(select(func.count()).select_from(TaxonomyVersion)) == 2
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 2
        assert session.scalar(select(func.count()).select_from(ClaimAssignment)) == 2
    assert result.output_taxonomy_version_id is not None
    assert result.created_identity_count == 2


def test_uncertain_provider_attempt_without_artifact_cannot_classify(db_session):
    _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="uncertain-post")
    attempt = ProviderAttempt(
        logical_request_id=request.id,
        operation_kind="extract",
        attempt_number=1,
        dispatch_id="dispatch-1",
    )
    db_session.add(attempt)
    db_session.flush()
    db_session.add(
        ProviderAttemptEvent(
            provider_attempt_id=attempt.id,
            sequence_number=1,
            outcome="uncertain",
            event_payload={},
        )
    )
    db_session.commit()

    with pytest.raises(ProviderResultUnavailable):
        _processor().process(request.id, request.lease_token)

    assert (
        db_session.scalar(select(func.count()).select_from(ClassificationAttempt)) == 0
    )


def test_successful_empty_completes_without_assignment_or_head_change(db_session):
    original, _memory = _seed_head(db_session, with_memory=False)
    request = _leased_request(db_session, item="empty-post")
    _reviewed(db_session, request, status="successful_empty")

    result = _processor().process(request.id, request.lease_token)

    with SessionLocal() as session:
        authority = session.get(TaxonomyAuthority, 1)
        event_types = session.scalars(
            select(ClassificationAttemptEvent.event_type).order_by(
                ClassificationAttemptEvent.sequence_number
            )
        ).all()
        assert authority.processing_taxonomy_version_id == original.id
        assert authority.processing_head_revision == 10
        assert session.scalar(select(func.count()).select_from(ClaimAssignment)) == 0
        assert event_types == ["started", "completed"]
    assert result.output_taxonomy_version_id is None


def test_economic_mode_social_assignment_preserves_source_identity_and_recaptures(
    db_session,
):
    _seed_head(db_session, with_memory=True)
    authority = db_session.get(TaxonomyAuthority, 1)
    authority.mode = "economic"
    security = StockUniverse(symbol="MU", market="US", is_active=True)
    item = ContentItem(
        source_type="twitter",
        external_id="economic-social-post",
        content="Memory pricing rose.",
        published_at=NOW,
    )
    db_session.add_all([security, item])
    db_session.flush()
    work = SocialExtractionWork(
        content_item_id=item.id,
        input_hash="economic-social-input",
        prompt_version="social-v1",
        schema_version="social-v1",
        selected_model="synthetic/model",
        input_snapshot_json={},
        result_json={"status": "accepted_candidates"},
        state="succeeded",
    )
    db_session.add(work)
    db_session.flush()
    admitted = EconomicSourceAdmissionService(db_session).admit_social_work(
        EvidenceAdmission(
            provider="x",
            canonical_item_id="economic-social-post",
            capture_route="social",
            original_text="Memory pricing rose.",
            preparation_version="social-prep-v1",
            captured_at=NOW,
            available_at=NOW,
            evidence_channels=("narrative",),
            source_metadata={
                "social_work_id": work.id,
                "social_memberships": [
                    {
                        "membership_key": f"hbm_memory:{security.id}",
                        "theme_key": "hbm_memory",
                        "security_id": security.id,
                        "state": "accepted",
                    }
                ],
            },
        )
    )
    request = EconomicTaxonomyWorkRepository(db_session).enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    db_session.commit()
    request = EconomicTaxonomyWorkRepository(db_session).claim_next(
        worker_id="worker:economic-social", now=NOW
    )
    db_session.commit()
    candidate = _candidate("High Bandwidth Memory", {"industry": "Memory"})
    candidate["securities"] = [{"security_id": security.id, "symbol": "MU"}]
    candidate["source_membership_keys"] = [f"hbm_memory:{security.id}"]
    _reviewed(db_session, request, candidate)
    lease_token = request.lease_token

    processor = _processor()
    processor.process(request.id, lease_token)
    assert processor.process(request.id, lease_token).reused is True

    with SessionLocal() as session:
        association = session.scalar(select(EconomicSocialAssociation))
        revision = session.scalar(select(EconomicSocialAssociationRevision))
        source = session.scalar(select(EconomicSocialAssociationSource))
        assert association.security_id == security.id
        assert revision.state == "pending_legacy_mirror"
        assert revision.live is False
        assert revision.evidence_packet_id == admitted.packet_id
        assert source.social_work_id == work.id
        assert source.evidence_packet_id == admitted.packet_id
        assert session.scalar(
            select(func.count()).select_from(EconomicSocialAssociationRevision)
        ) == 1
        assert session.scalar(
            select(func.count())
            .select_from(TaxonomySourceRevisionLog)
            .where(TaxonomySourceRevisionLog.producer_kind == "economic_social")
        ) == 1

    with SessionLocal.begin() as session:
        recaptured = EconomicSourceAdmissionService(session).admit_social_work(
            EvidenceAdmission(
                provider="x",
                canonical_item_id="economic-social-post",
                capture_route="social",
                original_text="Memory pricing rose.",
                preparation_version="social-prep-v1",
                captured_at=NOW + timedelta(hours=1),
                available_at=NOW + timedelta(hours=1),
                evidence_channels=("narrative",),
                source_metadata={
                    "social_work_id": work.id,
                    "social_memberships": [
                        {
                            "membership_key": f"hbm_memory:{security.id}",
                            "theme_key": "hbm_memory",
                            "security_id": security.id,
                            "state": "rejected",
                        }
                    ],
                },
            )
        )
        assert recaptured.precedence_state == "equivalent"
        authority = session.get(TaxonomyAuthority, 1)
        revisions = EconomicSocialTaxonomyAdapter(
            session
        ).project_equivalent_social_packet(
            evidence_packet_id=recaptured.packet_id,
            effective_packet_id=recaptured.effective_packet_id,
            authority_epoch=authority.authority_epoch,
        )
        assert len(revisions) == 1

    with SessionLocal() as session:
        latest = session.scalar(
            select(EconomicSocialAssociationRevision)
            .order_by(EconomicSocialAssociationRevision.revision_number.desc())
            .limit(1)
        )
        assert latest.state == "rejected"
        assert latest.evidence_packet_id == recaptured.packet_id
        assert session.scalar(select(func.count()).select_from(ClassificationAttempt)) == 1


class ResolveProvider:
    def __init__(self, *decisions):
        self.decisions = list(decisions)
        self.calls = []

    def resolve(self, **request):
        self.calls.append(request)
        return {
            "decisions": self.decisions,
            "provider_request_id": "resolve-request-1",
            "actual_cost": "0",
        }


class CrashAfterResolution:
    def __init__(self):
        self.raised = False

    def after(self, point: str):
        if point == "resolution_complete" and not self.raised:
            self.raised = True
            raise RuntimeError("injected crash")


def _decision(
    outcome="distinct", target_ref="c1", spans=("as Memory prices fell",), ref="k1"
):
    return {
        "claim_ref": ref,
        "outcome": outcome,
        "target_ref": target_ref,
        "evidence_spans": list(spans),
        "rationale": "HBM pricing moves apart from commodity memory.",
    }


def _hbm_naming_memory():
    # Its name shares no word or facet with Memory; only the evidence names it.
    candidate = _candidate()
    candidate["evidence_spans"] = ["HBM demand rose as Memory prices fell."]
    return candidate


def _resolver_processor(provider, *, fault=None):
    return EconomicTaxonomyProcessor(
        SessionLocal,
        resolver_policy_version="resolver-v2",
        naming_policy_version="naming-v1",
        derivation_policy_version="derive-v1",
        lifecycle_policy_version="lifecycle-v1",
        provider=provider,
        fault_injector=fault,
    )


def _head_relationships(session):
    head = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
    return session.scalars(
        select(EconomicThemeRelationship).where(
            EconomicThemeRelationship.taxonomy_version_id == head
        )
    ).all()


def test_provider_distinct_with_quoted_evidence_writes_one_contrast_row(db_session):
    _seed_head(db_session, with_memory=True)
    memory_id = db_session.scalar(select(EconomicTheme.id))
    request = _leased_request(db_session, item="contrast-post")
    _reviewed(db_session, request, _hbm_naming_memory())

    _resolver_processor(ResolveProvider(_decision())).process(
        request.id, request.lease_token
    )

    with SessionLocal() as session:
        hbm_id = session.scalar(select(ClaimAssignment.economic_theme_id))
        rows = _head_relationships(session)
        assert [
            (row.source_theme_id, row.target_theme_id, row.kind, row.discriminator)
            for row in rows
        ] == [(hbm_id, memory_id, "distinct", "contrast")]
        comment = json.loads(rows[0].review_comment)
        assert comment == {
            "policy_version": "resolver-v2",
            "rationale": "HBM pricing moves apart from commodity memory.",
            "evidence_spans": ["as Memory prices fell"],
            "provider_request_id": "resolve-request-1",
        }
        attempt = session.scalar(
            select(ProviderAttempt).where(ProviderAttempt.operation_kind == "resolve")
        )
        assert attempt.outcome == "success"
        assert attempt.events[-1].event_payload["decisions"] == [_decision()]


def test_provider_distinct_span_missing_from_evidence_writes_no_row(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="unquoted-contrast-post")
    _reviewed(db_session, request, _hbm_naming_memory())
    provider = ResolveProvider(_decision(spans=("Memory prices collapsed",)))

    result = _resolver_processor(provider).process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert _head_relationships(session) == []
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 2
    assert result.created_identity_count == 1
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "decisions",
    (
        [_decision(target_ref="c2")],
        [_decision(), _decision()],
        [{key: value for key, value in _decision().items() if key != "rationale"}],
        [{**_decision(), "confidence": 0.9}],
        [_decision(outcome="broader", target_ref="none")],
    ),
    ids=(
        "unknown-target-ref",
        "duplicate-claim-ref",
        "missing-rationale",
        "extra-field",
        "broader-without-target",
    ),
)
def test_invalid_resolver_refs_are_a_terminal_provider_failure(db_session, decisions):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="invalid-refs-post")
    _reviewed(db_session, request, _hbm_naming_memory())

    with pytest.raises(InvalidResolution):
        _resolver_processor(ResolveProvider(*decisions)).process(
            request.id, request.lease_token
        )

    with SessionLocal() as session:
        attempt = session.scalar(
            select(ProviderAttempt).where(ProviderAttempt.operation_kind == "resolve")
        )
        assert attempt.outcome == "terminal_failure"
        assert attempt.events[-1].event_payload == {"failure_code": "invalid_schema"}
        assert session.scalar(select(func.count()).select_from(ClassificationAttempt)) == 0


def test_provider_equivalent_reuses_the_shortlisted_theme(db_session):
    _seed_head(db_session, with_memory=True)
    memory_id = db_session.scalar(select(EconomicTheme.id))
    request = _leased_request(db_session, item="equivalent-post")
    _reviewed(db_session, request, _hbm_naming_memory())
    provider = ResolveProvider(_decision(outcome="equivalent"))

    result = _resolver_processor(provider).process(request.id, request.lease_token)

    with SessionLocal() as session:
        assert session.scalar(select(ClaimAssignment.economic_theme_id)) == memory_id
        assert session.scalar(select(func.count()).select_from(EconomicTheme)) == 1
    assert result.created_identity_count == 0


def test_same_name_claims_keep_their_own_equivalent_targets(db_session):
    _seed_head(db_session, with_memory=True, extra_themes=("Storage",))
    request = _leased_request(db_session, item="two-equivalents-post")
    first, second = _hbm_naming_memory(), _hbm_naming_memory()
    first["evidence_spans"] = ["HBM demand rose as Memory and Storage prices fell."]
    second["evidence_spans"] = ["HBM output grew while Memory and Storage lagged."]
    second["candidate_key"] = "hbm-2"
    _reviewed(db_session, request, candidates=[first, second])
    provider = ResolveProvider(
        _decision(outcome="equivalent", target_ref="c1", ref="k1"),
        _decision(outcome="equivalent", target_ref="c2", ref="k2"),
    )

    _resolver_processor(provider).process(request.id, request.lease_token)

    with SessionLocal() as session:
        names = dict(
            session.execute(
                select(EconomicThemeRevision.theme_id, EconomicThemeRevision.display_name)
            ).all()
        )
        assigned = sorted(
            names[theme_id]
            for theme_id in session.scalars(select(ClaimAssignment.economic_theme_id))
        )
    assert assigned == ["Memory", "Storage"]


def test_only_distinct_claims_with_a_shortlist_reach_the_provider(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="mixed-post")
    no_shortlist = _candidate("Artificial Intelligence", {"technology": "AI"})
    no_shortlist["evidence_spans"] = ["AI demand rose."]
    _reviewed(
        db_session,
        request,
        candidates=[
            _candidate("Memory", {"industry": "Memory"}),
            _hbm_naming_memory(),
            no_shortlist,
        ],
    )
    provider = ResolveProvider(_decision())

    _resolver_processor(provider).process(request.id, request.lease_token)

    [call] = provider.calls
    assert [(claim["claim_ref"], claim["display_name"]) for claim in call["claims"]] == [
        ("k1", "HBM")
    ]
    assert [row["ref"] for row in call["claims"][0]["candidates"]] == ["c1"]
    assert call["policy_version"] == "resolver-v2"


def test_retry_after_a_crash_reuses_the_recorded_resolution(db_session):
    _seed_head(db_session, with_memory=True)
    request = _leased_request(db_session, item="resolve-crash-post")
    _reviewed(db_session, request, _hbm_naming_memory())
    provider = ResolveProvider(_decision())
    processor = _resolver_processor(provider, fault=CrashAfterResolution())

    with pytest.raises(RuntimeError, match="injected crash"):
        processor.process(request.id, request.lease_token)
    processor.process(request.id, request.lease_token)

    assert len(provider.calls) == 1
    with SessionLocal() as session:
        assert len(_head_relationships(session)) == 1

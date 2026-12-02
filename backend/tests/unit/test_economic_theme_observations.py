from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select

from app.database import SessionLocal
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy_runtime import (
    ClaimAssignment,
    ClaimReviewArtifact,
    ClassificationAttempt,
    ClassificationAttemptEvent,
    ExtractionArtifact,
    GenerationInputManifest,
    InterpretationSelection,
    InterpretationSet,
    LensEligibilityRevision,
    MetricsRevision,
    ReaderCapabilityManifest,
    ReaderSnapshotBundle,
    ReaderSnapshotEntry,
    ServingGeneration,
    TaxonomyAuthority,
    ThemeMetric,
    ThemeObservation,
    ThemeSignalObservation,
)
from app.models.stock_universe import StockUniverse
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_seed import seed_initial_dimensions
from app.services.economic_taxonomy_snapshot_builder import (
    GenerationSnapshotInputs,
    build_snapshot_bundle,
)
from app.services.economic_theme_metrics_service import EconomicThemeMetricsService
from app.services.economic_theme_observation_service import (
    EconomicThemeObservationService,
    materialize_assignment_facts,
)

from .economic_taxonomy_reader_helpers import successor_version

NOW = datetime(2026, 9, 21, 8, 0, tzinfo=timezone.utc)


def _setup(db_session):
    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.create_draft(actor="test:author", reason="observation fixture")
    seed_initial_dimensions(repo, draft.id, actor="test:author")
    parent = repo.create_theme(
        draft.id,
        display_name="Copper",
        definition="Copper exposure.",
        mechanism="Copper economics",
        lifecycle="established",
        lifecycle_policy_version="lifecycle-v1",
        actor="test:author",
    )
    child = repo.create_theme(
        draft.id,
        display_name="Copper Miners",
        definition="Copper mining exposure.",
        mechanism="Mine economics",
        lifecycle="established",
        lifecycle_policy_version="lifecycle-v1",
        actor="test:author",
    )
    repo.add_specialization(
        draft.id, narrower=child.id, broader=parent.id, actor="test:author"
    )
    taxonomy = repo.seal_draft(draft.id)
    db_session.add_all(
        [
            TaxonomyAuthority(
                id=1,
                mode="shadow",
                processing_taxonomy_version_id=taxonomy.id,
                processing_head_revision=1,
                authority_epoch=1,
                writes_fenced=False,
                rollback_state="ready",
            ),
            StockUniverse(id=42, symbol="FCX", name="Freeport-McMoRan", market="US"),
        ]
    )
    db_session.commit()
    admitted = EconomicSourceAdmissionService(db_session).admit_content(
        EvidenceAdmission(
            provider="x",
            canonical_item_id="copper-post",
            capture_route="legacy",
            original_text="Copper miners broke out on stronger demand.",
            preparation_version="prep-v1",
            provider_revision_id="rev-1",
            provider_revision_order=1,
            grounding_snapshot={"companies": [{"security_id": 42, "symbol": "FCX"}]},
            captured_at=NOW,
            observed_at=NOW,
            available_at=NOW,
            evidence_channels=("fundamental", "narrative"),
        )
    )
    request = EconomicTaxonomyWorkRepository(db_session).enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    extraction = ExtractionArtifact(
        evidence_packet_id=admitted.packet_id,
        extraction_policy_version="extract-v1",
        result_status="accepted_candidates",
        result_payload={},
        provider_response_hash="extract",
    )
    db_session.add(extraction)
    db_session.flush()
    review = ClaimReviewArtifact(
        extraction_artifact_id=extraction.id,
        claim_review_policy_version="review-v1",
        facet_catalog_semantic_hash="facet-v1",
        result_status="accepted_candidates",
        result_payload={},
        provider_response_hash="review",
    )
    db_session.add(review)
    db_session.flush()
    attempt = ClassificationAttempt(
        processing_request_id=request.id,
        claim_review_artifact_id=review.id,
        input_taxonomy_version_id=taxonomy.id,
        resolver_policy_version="resolver-v1",
        naming_policy_version="naming-v1",
        derivation_policy_version="derive-v1",
        result_status="completed",
        result_payload={},
    )
    db_session.add(attempt)
    db_session.flush()
    db_session.add(
        ClassificationAttemptEvent(
            classification_attempt_id=attempt.id,
            sequence_number=1,
            event_type="completed",
            event_payload={},
        )
    )
    assignment = ClaimAssignment(
        classification_attempt_id=attempt.id,
        claim_fingerprint="copper-claim",
        economic_theme_id=child.id,
        exposure_support="direct",
        claim_payload={
            "securities": [
                {
                    "security_id": 42,
                    "role": "producer",
                    "confidence": 0.9,
                    "directness": "direct",
                    "rationale": "Copper producer",
                }
            ],
            "signals": [
                {
                    "signal_kind": "breakout",
                    "security_id": 42,
                    "detected_at": NOW.isoformat(),
                    "effective_at": NOW.isoformat(),
                    "normalized_payload": {"strength": 0.8},
                }
            ],
        },
        provenance={},
    )
    db_session.add(assignment)
    db_session.commit()
    eligibility = db_session.scalar(
        select(LensEligibilityRevision).where(
            LensEligibilityRevision.evidence_packet_id == admitted.packet_id
        )
    )
    return taxonomy, parent, child, admitted, attempt, assignment, eligibility


def _generation(db_session, taxonomy, admitted, attempt, eligibility, **selection):
    manifest = GenerationInputManifest(
        status="unsealed",
        semantic_invalidation_revision=0,
        committed_revision_tuples=[],
        selections=[
            {
                "lineage": str(admitted.source_lineage_id),
                "evidence_packet_id": str(admitted.packet_id),
                "eligibility_revision": eligibility.revision_number,
                **selection,
            }
        ],
        created_by="test:publisher",
    )
    db_session.add(manifest)
    db_session.flush()
    manifest.seal(semantic_hash="manifest", artifact_integrity_hash="manifest-artifact")
    interpretation = InterpretationSet(
        status="unsealed",
        generation_input_manifest_id=manifest.id,
        created_by="test:publisher",
    )
    db_session.add(interpretation)
    db_session.flush()
    db_session.add(
        InterpretationSelection(
            interpretation_set_id=interpretation.id,
            source_lineage_id=admitted.source_lineage_id,
            evidence_packet_id=admitted.packet_id,
            selected_classification_attempt_id=attempt.id,
            pinned_evidence_revision_ordinal=admitted.evidence_revision_ordinal,
        )
    )
    db_session.flush()
    interpretation.seal(
        semantic_hash="interpretation", artifact_integrity_hash="artifact"
    )
    metrics = MetricsRevision(
        status="unsealed",
        interpretation_set_id=interpretation.id,
        generation_input_manifest_id=manifest.id,
        formula_version="metrics-v1",
        as_of=NOW,
        created_by="test:publisher",
    )
    snapshots = ReaderSnapshotBundle(
        status="unsealed",
        generation_input_manifest_id=manifest.id,
        payload={},
        created_by="test:publisher",
    )
    capability = ReaderCapabilityManifest(
        backend_contract=1,
        frontend_contract=1,
        migration_version="0049",
        consumer_test_hash="tests",
        verified_by="test:publisher",
    )
    db_session.add_all([metrics, snapshots, capability])
    db_session.flush()
    metrics.seal(semantic_hash="metrics", artifact_integrity_hash="metrics-artifact")
    snapshots.seal(
        semantic_hash="snapshots", artifact_integrity_hash="snapshot-artifact"
    )
    generation = ServingGeneration(
        taxonomy_version_id=taxonomy.id,
        interpretation_set_id=interpretation.id,
        metrics_revision_id=metrics.id,
        generation_input_manifest_id=manifest.id,
        reader_snapshot_bundle_id=snapshots.id,
        reader_capability_manifest_id=capability.id,
        semantic_hash="generation",
        artifact_integrity_hash="generation-artifact",
        created_by="test:publisher",
    )
    db_session.add(generation)
    db_session.commit()
    return generation


def test_materializes_primary_parent_constituent_and_signal_facts_idempotently(
    db_session,
):
    taxonomy, parent, _child, admitted, attempt, assignment, eligibility = _setup(
        db_session
    )

    first = materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    second = materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    db_session.commit()

    assert first == second
    assert first.primary_observations == 2
    assert first.derived_observations == 2
    assert first.constituent_exposures == 1
    assert first.signal_observations == 1
    derived = db_session.scalars(
        select(ThemeObservation).where(
            ThemeObservation.observation_kind == "derived_parent"
        )
    ).all()
    assert {row.payload["economic_theme_id"] for row in derived} == {str(parent.id)}
    assert all(
        row.payload["root_claim_id"] == assignment.claim_fingerprint for row in derived
    )
    signal = db_session.scalar(select(ThemeSignalObservation))
    assert signal.payload["source_family_id"] == str(admitted.source_family_id)
    assert signal.payload["effective_at"] == NOW.isoformat()


def test_generation_queries_ignore_later_auxiliary_revisions(db_session):
    taxonomy, _parent, _child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    generation = _generation(db_session, taxonomy, admitted, attempt, eligibility)
    service = EconomicThemeObservationService(SessionLocal)
    before = service.observations_for_generation(generation.id)
    EconomicSourceAdmissionService(db_session).revise_lens_eligibility(
        admitted.packet_id,
        add="technical",
        reason="later eligibility",
    )
    db_session.commit()

    after = service.observations_for_generation(generation.id)

    assert after == before
    assert {row.evidence_channel for row in after} == {"fundamental", "narrative"}


def test_metrics_exclude_signals_without_pinned_technical_eligibility(db_session):
    taxonomy, _parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    generation = _generation(db_session, taxonomy, admitted, attempt, eligibility)
    service = EconomicThemeMetricsService(db_session)
    inputs = service._load_inputs(
        taxonomy_version_id=taxonomy.id,
        interpretation_set_id=generation.interpretation_set_id,
        generation_input_manifest_id=generation.generation_input_manifest_id,
        pinned_eligibility_revisions={},
    )
    selected = next(value for value in inputs if value.theme_id == child.id)

    assert selected.signals == ()
    assert service.calculate(selected, as_of=NOW).technical_attention.availability == (
        "unavailable"
    )


def test_generation_filters_observations_by_pinned_lens_eligibility(db_session):
    taxonomy, _parent, _child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    revised = EconomicSourceAdmissionService(db_session).revise_lens_eligibility(
        admitted.packet_id,
        remove="fundamental",
        reason="fundamental evidence no longer eligible",
    )
    generation = _generation(db_session, taxonomy, admitted, attempt, revised)

    observations = EconomicThemeObservationService(
        SessionLocal
    ).observations_for_generation(generation.id)

    assert {row.evidence_channel for row in observations} == {"narrative"}


def test_snapshot_filters_observations_by_pinned_lens_eligibility(db_session):
    taxonomy, parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )
    revised = EconomicSourceAdmissionService(db_session).revise_lens_eligibility(
        admitted.packet_id,
        remove="fundamental",
        reason="fundamental evidence no longer eligible",
    )
    generation = _generation(db_session, taxonomy, admitted, attempt, revised)

    bundle = build_snapshot_bundle(
        db_session,
        GenerationSnapshotInputs(
            taxonomy_version_id=taxonomy.id,
            interpretation_set_id=generation.interpretation_set_id,
            generation_input_manifest_id=generation.generation_input_manifest_id,
            metrics_revision_id=generation.metrics_revision_id,
            created_by="test:publisher",
        ),
    )
    catalog = db_session.scalar(
        select(ReaderSnapshotEntry).where(
            ReaderSnapshotEntry.reader_snapshot_bundle_id == bundle.id,
            ReaderSnapshotEntry.snapshot_kind == "economic_themes",
        )
    ).payload
    by_id = {row["economic_theme_id"]: row for row in catalog["themes"]}

    assert by_id[str(child.id)]["direct_observation_count"] == 1
    assert by_id[str(parent.id)]["derived_observation_count"] == 1
    assert by_id[str(child.id)]["signals"] == []




def _catalog_and_metrics(db_session, taxonomy, generation):
    """Build a successor version's catalog and metrics over the same claims."""

    bundle = build_snapshot_bundle(
        db_session,
        GenerationSnapshotInputs(
            taxonomy_version_id=taxonomy.id,
            interpretation_set_id=generation.interpretation_set_id,
            generation_input_manifest_id=generation.generation_input_manifest_id,
            metrics_revision_id=generation.metrics_revision_id,
            created_by="test:publisher",
        ),
    )
    catalog = db_session.scalar(
        select(ReaderSnapshotEntry).where(
            ReaderSnapshotEntry.reader_snapshot_bundle_id == bundle.id,
            ReaderSnapshotEntry.snapshot_kind == "economic_themes",
        )
    ).payload
    metrics = EconomicThemeMetricsService(db_session).calculate_metrics(
        taxonomy_version_id=taxonomy.id,
        interpretation_set_id=generation.interpretation_set_id,
        generation_input_manifest_id=generation.generation_input_manifest_id,
        as_of=NOW,
        actor="test:publisher",
    )
    metric_rows = db_session.scalars(
        select(ThemeMetric).where(ThemeMetric.metrics_revision_id == metrics.id)
    ).all()
    return (
        {row["economic_theme_id"]: row for row in catalog["themes"]},
        {(row.economic_theme_id, row.ranking_view): row for row in metric_rows},
    )


def _materialize(db_session, taxonomy, attempt, eligibility):
    materialize_assignment_facts(
        db_session,
        classification_attempt_id=attempt.id,
        evidence_channels=eligibility.evidence_channels,
        taxonomy_version_id=taxonomy.id,
        detector_policy_version="signals-v1",
    )


def _materialized(db_session):
    taxonomy, parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    _materialize(db_session, taxonomy, attempt, eligibility)
    generation = _generation(db_session, taxonomy, admitted, attempt, eligibility)
    return taxonomy, parent, child, generation


def test_derived_rows_count_only_toward_the_parent_they_name(db_session):
    # #828: a claim's derived_parent rows also counted toward its own theme.
    taxonomy, parent, child, generation = _materialized(db_session)

    themes, _metrics = _catalog_and_metrics(db_session, taxonomy, generation)

    assert {
        row["display_name"]: (
            row["direct_observation_count"],
            row["derived_observation_count"],
        )
        for row in themes.values()
    } == {"Copper Miners": (2, 0), "Copper": (0, 2)}


def _with_base_metals(db_session, version_id, *, broader_than=None):
    """Seal a child version that adds a Base Metals theme."""

    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.clone_draft(version_id, actor="test:author", reason="new theme")
    base_metals = repo.create_theme(
        draft.id,
        display_name="Base Metals",
        definition="Base metal exposure.",
        mechanism="Base metal economics",
        lifecycle="established",
        lifecycle_policy_version="lifecycle-v1",
        actor="test:author",
    )
    if broader_than is not None:
        repo.add_specialization(
            draft.id, narrower=broader_than, broader=base_metals.id, actor="test:author"
        )
    sealed = repo.seal_draft(draft.id)
    db_session.commit()
    return sealed, base_metals


def _counts(themes):
    return {
        row["display_name"]: (
            row["direct_observation_count"],
            row["derived_observation_count"],
        )
        for row in themes.values()
    }


def test_child_merged_into_a_non_parent_keeps_derived_rows_on_its_parent(db_session):
    taxonomy, _parent, child, generation = _materialized(db_session)
    widened, base_metals = _with_base_metals(db_session, taxonomy.id)
    merged = successor_version(db_session, widened.id, child.id, redirect_to=base_metals.id)

    themes, _metrics = _catalog_and_metrics(db_session, merged, generation)

    assert _counts(themes) == {"Copper": (0, 2), "Base Metals": (2, 0)}


def test_parent_merged_into_the_claims_theme_drops_the_derived_rows(db_session):
    # Seal refuses a parent merged straight into its child (specialization_cycle),
    # so both merge into one theme, the one that then holds the claim.
    taxonomy, parent, child, generation = _materialized(db_session)
    widened, base_metals = _with_base_metals(db_session, taxonomy.id)
    merged = successor_version(db_session, widened.id, child.id, redirect_to=base_metals.id)
    merged = successor_version(db_session, merged.id, parent.id, redirect_to=base_metals.id)

    themes, _metrics = _catalog_and_metrics(db_session, merged, generation)

    assert _counts(themes) == {"Base Metals": (2, 0)}


def test_derived_rows_naming_two_merged_parents_count_once(db_session):
    taxonomy, parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    widened, base_metals = _with_base_metals(
        db_session, taxonomy.id, broader_than=child.id
    )
    # Each channel's derived row names both parents.
    _materialize(db_session, widened, attempt, eligibility)
    generation = _generation(db_session, widened, admitted, attempt, eligibility)
    merged = successor_version(
        db_session, widened.id, base_metals.id, redirect_to=parent.id
    )

    themes, _metrics = _catalog_and_metrics(db_session, merged, generation)

    assert _counts(themes) == {"Copper": (0, 2), "Copper Miners": (2, 0)}


def test_merged_theme_claims_count_toward_its_target(db_session):
    taxonomy, parent, child, generation = _materialized(db_session)
    merged = successor_version(db_session, taxonomy.id, child.id, redirect_to=parent.id)

    themes, metrics = _catalog_and_metrics(db_session, merged, generation)

    target = themes[str(parent.id)]
    assert set(themes) == {str(parent.id)}
    assert [row["canonical_symbol"] for row in target["constituents"]] == ["FCX"]
    assert target["direct_observation_count"] == 2
    assert target["deduplicated_source_family_count"] == 1
    assert {theme_id for theme_id, _view in metrics} == {parent.id}
    assert metrics[(parent.id, "narrative_attention")].available


def test_retired_theme_leaves_catalog_and_metrics_without_moving_claims(db_session):
    taxonomy, parent, child, generation = _materialized(db_session)
    retired = successor_version(db_session, taxonomy.id, child.id)

    themes, metrics = _catalog_and_metrics(db_session, retired, generation)

    parent_row = themes[str(parent.id)]
    assert set(themes) == {str(parent.id)}
    assert parent_row["constituents"] == []
    assert parent_row["direct_observation_count"] == 0
    # The retired child's claim no longer supports its parent either.
    assert parent_row["derived_observation_count"] == 0
    assert parent_row["deduplicated_source_family_count"] == 0
    assert {theme_id for theme_id, _view in metrics} == {parent.id}
    assert not metrics[(parent.id, "narrative_attention")].available


def test_claims_merged_into_a_retired_theme_count_nowhere(db_session):
    taxonomy, parent, child, generation = _materialized(db_session)
    merged = successor_version(db_session, taxonomy.id, child.id, redirect_to=parent.id)
    retired = successor_version(db_session, merged.id, parent.id)

    themes, metrics = _catalog_and_metrics(db_session, retired, generation)

    assert themes == {}
    assert metrics == {}


def test_merge_keeps_social_memberships_on_the_theme_they_name(db_session):
    from uuid import UUID

    from app.services.economic_social_taxonomy_adapter import (
        EconomicSocialTaxonomyAdapter,
    )
    from app.services.social_theme_market_service import EconomicAcceptedBasketReader

    taxonomy, parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    _materialize(db_session, taxonomy, attempt, eligibility)
    db_session.add(
        StockUniverse(id=43, symbol="SCCO", name="Southern Copper", market="US")
    )
    db_session.flush()
    adapter = EconomicSocialTaxonomyAdapter(db_session)
    pins = []
    for theme, security_id in ((child, 42), (parent, 43)):
        association = adapter.get_or_create_association(theme.id, security_id)
        revision = adapter.revise(
            association.id,
            state="accepted",
            idempotency_key=f"accepted:{security_id}",
            actor="admin:test",
            reason="reviewed membership",
            mirror_acknowledged=True,
        )
        adapter.pin_revision(revision.id)
        pins.append(
            {
                "association_id": str(association.id),
                "revision_number": revision.revision_number,
            }
        )
    db_session.commit()
    generation = _generation(
        db_session,
        taxonomy,
        admitted,
        attempt,
        eligibility,
        social_association_revisions=pins,
    )
    merged = successor_version(db_session, taxonomy.id, child.id, redirect_to=parent.id)

    themes, _metrics = _catalog_and_metrics(db_session, merged, generation)

    memberships = themes[str(parent.id)]["social_memberships"]
    assert [row["canonical_symbol"] for row in memberships] == ["SCCO"]
    # Social confirmation reads each theme's pinned basket; a membership naming
    # another theme would fail it with basket_identity_mismatch.
    for theme_id, theme in themes.items():
        EconomicAcceptedBasketReader(
            db_session,
            economic_theme_id=UUID(theme_id),
            association_revision_ref_ids=tuple(
                UUID(row["association_revision_ref_id"])
                for row in theme["social_memberships"]
            ),
        ).read_markets("copper", ("US",))


def test_merge_over_overlapping_source_and_target_evidence_counts_each_row_once(
    db_session,
):
    from app.models.economic_taxonomy_runtime import DevelopmentSelectionRevision
    from app.models.theme import ContentItem
    from app.services.theme_development_service import record_developments

    taxonomy, parent, child, admitted, attempt, _assignment, eligibility = _setup(
        db_session
    )
    # The same source also makes a claim on the target itself.
    db_session.add(
        ClaimAssignment(
            classification_attempt_id=attempt.id,
            claim_fingerprint="copper-parent-claim",
            economic_theme_id=parent.id,
            exposure_support="direct",
            claim_payload={"securities": [], "signals": []},
            provenance={},
        )
    )
    db_session.commit()
    _materialize(db_session, taxonomy, attempt, eligibility)
    item = ContentItem(
        source_type="twitter",
        external_id="copper-development",
        url="https://x.com/example/status/copper-development",
        content="Freeport confirmed a Grasberg expansion 2026-09.",
        published_at=NOW,
    )
    db_session.add(item)
    db_session.flush()
    # One development linked to both the source and the target.
    [development] = record_developments(
        db_session,
        item=item,
        pipeline="narrative",
        analysis_channel="narrative",
        revision="c" * 64,
        theme_ids=[],
        economic_theme_ids=[child.id, parent.id],
        source_family_id=admitted.source_family_id,
        sources={"primary": item.content},
        observations=[
            {
                "theme_ids": [],
                "actor": "Freeport",
                "action": "expansion",
                "object": "Grasberg expansion",
                "event_time": "2026-09",
                "reference": None,
                "status": "confirmed",
                "summary": "Freeport confirmed a Grasberg expansion.",
                "quantities": [],
                "citations": [
                    {
                        "source_id": "primary",
                        "quote": "Freeport confirmed a Grasberg expansion 2026-09",
                    }
                ],
            }
        ],
        available_at=NOW,
    )
    selection = db_session.scalar(select(DevelopmentSelectionRevision))
    db_session.commit()
    generation = _generation(
        db_session,
        taxonomy,
        admitted,
        attempt,
        eligibility,
        development_selections=[
            {
                "development_identity": str(selection.development_identity),
                "revision_number": selection.revision_number,
            }
        ],
    )
    merged = successor_version(db_session, taxonomy.id, child.id, redirect_to=parent.id)

    themes, _metrics = _catalog_and_metrics(db_session, merged, generation)

    target = themes[str(parent.id)]
    assert [row["observation_id"] for row in target["developments"]] == [
        development.id
    ]
    # Two claims, two channels each: four primary rows. The merged claim's
    # derived rows name the target, which already holds that claim, so they
    # add nothing.
    assert target["direct_observation_count"] == 4
    assert target["derived_observation_count"] == 0
    assert target["deduplicated_source_family_count"] == 1
    assert [row["canonical_symbol"] for row in target["constituents"]] == ["FCX"]

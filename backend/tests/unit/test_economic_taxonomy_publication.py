from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from app.domain.economic_taxonomy.policy import DEPLOYED_POLICY_VERSIONS
from app.domain.economic_taxonomy.contracts import AdminPrincipal
from app.infra.db.repositories.economic_taxonomy_publication_repo import (
    EconomicTaxonomyPublicationRepository,
    PublicationInvariantError,
)
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import EconomicThemeRevision, TaxonomyVersion
from app.models.economic_taxonomy_runtime import (
    GenerationInputManifest,
    InterpretationSet,
    MetricsRevision,
    ReaderCapabilityManifest,
    ReaderSnapshotBundle,
    ReaderSnapshotPointer,
    ServingGeneration,
    ServingGenerationEvent,
    TaxonomyAuthority,
    TaxonomyProjectionEvent,
    TaxonomySourceRevisionLog,
)
from app.models.theme import ThemeCluster
from app.services.economic_taxonomy_benchmark_store import (
    benchmark_anchor_version,
    register_verified_benchmark,
)
from app.services.economic_taxonomy_processor import SYSTEM_ACTOR
from app.services.economic_taxonomy_publication import (
    BenchmarkRejected,
    CompatibilityProjection,
    EconomicTaxonomyPublicationCoordinator,
    InjectedPublicationCrash,
    ManifestChanged,
)
from app.services.economic_taxonomy_publication_compatibility import (
    CompatibilityProjection as SplitCompatibilityProjection,
)
from app.services.economic_taxonomy_runtime import EconomicTaxonomyRuntimeService
from sqlalchemy import event, select

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)
ADMIN = AdminPrincipal(
    subject="admin:alice",
    auth_method="admin_api_key",
    roles=frozenset({"taxonomy:review"}),
)


def test_publication_facade_preserves_split_contract_identity():
    assert SplitCompatibilityProjection is CompatibilityProjection


def _seed(db_session, *, include_benchmark=True, actor=ADMIN.subject, mode="dual"):
    repository = EconomicTaxonomyRepository(db_session)
    draft = repository.create_draft(actor=actor, reason="publication fixture")
    taxonomy = repository.seal_draft(draft.id)
    capability = ReaderCapabilityManifest(
        backend_contract=1,
        frontend_contract=1,
        migration_version="0055",
        consumer_test_hash="publication-tests-v1",
        verified_by=ADMIN.subject,
    )
    authority = TaxonomyAuthority(
        id=1,
        mode=mode,
        processing_taxonomy_version_id=taxonomy.id,
        processing_head_revision=4,
        authority_epoch=7,
        writes_fenced=False,
        semantic_invalidation_revision=0,
        cutover_catch_up_cursor=[],
        rollback_state="ready",
    )
    db_session.add_all([capability, authority])
    if include_benchmark:
        _register_benchmark(db_session, taxonomy.semantic_hash)
    db_session.commit()
    return taxonomy, capability


def _register_benchmark(db_session, taxonomy_hash):
    register_verified_benchmark(
        db_session,
        report={
            "passed": True,
            "fixture_version": 1,
            "taxonomy_hash": taxonomy_hash,
            "policy_bundle": "economic-taxonomy-v1",
            "policy_versions": DEPLOYED_POLICY_VERSIONS,
            "errors": [],
            "cases": [],
        },
        verified_by=ADMIN.subject,
    )


def _advance_processing_head(db_session, parent, *, actor, theme_name):
    repository = EconomicTaxonomyRepository(db_session)
    draft = repository.clone_draft(parent.id, actor=actor, reason=theme_name)
    repository.create_theme(
        draft.id,
        display_name=theme_name,
        definition=f"{theme_name} economics.",
        mechanism=f"{theme_name} demand drives revenue.",
        lifecycle="provisional",
        lifecycle_policy_version="lifecycle-v1",
        actor=actor,
    )
    child = repository.seal_draft(draft.id)
    db_session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id = child.id
    db_session.commit()
    assert child.semantic_hash != parent.semantic_hash
    return child


def _coordinator(db_session, **overrides):
    factory = lambda: db_session.__class__(bind=db_session.get_bind())
    return EconomicTaxonomyPublicationCoordinator(
        factory,
        clock=lambda: NOW,
        **overrides,
    )


def test_prepare_builds_all_artifacts_from_one_manifest(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(db_session)

    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])
    prepared = coordinator.prepare_generation(
        cutoff,
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )

    with db_session.__class__(bind=db_session.get_bind()) as check:
        generation = prepared.load(check)
        interpretation = check.get(InterpretationSet, generation.interpretation_set_id)
        metrics = check.get(MetricsRevision, generation.metrics_revision_id)
        snapshots = check.get(
            ReaderSnapshotBundle, generation.reader_snapshot_bundle_id
        )
        assert interpretation.generation_input_manifest_id == cutoff.manifest_id
        assert metrics.generation_input_manifest_id == cutoff.manifest_id
        assert snapshots.generation_input_manifest_id == cutoff.manifest_id
        assert [event.event_type for event in generation.events] == ["prepared"]
        benchmark = generation.events[0].details["benchmark"]
        assert benchmark["passed"] is True
        assert benchmark["benchmark_result_id"]
        assert benchmark["report_hash"]
        assert check.get(TaxonomyAuthority, 1).serving_generation_id is None


def test_lock_authority_returns_the_row_as_locked_not_as_first_loaded(db_session):
    # #556: a caller that loaded the authority earlier in the session must see
    # a cutover or epoch change committed before its lock, not the stale copy.
    from sqlalchemy import update

    repo = EconomicTaxonomyPublicationRepository(db_session)
    loaded = repo.lock_authority()
    db_session.commit()
    assert (loaded.authority_epoch, loaded.writes_fenced) == (1, False)
    assert db_session.get(TaxonomyAuthority, 1) is loaded  # held in the identity map

    # Another transaction's commit: the row changes, the session's copy does not.
    db_session.execute(
        update(TaxonomyAuthority)
        .where(TaxonomyAuthority.id == 1)
        .values(authority_epoch=2, writes_fenced=True)
        .execution_options(synchronize_session=False)
    )
    assert loaded.authority_epoch == 1

    locked = repo.lock_authority()

    assert (locked.authority_epoch, locked.writes_fenced) == (2, True)


def test_ordinary_post_cutoff_revision_does_not_abort(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(db_session)
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])
    prepared = coordinator.prepare_generation(
        cutoff,
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )
    with db_session.__class__(bind=db_session.get_bind()) as later:
        authority = EconomicTaxonomyPublicationRepository(later).lock_authority()
        EconomicTaxonomyPublicationRepository(later).append_source_revision(
            producer_kind="content",
            logical_source_key="article:after-cutoff",
            revision_kind="evidence",
            revision_number=1,
            content_hash="later",
            authority_epoch=authority.authority_epoch,
        )
        later.commit()

    coordinator.publish_generation(prepared.id, principal=ADMIN)

    with db_session.__class__(bind=db_session.get_bind()) as check:
        authority = check.get(TaxonomyAuthority, 1)
        manifest = check.get(GenerationInputManifest, cutoff.manifest_id)
        assert authority.serving_generation_id == prepared.id
        assert authority.cutover_catch_up_cursor == manifest.committed_revision_tuples
        assert authority.authority_epoch == 8
        assert {
            row.reader_key for row in check.scalars(select(ReaderSnapshotPointer))
        } == {"economic_taxonomy", "economic_themes"}


def test_structural_invalidator_abandons_without_switch(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(db_session)
    prepared = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )
    with db_session.__class__(bind=db_session.get_bind()) as changed:
        EconomicTaxonomyPublicationRepository(changed).append_semantic_invalidation(
            reason="reviewed split", actor=ADMIN.subject
        )
        changed.commit()

    with pytest.raises(ManifestChanged, match="semantic_invalidation_changed"):
        coordinator.publish_generation(prepared.id, principal=ADMIN)

    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).serving_generation_id is None
        events = check.scalars(
            select(ServingGenerationEvent)
            .where(ServingGenerationEvent.serving_generation_id == prepared.id)
            .order_by(ServingGenerationEvent.sequence_number)
        ).all()
        assert [event.event_type for event in events] == ["prepared", "abandoned"]


def test_crash_after_commit_leaves_published_events_pollable(db_session):
    _taxonomy, capability = _seed(db_session)

    def compatibility(_session, context):
        return [
            CompatibilityProjection(
                source_lineage="post:1",
                projection_kind="legacy_theme",
                projection_version=1,
                target="legacy",
                payload={"themes": []},
                origin_representation="economic",
                selected_interpretation_version=str(context.interpretation_set_id),
                mapping_version=str(context.taxonomy_version_id),
            )
        ]

    coordinator = _coordinator(db_session, compatibility_builder=compatibility)
    prepared = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )

    def crash():
        raise InjectedPublicationCrash("publication_commit_before_notification")

    with pytest.raises(InjectedPublicationCrash):
        coordinator.publish_generation(
            prepared.id, principal=ADMIN, notify_delivery_workers=crash
        )

    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).serving_generation_id == prepared.id
        assert (
            check.scalar(
                select(ServingGenerationEvent.id).where(
                    ServingGenerationEvent.serving_generation_id == prepared.id,
                    ServingGenerationEvent.event_type == "published",
                )
            )
            is not None
        )
        assert (
            check.scalar(
                select(TaxonomyProjectionEvent.id).where(
                    TaxonomyProjectionEvent.serving_generation_id == prepared.id
                )
            )
            is not None
        )


def test_abandoned_generation_events_are_never_delivery_eligible(db_session):
    _taxonomy, capability = _seed(db_session)

    def compatibility(_session, context):
        return [
            CompatibilityProjection(
                source_lineage="post:abandoned",
                projection_kind="legacy_theme",
                projection_version=1,
                target="legacy",
                payload={"themes": []},
                origin_representation="economic",
                selected_interpretation_version=str(context.interpretation_set_id),
                mapping_version=str(context.taxonomy_version_id),
            )
        ]

    coordinator = _coordinator(db_session, compatibility_builder=compatibility)
    prepared = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )
    coordinator.abandon(prepared.id, principal=ADMIN, reason="stale_parent")

    with db_session.__class__(bind=db_session.get_bind()) as check:
        eligible = check.scalars(
            select(TaxonomyProjectionEvent)
            .join(
                ServingGenerationEvent,
                ServingGenerationEvent.serving_generation_id
                == TaxonomyProjectionEvent.serving_generation_id,
            )
            .where(ServingGenerationEvent.event_type == "published")
        ).all()
        assert eligible == []


def test_mode_change_requires_trusted_principal(db_session):
    _seed(db_session)
    coordinator = _coordinator(db_session)
    untrusted = AdminPrincipal(
        subject="viewer:bob", auth_method="session", roles=frozenset()
    )

    with pytest.raises(PermissionError, match="taxonomy_publication_forbidden"):
        coordinator.capture_cutoff(principal=untrusted, selections=[])


def test_precommit_crash_keeps_old_authority_and_no_published_event(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(db_session)
    prepared = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
    )

    def crash():
        raise InjectedPublicationCrash("before_commit")

    with pytest.raises(InjectedPublicationCrash, match="before_commit"):
        coordinator.publish_generation(
            prepared.id, principal=ADMIN, before_commit=crash
        )

    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).serving_generation_id is None
        assert (
            check.scalar(
                select(ServingGenerationEvent.id).where(
                    ServingGenerationEvent.serving_generation_id == prepared.id,
                    ServingGenerationEvent.event_type == "published",
                )
            )
            is None
        )


def test_unhealthy_rollback_rebuilds_legacy_before_switch(db_session):
    _taxonomy, capability = _seed(db_session)

    def compatibility(_session, context):
        return [
            CompatibilityProjection(
                source_lineage="post:rollback",
                projection_kind="legacy_theme",
                projection_version=1,
                target="legacy",
                payload={"themes": ["memory"]},
                origin_representation="economic",
                selected_interpretation_version=str(context.interpretation_set_id),
                mapping_version=str(context.taxonomy_version_id),
            )
        ]

    coordinator = _coordinator(db_session, compatibility_builder=compatibility)
    first = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="economic",
    )
    coordinator.publish_generation(first.id, principal=ADMIN)

    rolled_back = coordinator.rollback(principal=ADMIN, reason="delivery unhealthy")

    with db_session.__class__(bind=db_session.get_bind()) as check:
        authority = check.get(TaxonomyAuthority, 1)
        assert rolled_back.id == authority.serving_generation_id
        assert authority.mode == "legacy"
        assert authority.writes_fenced is False
        assert authority.rollback_state == "ready"
        assert EconomicTaxonomyRuntimeService(check).generation_acknowledged(first.id)
        recovery = check.scalar(
            select(TaxonomySourceRevisionLog).where(
                TaxonomySourceRevisionLog.revision_kind == "rollback_recovery"
            )
        )
        assert recovery is not None


def test_healthy_rollback_projects_economic_developments(db_session, monkeypatch):
    # Developments recorded under economic authority need legacy links on every
    # rollback, not only on the recovery path, and in the transaction that
    # switches to legacy: none may commit after it and before the links (#513).
    import app.services.economic_taxonomy_publication as publication_module

    taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(db_session)
    first = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="economic",
    )
    coordinator.publish_generation(first.id, principal=ADMIN)
    # Links map through the served taxonomy, never the unpublished head (#775).
    _advance_processing_head(
        db_session, taxonomy, actor=SYSTEM_ACTOR, theme_name="Tanker Shipping"
    )
    projected = []
    monkeypatch.setattr(
        publication_module,
        "project_economic_developments",
        lambda session, version_id: projected.append(
            (version_id, session.get(TaxonomyAuthority, 1).mode)
        ),
    )

    coordinator.rollback(principal=ADMIN)

    assert projected == [(taxonomy.id, "economic")]


def test_failed_benchmark_does_not_prepare_candidate(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(
        db_session,
        benchmark_verifier=lambda _session, _context: {
            "passed": False,
            "failed_cases": ["contrast:memory-vs-storage"],
        },
    )
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])

    with pytest.raises(BenchmarkRejected, match="benchmark_failed"):
        coordinator.prepare_generation(
            cutoff,
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
        )

    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.query(ServingGenerationEvent).count() == 0


def test_passing_callback_cannot_bypass_durable_benchmark_artifact(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(
        db_session,
        benchmark_verifier=lambda _session, _context: {"passed": True},
    )
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])

    with pytest.raises(BenchmarkRejected, match="benchmark_result_missing"):
        coordinator.prepare_generation(
            cutoff,
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
        )


def test_default_benchmark_verification_fails_closed_without_registered_result(
    db_session,
):
    _taxonomy, capability = _seed(db_session, include_benchmark=False)
    coordinator = _coordinator(db_session)
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])

    with pytest.raises(BenchmarkRejected, match="benchmark_result_missing"):
        coordinator.prepare_generation(
            cutoff,
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
        )


def _prepare_and_publish(db_session, capability, target_mode):
    coordinator = _coordinator(db_session)
    prepared = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode=target_mode,
    )
    coordinator.publish_generation(prepared.id, principal=ADMIN)
    with db_session.__class__(bind=db_session.get_bind()) as check:
        details = prepared.load(check).events[0].details
        assert check.get(TaxonomyAuthority, 1).mode == target_mode
        return details["benchmark"]


@pytest.mark.parametrize("target_mode", ["dual", "economic"])
def test_reviewed_benchmark_covers_processor_derived_versions(db_session, target_mode):
    taxonomy, capability = _seed(db_session)
    first = _advance_processing_head(
        db_session, taxonomy, actor=SYSTEM_ACTOR, theme_name="Tanker Shipping"
    )
    _advance_processing_head(
        db_session, first, actor=SYSTEM_ACTOR, theme_name="Copper Mining"
    )

    benchmark = _prepare_and_publish(db_session, capability, target_mode)

    assert benchmark["taxonomy_hash"] == taxonomy.semantic_hash


def test_reviewed_operation_requires_a_new_benchmark(db_session):
    taxonomy, capability = _seed(db_session)
    processed = _advance_processing_head(
        db_session, taxonomy, actor=SYSTEM_ACTOR, theme_name="Tanker Shipping"
    )
    reviewed = _advance_processing_head(
        db_session, processed, actor=ADMIN.subject, theme_name="HBM Memory"
    )
    coordinator = _coordinator(db_session)
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])

    with pytest.raises(BenchmarkRejected, match="benchmark_result_missing"):
        coordinator.prepare_generation(
            cutoff,
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
            target_mode="economic",
        )

    _register_benchmark(db_session, reviewed.semantic_hash)
    db_session.commit()
    _advance_processing_head(
        db_session, reviewed, actor=SYSTEM_ACTOR, theme_name="Copper Mining"
    )
    benchmark = _prepare_and_publish(db_session, capability, "economic")

    assert benchmark["taxonomy_hash"] == reviewed.semantic_hash


def test_shadow_publication_needs_no_benchmark(db_session):
    taxonomy, capability = _seed(db_session, include_benchmark=False, mode="legacy")
    _advance_processing_head(
        db_session, taxonomy, actor=SYSTEM_ACTOR, theme_name="Tanker Shipping"
    )

    assert _prepare_and_publish(db_session, capability, "shadow") is None


def test_unbenchmarked_reviewed_operation_does_not_block_rollback(db_session):
    # Rollback serves the published taxonomy, whose benchmark already passed.
    taxonomy, capability = _seed(db_session)
    _prepare_and_publish(db_session, capability, "economic")
    _advance_processing_head(
        db_session, taxonomy, actor=ADMIN.subject, theme_name="HBM Memory"
    )

    assert _coordinator(db_session).rollback(principal=ADMIN).mode == "legacy"


def _legacy_theme_compatibility(theme_id):
    def compatibility(_session, context):
        return [
            CompatibilityProjection(
                source_lineage="post:shadow",
                projection_kind="legacy_theme",
                projection_version=1,
                target="legacy",
                payload={
                    "themes": [str(theme_id)],
                    "theme_details": [
                        {
                            "economic_theme_id": str(theme_id),
                            "display_name": "AI Memory",
                            "definition": "Memory exposed to AI demand.",
                            "lifecycle": "established",
                            "constituents": ["MU"],
                        }
                    ],
                },
                origin_representation="economic",
                selected_interpretation_version=str(context.interpretation_set_id),
                mapping_version=str(context.taxonomy_version_id),
            )
        ]

    return compatibility


def _deliver_all(db_session):
    with db_session.__class__(bind=db_session.get_bind()) as session:
        runtime = EconomicTaxonomyRuntimeService(session)
        claims = runtime.claim_deliveries_from_published_generations(
            worker_id="test-worker",
            expected_epoch=session.get(TaxonomyAuthority, 1).authority_epoch,
            now=NOW,
        )
        for claim in claims:
            runtime.apply_delivery(claim, expected_epoch=claim.claimed_epoch, now=NOW)
        session.commit()
        return claims


def _legacy_clusters(db_session, theme_id):
    with db_session.__class__(bind=db_session.get_bind()) as check:
        return check.scalars(
            select(ThemeCluster).where(
                ThemeCluster.canonical_key == f"economic_{theme_id.hex}"
            )
        ).all()


def test_shadow_generation_never_delivers_to_legacy_tables(db_session):
    _taxonomy, capability = _seed(db_session, mode="legacy")
    theme_id = uuid4()
    coordinator = _coordinator(
        db_session, compatibility_builder=_legacy_theme_compatibility(theme_id)
    )

    def publish(target_mode):
        prepared = coordinator.prepare_generation(
            coordinator.capture_cutoff(principal=ADMIN, selections=[]),
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
            target_mode=target_mode,
        )
        coordinator.publish_generation(prepared.id, principal=ADMIN)

    publish("shadow")

    assert _deliver_all(db_session) == []
    assert _legacy_clusters(db_session, theme_id) == []
    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).rollback_state == "ready"

    publish("dual")

    assert len(_deliver_all(db_session)) == 1
    assert {
        cluster.display_name for cluster in _legacy_clusters(db_session, theme_id)
    } == {"AI Memory"}


def test_dual_after_shadow_retracts_lineages_the_live_ancestor_delivered(db_session):
    _taxonomy, capability = _seed(db_session)
    theme_id = uuid4()
    mirrored = _coordinator(
        db_session, compatibility_builder=_legacy_theme_compatibility(theme_id)
    )
    prepared = mirrored.prepare_generation(
        mirrored.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="dual",
    )
    mirrored.publish_generation(prepared.id, principal=ADMIN)
    _deliver_all(db_session)
    mirrored.rollback(principal=ADMIN)
    _deliver_all(db_session)
    assert all(c.is_active for c in _legacy_clusters(db_session, theme_id))

    _prepare_and_publish(db_session, capability, "shadow")
    _prepare_and_publish(db_session, capability, "dual")
    _deliver_all(db_session)

    clusters = _legacy_clusters(db_session, theme_id)
    assert clusters
    assert not any(c.is_active for c in clusters)


def _catalog_compatibility(session, context):
    # Names legacy themes from the prepared taxonomy, as the default builder does.
    revisions = session.scalars(
        select(EconomicThemeRevision).where(
            EconomicThemeRevision.taxonomy_version_id == context.taxonomy_version_id
        )
    ).all()
    return [
        CompatibilityProjection(
            source_lineage="post:catalog",
            projection_kind="legacy_theme",
            projection_version=1,
            target="legacy",
            payload={
                "themes": [str(row.theme_id) for row in revisions],
                "theme_details": [
                    {
                        "economic_theme_id": str(row.theme_id),
                        "display_name": row.display_name,
                        "definition": row.definition,
                        "lifecycle": row.lifecycle,
                        "constituents": ["MU"],
                    }
                    for row in revisions
                ],
            },
            origin_representation="economic",
            selected_interpretation_version=str(context.interpretation_set_id),
            mapping_version=str(context.taxonomy_version_id),
        )
    ]


def test_rollback_serves_the_published_taxonomy_not_the_processing_head(db_session):
    # A rename sealed after the last publication must not reach legacy readers
    # through rollback, and rollback must not drop it from processing (#775).
    seed, capability = _seed(db_session)
    served = _advance_processing_head(
        db_session, seed, actor=SYSTEM_ACTOR, theme_name="AI Memory"
    )
    coordinator = _coordinator(db_session, compatibility_builder=_catalog_compatibility)
    published = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="economic",
    )
    coordinator.publish_generation(published.id, principal=ADMIN)
    _deliver_all(db_session)

    repository = EconomicTaxonomyRepository(db_session)
    draft = repository.clone_draft(served.id, actor=ADMIN.subject, reason="rename")
    revision = db_session.scalars(
        select(EconomicThemeRevision).where(
            EconomicThemeRevision.taxonomy_version_id == draft.id,
            EconomicThemeRevision.display_name == "AI Memory",
        )
    ).one()
    theme_id = revision.theme_id
    revision.display_name = "High Bandwidth Memory"
    renamed = repository.seal_draft(draft.id)
    db_session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id = renamed.id
    _register_benchmark(db_session, renamed.semantic_hash)
    db_session.commit()

    rolled_back = coordinator.rollback(principal=ADMIN)
    _deliver_all(db_session)

    assert {c.display_name for c in _legacy_clusters(db_session, theme_id)} == {
        "AI Memory"
    }
    with db_session.__class__(bind=db_session.get_bind()) as check:
        generation = check.get(ServingGeneration, rolled_back.id)
        assert generation.taxonomy_version_id == served.id
        authority = check.get(TaxonomyAuthority, 1)
        assert authority.mode == "legacy"
        assert authority.processing_taxonomy_version_id == renamed.id


def test_rollback_refuses_a_generation_superseded_before_capture(db_session):
    # A refresh published between rollback's read and its capture: rollback
    # must not supersede it with a legacy generation built from older inputs.
    taxonomy, capability = _seed(db_session)
    _prepare_and_publish(db_session, capability, "economic")
    coordinator = _coordinator(db_session)
    capture = coordinator.capture_cutoff

    def refresh_then_capture(**kwargs):
        _advance_processing_head(
            db_session, taxonomy, actor=SYSTEM_ACTOR, theme_name="Tanker Shipping"
        )
        _prepare_and_publish(db_session, capability, "economic")
        return capture(**kwargs)

    coordinator.capture_cutoff = refresh_then_capture

    with pytest.raises(ManifestChanged, match="serving_generation_changed"):
        coordinator.rollback(principal=ADMIN)
    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).mode == "economic"


def test_rollback_recovery_refuses_a_generation_no_longer_serving(db_session):
    _taxonomy, capability = _seed(db_session)
    coordinator = _coordinator(
        db_session, compatibility_builder=_legacy_theme_compatibility(uuid4())
    )
    first = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="economic",
    )
    coordinator.publish_generation(first.id, principal=ADMIN)
    begin = coordinator.rollback_recovery.begin

    def refresh_then_begin(**kwargs):
        _deliver_all(db_session)
        _prepare_and_publish(db_session, capability, "economic")
        return begin(**kwargs)

    coordinator.rollback_recovery.begin = refresh_then_begin

    with pytest.raises(ManifestChanged, match="serving_generation_changed"):
        coordinator.rollback(principal=ADMIN)
    with db_session.__class__(bind=db_session.get_bind()) as check:
        authority = check.get(TaxonomyAuthority, 1)
        assert (authority.mode, authority.writes_fenced) == ("economic", False)


@pytest.mark.parametrize("benchmarked", [False, True])
def test_rollback_from_shadow_leaves_legacy_as_it_served(db_session, benchmarked):
    # Legacy stayed authoritative through shadow and never received its
    # projections, so rollback delivers none and needs no benchmark.
    _taxonomy, capability = _seed(
        db_session, include_benchmark=benchmarked, mode="legacy"
    )
    theme_id = uuid4()
    coordinator = _coordinator(
        db_session, compatibility_builder=_legacy_theme_compatibility(theme_id)
    )
    shadow = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="shadow",
    )
    coordinator.publish_generation(shadow.id, principal=ADMIN)

    for _ in range(2):  # a repeated rollback must not deliver it either
        coordinator.rollback(principal=ADMIN)
        _deliver_all(db_session)

    assert _legacy_clusters(db_session, theme_id) == []
    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).mode == "legacy"


def test_processor_lineage_without_a_reviewed_anchor_fails_closed(db_session):
    _taxonomy, capability = _seed(db_session, actor=SYSTEM_ACTOR)
    coordinator = _coordinator(db_session)
    cutoff = coordinator.capture_cutoff(principal=ADMIN, selections=[])

    with pytest.raises(BenchmarkRejected, match="benchmark_anchor_missing"):
        coordinator.prepare_generation(
            cutoff,
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
            target_mode="dual",
        )


def test_shadow_publication_is_refused_after_dual(db_session):
    _taxonomy, capability = _seed(db_session, mode="legacy")
    _prepare_and_publish(db_session, capability, "shadow")
    _prepare_and_publish(db_session, capability, "shadow")
    coordinator = _coordinator(db_session)
    stale_shadow = coordinator.prepare_generation(
        coordinator.capture_cutoff(principal=ADMIN, selections=[]),
        principal=ADMIN,
        reader_capability_manifest_id=capability.id,
        target_mode="shadow",
    )
    _prepare_and_publish(db_session, capability, "dual")

    with pytest.raises(PublicationInvariantError, match="shadow_after_dual"):
        coordinator.prepare_generation(
            coordinator.capture_cutoff(principal=ADMIN, selections=[]),
            principal=ADMIN,
            reader_capability_manifest_id=capability.id,
            target_mode="shadow",
        )
    with pytest.raises(ManifestChanged, match="expected_parent_changed"):
        coordinator.publish_generation(stale_shadow.id, principal=ADMIN)
    with db_session.__class__(bind=db_session.get_bind()) as check:
        assert check.get(TaxonomyAuthority, 1).mode == "dual"


def _version(
    db_session, *, parent=None, actor=SYSTEM_ACTOR, semantic_hash="h", status="sealed"
):
    version = TaxonomyVersion(
        parent_version_id=parent.id if parent is not None else None,
        status=status,
        semantic_hash=semantic_hash,
        created_by=actor,
        reason="anchor fixture",
    )
    db_session.add(version)
    db_session.flush()
    return version


def test_anchor_walk_is_one_statement_for_a_deep_processor_chain(db_session):
    anchor = _version(db_session, actor=ADMIN.subject, semantic_hash="anchor")
    head = anchor
    for index in range(12):
        head = _version(db_session, parent=head, semantic_hash=f"processor-{index}")
    anchor_id, head_id = anchor.id, head.id
    db_session.commit()
    statements = []

    def record(_conn, _cursor, statement, *_args):
        if "economic_taxonomy_versions" in statement:
            statements.append(statement)

    engine = db_session.get_bind()
    event.listen(engine, "before_cursor_execute", record)
    try:
        found = benchmark_anchor_version(db_session, head_id)
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert len(statements) == 1
    assert found.id == anchor_id


def test_anchor_walk_fails_closed_on_broken_or_cyclic_lineage(db_session):
    first = _version(db_session, status="draft")
    second = _version(db_session, parent=first)
    first.parent_version_id = second.id
    unhashed = _version(db_session, actor=ADMIN.subject, semantic_hash=None)
    orphan = _version(db_session, parent=_version(db_session, parent=unhashed))
    db_session.commit()

    for version_id in (second.id, orphan.id, uuid4()):
        with pytest.raises(LookupError, match="benchmark_anchor_missing"):
            benchmark_anchor_version(db_session, version_id)

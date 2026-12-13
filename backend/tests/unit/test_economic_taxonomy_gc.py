from __future__ import annotations

import dataclasses
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.infra.db.models.social_analysis import (
    EconomicSocialAssociation,
    EconomicSocialAssociationRevision,
    EconomicSocialDecisionRevision,
)
from app.models.economic_taxonomy import (
    ECONOMIC_TAXONOMY_TABLES,
    EconomicTheme,
    TaxonomyVersion,
)
from app.models.economic_taxonomy_runtime import (
    ECONOMIC_TAXONOMY_RUNTIME_TABLES,
    ClaimReviewArtifact,
    ClassificationAttempt,
    EvidencePacket,
    ExtractionArtifact,
    GenerationInputManifest,
    ImmutableRuntimePayload,
    InterpretationSelection,
    InterpretationSet,
    MetricsRevision,
    ProcessingRequest,
    ProjectionCheckpoint,
    ReaderCapabilityManifest,
    ReaderSnapshotBundle,
    ReaderSnapshotEntry,
    ReaderSnapshotPointer,
    ServingGeneration,
    ServingGenerationEvent,
    SourceFamily,
    SourceLineage,
    TaxonomyAuthority,
    TaxonomyProjectionDeliveryAttempt,
    TaxonomyProjectionDeliveryEvent,
    TaxonomyProjectionEvent,
    ThemeMetric,
)
from app.models.stock_universe import StockUniverse
from app.services.economic_taxonomy_gc import EconomicGcReport, prune_economic_storage
from app.services.economic_taxonomy_publication_compatibility import (
    live_ancestor_generation_id,
)

NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)
ACTOR = "test:gc"

# The oldest superseded generation and serving g3's grandparent g1 (outside
# keep=2), abandoned a1 and its abandoned child, and one never-referenced
# interpretation set with its manifest.
EXPECTED_DELETES = {
    "economic_taxonomy_projection_delivery_events": 1,
    "economic_taxonomy_projection_delivery_attempts": 1,
    "economic_taxonomy_projection_events": 1,
    "economic_serving_generation_events": 10,
    "economic_serving_generations": 4,
    "economic_reader_snapshot_entries": 4,
    "economic_reader_snapshot_bundles": 4,
    "economic_theme_metrics": 4,
    "economic_metrics_revisions": 4,
    "economic_interpretation_selections": 5,
    "economic_interpretation_sets": 5,
    "economic_generation_input_manifests": 5,
}
GC_MODELS = (
    TaxonomyProjectionDeliveryEvent,
    TaxonomyProjectionDeliveryAttempt,
    TaxonomyProjectionEvent,
    ServingGenerationEvent,
    ServingGeneration,
    ReaderSnapshotEntry,
    ReaderSnapshotBundle,
    ThemeMetric,
    MetricsRevision,
    InterpretationSelection,
    InterpretationSet,
    GenerationInputManifest,
)


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine,
        tables=[
            *ECONOMIC_TAXONOMY_TABLES,
            *ECONOMIC_TAXONOMY_RUNTIME_TABLES,
            StockUniverse.__table__,
            EconomicSocialAssociation.__table__,
            EconomicSocialDecisionRevision.__table__,
            EconomicSocialAssociationRevision.__table__,
        ],
    )
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def world(db):
    taxonomy = TaxonomyVersion(
        status="sealed",
        semantic_hash="taxonomy",
        artifact_integrity_hash="taxonomy",
        created_by=ACTOR,
        reason="gc",
        sealed_at=NOW,
    )
    family = SourceFamily(
        provider="x", canonical_source_key="x:post:1", canonical_item_id="1"
    )
    capability = ReaderCapabilityManifest(
        backend_contract=1,
        frontend_contract=1,
        migration_version="0082",
        consumer_test_hash="gc",
        verified_by=ACTOR,
    )
    theme = EconomicTheme(created_by=ACTOR)
    security = StockUniverse(symbol="MU", name="MU", market="US")
    db.add_all([taxonomy, family, capability, theme, security])
    db.flush()
    lineage = SourceLineage(source_family_id=family.id)
    db.add(lineage)
    db.flush()
    packet = EvidencePacket(
        source_lineage_id=lineage.id,
        packet_hash="packet",
        evidence_content_fingerprint="content",
        capture_route="legacy",
        captured_at=NOW,
        original_text_ref="sha256:original",
        attachment_hashes=[],
        extracted_text_hashes=[],
        grounding_snapshot={},
        preparation_version="prep-v1",
        source_metadata={},
        available_at=NOW,
        precedence_state="effective",
    )
    db.add(packet)
    db.flush()
    request = ProcessingRequest(
        source_lineage_id=lineage.id,
        evidence_packet_id=packet.id,
        policy_bundle_version="policy-v1",
    )
    extraction = ExtractionArtifact(
        evidence_packet_id=packet.id,
        extraction_policy_version="extract-v1",
        result_status="accepted_candidates",
        result_payload={},
        provider_response_hash="extract",
    )
    db.add_all([request, extraction])
    db.flush()
    review = ClaimReviewArtifact(
        extraction_artifact_id=extraction.id,
        claim_review_policy_version="review-v1",
        facet_catalog_semantic_hash="facets",
        result_status="accepted_candidates",
        result_payload={},
        provider_response_hash="review",
    )
    db.add(review)
    db.flush()
    attempt = ClassificationAttempt(
        processing_request_id=request.id,
        claim_review_artifact_id=review.id,
        input_taxonomy_version_id=taxonomy.id,
        resolver_policy_version="resolver-v1",
        naming_policy_version="naming-v1",
        derivation_policy_version="derive-v1",
        result_status="completed",
        result_payload={"assignments": []},
    )
    db.add(attempt)
    db.flush()
    return SimpleNamespace(
        db=db,
        taxonomy=taxonomy,
        capability=capability,
        theme=theme,
        security=security,
        lineage=lineage,
        packet=packet,
        attempt=attempt,
    )


def _seal(row):
    row.seal(semantic_hash=f"semantic:{row.id}", artifact_integrity_hash=f"a:{row.id}")


def _interpretation(w):
    manifest = GenerationInputManifest(
        status="unsealed",
        semantic_invalidation_revision=0,
        committed_revision_tuples=[],
        selections=[],
        created_by=ACTOR,
    )
    w.db.add(manifest)
    w.db.flush()
    _seal(manifest)
    interpretation = InterpretationSet(
        status="unsealed", generation_input_manifest_id=manifest.id, created_by=ACTOR
    )
    w.db.add(interpretation)
    w.db.flush()
    w.db.add(
        InterpretationSelection(
            interpretation_set_id=interpretation.id,
            source_lineage_id=w.lineage.id,
            evidence_packet_id=w.packet.id,
            selected_classification_attempt_id=w.attempt.id,
            pinned_evidence_revision_ordinal=w.packet.evidence_revision_ordinal,
        )
    )
    w.db.flush()
    _seal(interpretation)
    w.db.flush()
    return manifest, interpretation


def _metrics(w, manifest, interpretation):
    metrics = MetricsRevision(
        status="unsealed",
        interpretation_set_id=interpretation.id,
        generation_input_manifest_id=manifest.id if manifest else None,
        formula_version="metrics-v1",
        as_of=NOW,
        created_by=ACTOR,
    )
    w.db.add(metrics)
    w.db.flush()
    w.db.add(
        ThemeMetric(
            metrics_revision_id=metrics.id,
            economic_theme_id=w.theme.id,
            ranking_view="narrative_attention",
            available=True,
            components={},
        )
    )
    w.db.flush()
    _seal(metrics)
    w.db.flush()
    return metrics


def _generation(w, *events, parent=None, at=NOW, mode=None):
    manifest, interpretation = _interpretation(w)
    metrics = _metrics(w, manifest, interpretation)
    bundle = ReaderSnapshotBundle(
        status="unsealed",
        generation_input_manifest_id=manifest.id,
        payload={},
        created_by=ACTOR,
    )
    w.db.add(bundle)
    w.db.flush()
    w.db.add(
        ReaderSnapshotEntry(
            reader_snapshot_bundle_id=bundle.id,
            snapshot_kind="theme",
            resource_key="memory",
            payload={},
            payload_hash="entry",
        )
    )
    w.db.flush()
    _seal(bundle)
    w.db.flush()
    generation = ServingGeneration(
        expected_parent_generation_id=parent.id if parent else None,
        taxonomy_version_id=w.taxonomy.id,
        interpretation_set_id=interpretation.id,
        metrics_revision_id=metrics.id,
        generation_input_manifest_id=manifest.id,
        reader_snapshot_bundle_id=bundle.id,
        reader_capability_manifest_id=w.capability.id,
        semantic_hash="generation",
        artifact_integrity_hash="generation",
        created_by=ACTOR,
    )
    w.db.add(generation)
    w.db.flush()
    w.db.add_all(
        ServingGenerationEvent(
            serving_generation_id=generation.id,
            sequence_number=number,
            event_type=kind,
            actor=ACTOR,
            details={"target_mode": mode} if kind == "prepared" and mode else {},
            created_at=at,
        )
        for number, kind in enumerate(events, start=1)
    )
    w.db.flush()
    return generation


def _projection(w, generation):
    projection = TaxonomyProjectionEvent(
        serving_generation_id=generation.id,
        source_lineage=f"post:{generation.id}",
        projection_revision=1,
        projection_kind="legacy_theme",
        projection_version=1,
        target_representation="legacy",
        payload={},
        payload_hash="projection",
        origin_representation="economic",
        staged_epoch=1,
    )
    w.db.add(projection)
    w.db.flush()
    attempt = TaxonomyProjectionDeliveryAttempt(
        projection_event_id=projection.id,
        attempt_number=1,
        claimed_epoch=1,
        lease_token=uuid4(),
        lease_owner="worker",
        lease_expires_at=NOW,
    )
    w.db.add(attempt)
    w.db.flush()
    w.db.add(
        TaxonomyProjectionDeliveryEvent(
            delivery_attempt_id=attempt.id, outcome="success", details={}
        )
    )
    w.db.flush()
    return projection


@pytest.fixture
def history(world):
    w = world
    hour = timedelta(hours=1)
    retired = ("prepared", "published", "superseded")
    _generation(w, *retired, at=NOW)
    g1 = _generation(w, *retired, at=NOW + hour)
    g2 = _generation(w, *retired, parent=g1, at=NOW + 2 * hour)
    s2 = _generation(w, *retired, at=NOW + 3 * hour)
    g3 = _generation(w, "prepared", "published", parent=g2, at=NOW + 4 * hour)
    a1 = _generation(w, "prepared", "abandoned", parent=g3)
    _projection(w, a1)
    _generation(w, "prepared", "abandoned", parent=a1)
    pending = _generation(w, "prepared", parent=g3)
    checkpointed = _generation(w, "prepared", "abandoned", parent=g3)
    social = _generation(w, "prepared", "abandoned", parent=g3)
    association = EconomicSocialAssociation(
        economic_theme_id=w.theme.id, security_id=w.security.id
    )
    w.db.add(association)
    w.db.flush()
    w.db.add_all(
        [
            ProjectionCheckpoint(
                target_representation="legacy",
                source_lineage="post:checkpointed",
                projection_kind="legacy_theme",
                last_applied_revision=1,
                projection_event_id=_projection(w, checkpointed).id,
                origin_representation="economic",
                payload={},
            ),
            EconomicSocialAssociationRevision(
                association_id=association.id,
                revision_number=1,
                state="proposed",
                live=False,
                admission_state="review_only",
                mirror_state="not_required",
                projection_event_id=_projection(w, social).id,
                reconciliation_hash="social",
            ),
            TaxonomyAuthority(
                id=1,
                mode="economic",
                processing_taxonomy_version_id=w.taxonomy.id,
                serving_generation_id=g3.id,
                authority_epoch=2,
                cutover_catch_up_cursor=[],
            ),
            ReaderSnapshotPointer(
                reader_key="economic_themes",
                serving_generation_id=g3.id,
                reader_snapshot_bundle_id=g3.reader_snapshot_bundle_id,
                authority_epoch=2,
            ),
        ]
    )
    _orphan_manifest, orphan_set = _interpretation(w)
    _loose_manifest, loose_set = _interpretation(w)
    _metrics(w, None, loose_set)
    w.db.commit()
    return SimpleNamespace(
        db=w.db,
        kept={g2.id, s2.id, g3.id, pending.id, checkpointed.id, social.id},
        referenced_projection_generations={checkpointed.id, social.id},
        orphan_set=orphan_set.id,
        loose_set=loose_set.id,
        serving=g3,
    )


def _row_counts(db):
    return {
        model.__tablename__: db.scalar(select(func.count()).select_from(model))
        for model in GC_MODELS
    }


def test_dry_run_counts_rows_without_deleting(history):
    before = _row_counts(history.db)

    report = prune_economic_storage(history.db, keep_published_generations=2)

    assert report == EconomicGcReport(
        dry_run=True, deleted=EXPECTED_DELETES, detached_parent_links=1
    )
    assert _row_counts(history.db) == before


def test_apply_prunes_unreachable_rows_and_second_run_is_noop(history):
    db = history.db

    report = prune_economic_storage(
        db, keep_published_generations=2, dry_run=False
    )
    db.commit()

    assert report.deleted == EXPECTED_DELETES
    assert set(db.scalars(select(ServingGeneration.id))) == history.kept
    assert (
        set(db.scalars(select(TaxonomyProjectionEvent.serving_generation_id)))
        == history.referenced_projection_generations
    )
    sets = set(db.scalars(select(InterpretationSet.id)))
    assert history.loose_set in sets
    assert history.orphan_set not in sets
    again = prune_economic_storage(db, keep_published_generations=2, dry_run=False)
    assert set(again.deleted.values()) == {0}


def test_orphans_only_keeps_every_generation(history):
    report = prune_economic_storage(
        history.db, include_superseded=False, dry_run=False
    )

    assert {table: rows for table, rows in report.deleted.items() if rows} == {
        "economic_interpretation_selections": 1,
        "economic_interpretation_sets": 1,
        "economic_generation_input_manifests": 1,
    }
    pruned = {table for table, rows in report.deleted.items() if rows}
    assert pruned == set(_prune_script().ORPHAN_VACUUM_TABLES)


def _prune_script():
    path = Path(__file__).parents[2] / "scripts" / "prune_economic_storage.py"
    spec = importlib.util.spec_from_file_location("prune_economic_storage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prune_script_rejects_negative_keep_published(capsys):
    with pytest.raises(SystemExit) as exc:
        _prune_script().main(["--keep-published", "-1"])
    assert exc.value.code == 2
    assert "must be >= 0" in capsys.readouterr().err


@pytest.mark.parametrize("orphans_only", [True, False])
def test_prune_script_vacuums_only_pruned_tables(monkeypatch, orphans_only):
    script = _prune_script()
    vacuumed = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            pass

    class FakeConnection(FakeSession):
        def execute(self, statement):
            vacuumed.append(str(statement).removeprefix("VACUUM FULL ANALYZE "))

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(
        script, "catch_up", lambda *_a, **_k: {"captured": 0, "unavailable": [], "remaining": 0}
    )
    monkeypatch.setattr(
        script,
        "prune_economic_storage",
        lambda *_a, **_k: EconomicGcReport(
            dry_run=False, deleted={}, detached_parent_links=0
        ),
    )
    monkeypatch.setattr(
        script,
        "engine",
        SimpleNamespace(
            execution_options=lambda **_k: SimpleNamespace(connect=FakeConnection)
        ),
    )
    argv = ["--apply", "--vacuum-full"] + (["--orphans-only"] if orphans_only else [])

    assert script.main(argv) == 0
    expected = script.ORPHAN_VACUUM_TABLES if orphans_only else script.VACUUM_TABLES
    assert tuple(vacuumed) == expected


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--apply"], ["catch_up", "catch_up", "record_gaps", "prune"]),
        ([], ["prune"]),
        (["--apply", "--orphans-only"], ["prune"]),
    ],
)
def test_prune_script_captures_history_before_deleting_generations(
    monkeypatch, argv, expected
):
    # A generation pruned before capture loses its history for good.
    script = _prune_script()
    calls = []
    captured = iter([3, 0])

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            pass

    def fake_catch_up(*_a, **_k):
        calls.append("catch_up")
        return {"captured": next(captured), "unavailable": [], "remaining": 0}

    def fake_prune(*_a, **_k):
        calls.append("prune")
        return EconomicGcReport(dry_run=False, deleted={}, detached_parent_links=0)

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(script, "catch_up", fake_catch_up)
    monkeypatch.setattr(script, "record_gaps", lambda *_a: calls.append("record_gaps"))
    monkeypatch.setattr(script, "prune_economic_storage", fake_prune)

    assert script.main(argv) == 0
    assert calls == expected


@pytest.mark.parametrize(
    "error",
    [
        LookupError("generation_not_published:g"),
        OperationalError("INSERT", {}, Exception("connection lost")),
    ],
)
def test_prune_script_refuses_to_prune_when_a_gap_cannot_be_recorded(
    monkeypatch, capsys, error
):
    script = _prune_script()
    monkeypatch.setattr(
        script,
        "catch_up",
        lambda *_a, **_k: {
            "captured": 0,
            "unavailable": [{"generation_id": "g", "reason": "reader_snapshot_entry_hash_mismatch"}],
            "remaining": 1,
        },
    )

    def fail(*_a):
        raise error

    monkeypatch.setattr(script, "record_gaps", fail)
    monkeypatch.setattr(
        script, "prune_economic_storage", lambda *_a, **_k: pytest.fail("pruned")
    )

    assert script.main(["--apply"]) == 1
    assert "refusing to prune" in capsys.readouterr().err


def test_prune_script_refuses_to_prune_past_a_failed_capture(monkeypatch, capsys):
    # A transient failure is not an unverifiable bundle: that history is
    # still recoverable, so pruning its generation would lose it.
    script = _prune_script()
    passes = iter([
        {"captured": 4, "unavailable": [], "remaining": 1},
        {
            "captured": 0,
            "unavailable": [{"generation_id": "g", "reason": "capture_failed:OperationalError"}],
            "remaining": 1,
        },
    ])
    monkeypatch.setattr(script, "catch_up", lambda *_a, **_k: next(passes))
    monkeypatch.setattr(
        script, "prune_economic_storage", lambda *_a, **_k: pytest.fail("pruned")
    )

    assert script.main(["--apply"]) == 1
    assert "capture_failed" in capsys.readouterr().err


def test_prune_script_reports_every_catch_up_pass(monkeypatch, capsys):
    script = _prune_script()
    passes = iter([
        {"captured": 4, "unavailable": [], "remaining": 0},
        {"captured": 0, "unavailable": [], "remaining": 0},
    ])

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            pass

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(script, "catch_up", lambda *_a, **_k: next(passes))
    monkeypatch.setattr(
        script,
        "prune_economic_storage",
        lambda *_a, **_k: EconomicGcReport(dry_run=False, deleted={}, detached_parent_links=0),
    )

    assert script.main(["--apply"]) == 0
    assert json.loads(capsys.readouterr().out)["history"]["captured"] == 4


def test_prune_script_keeps_catching_up_after_a_concurrent_capture(monkeypatch, capsys):
    # Another catch-up took the first batch; ten generations remain behind it.
    script = _prune_script()
    calls = []
    passes = iter([
        {"captured": 0, "already_captured": 500, "unavailable": [], "remaining": 10},
        {"captured": 10, "already_captured": 0, "unavailable": [], "remaining": 0},
        {"captured": 0, "already_captured": 0, "unavailable": [], "remaining": 0},
    ])

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            pass

    def fake_catch_up(*_a, **_k):
        calls.append("catch_up")
        return next(passes)

    def fake_prune(*_a, **_k):
        calls.append("prune")
        return EconomicGcReport(dry_run=False, deleted={}, detached_parent_links=0)

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(script, "catch_up", fake_catch_up)
    monkeypatch.setattr(script, "prune_economic_storage", fake_prune)

    assert script.main(["--apply"]) == 0
    assert calls == ["catch_up", "catch_up", "catch_up", "prune"]
    assert json.loads(capsys.readouterr().out)["history"]["captured"] == 10


def test_orm_deletes_stay_rejected_after_gc(history):
    db = history.db
    prune_economic_storage(db, keep_published_generations=2, dry_run=False)
    db.commit()

    db.delete(history.serving)
    with pytest.raises(ImmutableRuntimePayload, match="runtime_payload_immutable"):
        db.flush()


def _chain(w, modes=(None,) * 8):
    """Publish one generation per mode, each the parent of the next; the last serves."""
    chain = []
    for hour, mode in enumerate(modes):
        retired = ("superseded",) if hour < len(modes) - 1 else ()
        chain.append(
            _generation(
                w,
                "prepared",
                "published",
                *retired,
                parent=chain[-1] if chain else None,
                at=NOW + timedelta(hours=hour),
                mode=mode,
            )
        )
    w.db.add(
        TaxonomyAuthority(
            id=1,
            mode="economic",
            processing_taxonomy_version_id=w.taxonomy.id,
            serving_generation_id=chain[-1].id,
            authority_epoch=len(modes),
            cutover_catch_up_cursor=[],
        )
    )
    w.db.flush()
    return [generation.id for generation in chain]


def _parents(db):
    return dict(
        db.execute(
            select(ServingGeneration.id, ServingGeneration.expected_parent_generation_id)
        ).all()
    )


def _prune(db, *, dry_run=False):
    report = prune_economic_storage(db, keep_published_generations=3, dry_run=dry_run)
    db.commit()
    return report


def test_kept_generations_detach_only_from_pruned_parents(world):
    g = _chain(world)

    report = _prune(world.db)

    assert report.deleted["economic_serving_generations"] == 5
    assert report.detached_parent_links == 1
    assert _parents(world.db) == {g[5]: None, g[6]: g[5], g[7]: g[6]}


def test_dry_run_reports_what_apply_does_and_rerun_is_noop(world):
    g = _chain(world)
    world.db.commit()
    before = _parents(world.db)

    planned = _prune(world.db, dry_run=True)
    assert _parents(world.db) == before
    applied = _prune(world.db)
    again = _prune(world.db)

    assert planned == dataclasses.replace(applied, dry_run=True)
    assert applied.detached_parent_links == 1
    assert again.detached_parent_links == 0
    assert set(again.deleted.values()) == {0}
    assert set(_parents(world.db)) == {g[5], g[6], g[7]}


def test_in_flight_generation_keeps_its_parent(world):
    g = _chain(world)
    in_flight = _generation(world, "prepared", parent=SimpleNamespace(id=g[1])).id

    _prune(world.db)

    assert _parents(world.db) == {
        g[1]: None,
        in_flight: g[1],
        g[5]: None,
        g[6]: g[5],
        g[7]: g[6],
    }


def test_checkpointed_generation_stays_but_its_parent_goes(world):
    g = _chain(world)
    world.db.add(
        ProjectionCheckpoint(
            target_representation="legacy",
            source_lineage="post:checkpointed",
            projection_kind="legacy_theme",
            last_applied_revision=1,
            projection_event_id=_projection(world, SimpleNamespace(id=g[2])).id,
            origin_representation="economic",
            payload={},
        )
    )

    _prune(world.db)

    assert _parents(world.db) == {g[2]: None, g[5]: None, g[6]: g[5], g[7]: g[6]}


def test_shadow_generations_keep_their_live_ancestor(world):
    g = _chain(world, modes=("economic",) * 5 + ("shadow",) * 3)
    world.db.commit()
    assert live_ancestor_generation_id(world.db, g[7]) == g[4]

    _prune(world.db)

    assert _parents(world.db) == {g[4]: None, g[5]: g[4], g[6]: g[5], g[7]: g[6]}
    assert live_ancestor_generation_id(world.db, g[7]) == g[4]

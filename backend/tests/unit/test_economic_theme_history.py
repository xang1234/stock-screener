"""Point-in-time Economic Theme history captured from verified published bundles."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import event, func, select, update

from app.api.v1 import economic_themes
from app.database import SessionLocal, get_db
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import EconomicTheme
from app.models.economic_taxonomy_runtime import (
    GenerationInputManifest,
    InterpretationSet,
    MetricsRevision,
    ReaderCapabilityManifest,
    ReaderSnapshotBundle,
    ReaderSnapshotEntry,
    ServingGeneration,
    ServingGenerationEvent,
    TaxonomyAuthority,
    ThemeMetric,
)
from app.models.theme_history import (
    EconomicThemeHistoryGap,
    EconomicThemeHistoryGeneration,
    EconomicThemeHistoryObservation,
)
from app.services import theme_history
from app.services.economic_taxonomy_gc import prune_economic_storage
from app.services.economic_theme_metrics_service import (
    EconomicThemeMetricsService,
    MetricValue,
)
from app.services.theme_history import (
    ThemeHistoryNotFound,
    capture_generation,
    catch_up,
    gap_manifest,
    read_history,
    record_gaps,
)
from app.services.theme_research import RANKING_VIEWS
from app.utils.file_hashing import canonical_json_sha256
from tests.unit.test_economic_taxonomy_gc import _prune_script

ACTOR = "test:history"
T0 = datetime(2026, 11, 2, 21, 0, tzinfo=timezone.utc)
MEMORY = str(uuid4())
STORAGE = str(uuid4())
DUPLICATE = str(uuid4())


def _scaffold(db):
    repo = EconomicTaxonomyRepository(db)
    taxonomy = repo.seal_draft(repo.create_draft(actor=ACTOR, reason="history").id)
    manifest = GenerationInputManifest(
        status="unsealed",
        semantic_invalidation_revision=0,
        committed_revision_tuples=[],
        selections=[],
        created_by=ACTOR,
    )
    db.add(manifest)
    db.flush()
    manifest.seal(semantic_hash="manifest:history", artifact_integrity_hash="a")
    interpretation = InterpretationSet(
        status="unsealed", generation_input_manifest_id=manifest.id, created_by=ACTOR
    )
    capability = ReaderCapabilityManifest(
        backend_contract=1,
        frontend_contract=1,
        migration_version="0055",
        consumer_test_hash="history-tests",
        verified_by=ACTOR,
    )
    db.add_all([interpretation, capability])
    db.flush()
    interpretation.seal(semantic_hash="interpretation:history", artifact_integrity_hash="a")
    db.add(
        TaxonomyAuthority(
            id=1,
            mode="economic",
            processing_taxonomy_version_id=taxonomy.id,
            processing_head_revision=1,
            authority_epoch=1,
            writes_fenced=False,
            semantic_invalidation_revision=0,
            cutover_catch_up_cursor=[],
            rollback_state="ready",
        )
    )
    db.commit()
    return SimpleNamespace(
        taxonomy=taxonomy,
        manifest=manifest,
        interpretation=interpretation,
        capability=capability,
        previous=None,
        count=0,
    )


def _member(security_id, symbol, market="US", kind="constituent", family="family-1"):
    return (security_id, symbol, market, kind, family)


def _theme(theme_id, name, members=(), **fields):
    return {
        "economic_theme_id": theme_id,
        "display_name": name,
        "lifecycle": "established",
        "metrics": {},
        "constituents": [
            {
                "exposure_id": f"{theme_id}:{index}",
                "security_id": security_id,
                "canonical_symbol": symbol,
                "market": market,
                "exposure_kind": kind,
                "exposure_strength": 0.5,
                "payload": {"source_family_id": family},
            }
            for index, (security_id, symbol, market, kind, family) in enumerate(members)
        ],
        "developments": [],
        "signals": [],
        "relationships": [],
        **fields,
    }


def _publish(
    db,
    scaffold,
    themes,
    *,
    published_at,
    raws=None,
    redirects=(),
    formula="metrics-v1",
    metrics_as_of=None,
    mode="economic",
    parent="previous",
):
    """Publish ``themes`` as one sealed, hash-verified generation."""

    scaffold.count += 1
    metrics_as_of = metrics_as_of or published_at - timedelta(hours=1)
    metrics = MetricsRevision(
        status="unsealed",
        interpretation_set_id=scaffold.interpretation.id,
        generation_input_manifest_id=scaffold.manifest.id,
        formula_version=formula,
        as_of=metrics_as_of,
        created_by=ACTOR,
    )
    db.add(metrics)
    theme_ids = list(dict.fromkeys(theme["economic_theme_id"] for theme in themes))
    for theme_id in theme_ids:
        if db.get(EconomicTheme, UUID(theme_id)) is None:
            db.add(EconomicTheme(id=UUID(theme_id), created_by=ACTOR))
    db.flush()
    for view in RANKING_VIEWS:
        values = (raws or {}).get(view, {})
        ranked = dict(
            zip(
                values,
                EconomicThemeMetricsService.rank(
                    [MetricValue("available", float(raw)) for raw in values.values()]
                ),
            )
        )
        for theme_id in theme_ids:
            value = ranked.get(theme_id)
            components = (
                {"availability": "available"}
                if value
                else {"availability": "unavailable", "reason": "no_selected_support"}
            )
            db.add(
                ThemeMetric(
                    metrics_revision_id=metrics.id,
                    economic_theme_id=UUID(theme_id),
                    ranking_view=view,
                    available=value is not None,
                    raw_value=float(values[theme_id]) if value else None,
                    percentile=value.percentile if value else None,
                    components=components,
                )
            )
            for theme in themes:
                if theme["economic_theme_id"] == theme_id:
                    theme["metrics"][view] = {
                        "availability": components["availability"],
                        "raw_value": float(values[theme_id]) if value else None,
                        "percentile": value.percentile if value else None,
                        "components": components,
                    }
    db.flush()
    metrics.seal(semantic_hash=f"metrics:{scaffold.count}", artifact_integrity_hash="a")
    base = {
        "taxonomy_version_id": str(scaffold.taxonomy.id),
        "interpretation_set_id": str(scaffold.interpretation.id),
        "generation_input_manifest_id": str(scaffold.manifest.id),
        "generation_input_manifest_hash": scaffold.manifest.semantic_hash,
        "metrics_revision_id": str(metrics.id),
    }
    catalog = {
        **base,
        "metrics_formula_version": formula,
        "metrics_as_of": metrics_as_of.isoformat(),
        "relationships": [],
        "mappings": [],
        "redirects": [
            {"source_theme_id": source, "target_theme_id": target, "reason": "merge"}
            for source, target in redirects
        ],
        "themes": themes,
    }
    entry_hash = canonical_json_sha256(catalog)
    bundle = ReaderSnapshotBundle(
        status="unsealed",
        generation_input_manifest_id=scaffold.manifest.id,
        payload={
            **base,
            "entries": [
                {
                    "snapshot_kind": "economic_themes",
                    "resource_key": "catalog",
                    "payload_hash": entry_hash,
                }
            ],
        },
        created_by=ACTOR,
    )
    db.add(bundle)
    db.flush()
    db.add(
        ReaderSnapshotEntry(
            reader_snapshot_bundle_id=bundle.id,
            snapshot_kind="economic_themes",
            resource_key="catalog",
            payload=catalog,
            payload_hash=entry_hash,
        )
    )
    db.flush()
    bundle.seal(semantic_hash=f"bundle:{scaffold.count}", artifact_integrity_hash="a")
    previous = scaffold.previous
    generation = ServingGeneration(
        expected_parent_generation_id=previous if parent == "previous" else parent,
        taxonomy_version_id=scaffold.taxonomy.id,
        interpretation_set_id=scaffold.interpretation.id,
        metrics_revision_id=metrics.id,
        generation_input_manifest_id=scaffold.manifest.id,
        reader_snapshot_bundle_id=bundle.id,
        reader_capability_manifest_id=scaffold.capability.id,
        semantic_hash=f"generation:{scaffold.count}",
        artifact_integrity_hash="a",
        created_by=ACTOR,
    )
    db.add(generation)
    db.flush()
    db.add_all(
        [
            ServingGenerationEvent(
                serving_generation_id=generation.id,
                sequence_number=1,
                event_type="prepared",
                actor=ACTOR,
                details={"target_mode": mode},
                created_at=published_at - timedelta(minutes=1),
            ),
            ServingGenerationEvent(
                serving_generation_id=generation.id,
                sequence_number=2,
                event_type="published",
                actor=ACTOR,
                details={"mode": mode},
                created_at=published_at,
            ),
        ]
    )
    if previous is not None:
        db.add(
            ServingGenerationEvent(
                serving_generation_id=previous,
                sequence_number=3,
                event_type="superseded",
                actor=ACTOR,
                details={"by_generation_id": str(generation.id)},
                created_at=published_at,
            )
        )
    db.get(TaxonomyAuthority, 1).serving_generation_id = generation.id
    db.commit()
    scaffold.previous = generation.id
    return generation.id


def _symbols(entry):
    return [
        sorted(member["canonical_symbol"] for member in row["members"])
        for row in entry["observations"]
    ]


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


def test_capture_records_membership_kinds_ranks_and_sources(db_session, scaffold):
    other = str(uuid4())
    generation_id = _publish(
        db_session,
        scaffold,
        [
            _theme(
                MEMORY,
                "AI Memory",
                [
                    _member(1, "MU", kind="constituent", family="family-a"),
                    _member(1, "MU", kind="supplier", family="family-b"),
                    _member(2, "0700.HK", market="HK", kind="customer"),
                    _member(None, None, kind="constituent"),
                ],
                relationships=[
                    {
                        "id": "rel-1",
                        "source_theme_id": MEMORY,
                        "target_theme_id": other,
                        "kind": "equivalent",
                        "direction": "symmetric",
                        "discriminator": "storage-memory",
                    }
                ],
                developments=[{"observation_id": 17, "citations": []}],
                signals=[{"signal_id": "signal-9"}],
            ),
            _theme(other, "Data Storage", [_member(3, "STX")]),
        ],
        published_at=T0,
        raws={"narrative_attention": {MEMORY: 1.0, other: 2.0}},
    )

    assert catch_up(SessionLocal, limit=10)["captured"] == 1

    header = db_session.get(EconomicThemeHistoryGeneration, generation_id)
    row = db_session.get(EconomicThemeHistoryObservation, (generation_id, UUID(MEMORY)))
    assert header.published_at.replace(tzinfo=timezone.utc) == T0
    assert header.authority_mode == "economic"
    assert header.manifest_hash == "manifest:history"
    assert header.metrics_formula_version == "metrics-v1"
    assert header.ranking_cohorts["narrative_attention"]["size"] == 2
    assert header.theme_count == 2
    assert row.members == [
        {
            "security_id": 1,
            "canonical_symbol": "MU",
            "market": "US",
            "exposure_kinds": ["constituent", "supplier"],
        },
        {
            "security_id": 2,
            "canonical_symbol": "0700.HK",
            "market": "HK",
            "exposure_kinds": ["customer"],
        },
    ]
    assert row.unresolved_exposure_count == 1
    assert row.rankings["narrative_attention"]["rank"] == 2
    assert row.rankings["narrative_attention"]["tied_count"] == 1
    assert row.rankings["narrative_attention"]["percentile"] == 0.0
    assert row.rankings["technical_attention"]["eligible"] is False
    assert row.source_refs == {
        "source_family_ids": ["family-1", "family-a", "family-b"],
        "development_observation_ids": [17],
        "signal_ids": ["signal-9"],
    }
    assert [(rel["relationship_id"], rel["role"]) for rel in row.relationships] == [
        ("rel-1", "source")
    ]


def test_query_between_releases_omits_members_published_later(db_session, scaffold):
    first = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0,
    )
    second = _publish(
        db_session,
        scaffold,
        [_theme(MEMORY, "AI Memory", [_member(1, "MU"), _member(4, "NVDA")])],
        published_at=T0 + timedelta(days=2),
    )
    catch_up(SessionLocal, limit=10)

    between = read_history(
        db_session, UUID(MEMORY), as_of=T0 + timedelta(days=1), days=30
    )
    after = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=3), days=30)

    assert [row["generation_id"] for row in between["generations"]] == [str(first)]
    assert _symbols(between["generations"][0]) == [["MU"]]
    assert "NVDA" not in str(between)
    assert [row["generation_id"] for row in after["generations"]] == [
        str(first),
        str(second),
    ]
    assert after["generations"][0]["available_until"] == (
        T0 + timedelta(days=2)
    ).isoformat()
    assert _symbols(after["generations"][1]) == [["MU", "NVDA"]]


def test_visibility_follows_release_time_not_metric_date(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    late = _publish(
        db_session,
        scaffold,
        [_theme(MEMORY, "AI Memory", [_member(4, "NVDA")])],
        published_at=T0 + timedelta(days=5),
        metrics_as_of=T0 + timedelta(days=1),
    )
    catch_up(SessionLocal, limit=10)

    before_release = read_history(
        db_session, UUID(MEMORY), as_of=T0 + timedelta(days=3), days=30
    )
    released = read_history(
        db_session, UUID(MEMORY), as_of=T0 + timedelta(days=6), days=30
    )

    assert str(late) not in str(before_release)
    assert released["generations"][-1]["metrics_as_of"] == (
        T0 + timedelta(days=1)
    ).isoformat()


def test_catch_up_rerun_changes_nothing(db_session, scaffold):
    for day in range(3):
        _publish(
            db_session,
            scaffold,
            [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
            published_at=T0 + timedelta(days=day),
        )

    first = catch_up(SessionLocal, limit=10)
    snapshot = sorted(
        (str(row.generation_id), row.members, row.rankings)
        for row in db_session.scalars(select(EconomicThemeHistoryObservation))
    )
    second = catch_up(SessionLocal, limit=10)

    assert first["captured"] == 3
    assert second == {"captured": 0, "already_captured": 0, "unavailable": [], "remaining": 0}
    db_session.expire_all()
    assert snapshot == sorted(
        (str(row.generation_id), row.members, row.rankings)
        for row in db_session.scalars(select(EconomicThemeHistoryObservation))
    )


def test_capture_of_a_captured_generation_converges(db_session, scaffold):
    generation_id = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0
    )

    first = capture_generation(SessionLocal, generation_id, source="publication")
    again = capture_generation(SessionLocal, generation_id, source="catch_up")

    assert first["status"] == "captured"
    assert again["status"] == "already_captured"
    assert db_session.scalar(
        select(EconomicThemeHistoryGeneration.capture_source)
    ) == "publication"


def test_interrupted_catch_up_resumes_without_duplicates(db_session, scaffold, monkeypatch):
    ids = [
        _publish(
            db_session,
            scaffold,
            [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
            published_at=T0 + timedelta(days=day),
        )
        for day in range(3)
    ]
    real = theme_history._observations
    calls = []

    def crash_on_second(*args):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError("worker killed")
        return real(*args)

    monkeypatch.setattr(theme_history, "_observations", crash_on_second)
    interrupted = catch_up(SessionLocal, limit=10)
    monkeypatch.setattr(theme_history, "_observations", real)
    captured_after_crash = set(
        db_session.scalars(select(EconomicThemeHistoryGeneration.generation_id))
    )

    resumed = catch_up(SessionLocal, limit=10)

    assert interrupted["unavailable"] == [
        {"generation_id": str(ids[1]), "reason": "capture_failed:RuntimeError"}
    ]
    assert captured_after_crash == {ids[0], ids[2]}
    assert resumed["captured"] == 1
    assert db_session.scalar(
        select(func.count()).select_from(EconomicThemeHistoryObservation)
    ) == 3


def test_catch_up_is_bounded_and_reports_remaining(db_session, scaffold):
    for day in range(3):
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )

    first = catch_up(SessionLocal, limit=2)
    second = catch_up(SessionLocal, limit=2)

    assert (first["captured"], first["remaining"]) == (2, 1)
    assert (second["captured"], second["remaining"]) == (1, 0)


def test_rollback_publication_is_captured_and_earlier_history_kept(db_session, scaffold):
    economic = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0,
    )
    catch_up(SessionLocal, limit=10)
    rollback = _publish(
        db_session,
        scaffold,
        [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0 + timedelta(days=1),
        mode="legacy",
    )
    catch_up(SessionLocal, limit=10)

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=2), days=30)

    assert [
        (row["generation_id"], row["authority_mode"]) for row in history["generations"]
    ] == [(str(economic), "economic"), (str(rollback), "legacy")]


def test_history_outlives_storage_gc_of_its_generation(db_session, scaffold):
    first = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0,
    )
    for day in (1, 2):
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
    catch_up(SessionLocal, limit=10)

    prune_economic_storage(db_session, keep_published_generations=1, dry_run=False)
    db_session.commit()
    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=3), days=30)

    assert db_session.get(ServingGeneration, first) is None
    assert history["generations"][0]["generation_id"] == str(first)
    assert _symbols(history["generations"][0]) == [["MU"]]
    assert history["gaps"] == [
        {
            "start": (T0 + timedelta(days=3) - timedelta(days=30)).isoformat(),
            "end": T0.isoformat(),
            "reason": "history_unavailable",
            "generation_id": None,
        }
    ]


def test_generation_pruned_before_capture_is_a_gap(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    catch_up(SessionLocal, limit=10)
    pruned, captured, newest = (
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
        for day in (1, 2, 3)
    )
    # The third is captured at publication; the second never is. GC keeps
    # the newest and its parent, so the second is gone before any catch-up.
    capture_generation(SessionLocal, captured, source="publication")
    prune_economic_storage(db_session, keep_published_generations=1, dry_run=False)
    db_session.commit()
    catch_up(SessionLocal, limit=10)

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=4), days=3)
    manifest = gap_manifest(db_session)

    assert db_session.get(ServingGeneration, pruned) is None
    assert [row["generation_id"] for row in history["generations"]][1:] == [
        str(captured),
        str(newest),
    ]
    assert history["gaps"] == [
        {
            "start": T0.isoformat(),
            "end": (T0 + timedelta(days=2)).isoformat(),
            "reason": "parent_generation_unavailable",
            "generation_id": str(pruned),
        }
    ]
    assert manifest["parent_gaps"] == [
        {
            "generation_id": str(captured),
            "published_at": (T0 + timedelta(days=2)).isoformat(),
            "missing_parent_generation_id": str(pruned),
            "reason": "parent_generation_unavailable",
        }
    ]


def test_abandoned_generation_is_never_history(db_session, scaffold):
    generation_id = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0
    )
    db_session.execute(
        update(ServingGenerationEvent)
        .where(
            ServingGenerationEvent.serving_generation_id == generation_id,
            ServingGenerationEvent.event_type == "published",
        )
        .values(event_type="abandoned")
    )
    db_session.commit()

    assert catch_up(SessionLocal, limit=10)["captured"] == 0
    assert gap_manifest(db_session)["uncaptured"] == []


def test_unverifiable_bundle_is_not_captured_and_is_reported(db_session, scaffold):
    generation_id = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0
    )
    db_session.execute(
        update(ReaderSnapshotEntry).values(payload_hash="tampered")
    )
    db_session.commit()

    result = catch_up(SessionLocal, limit=10)
    manifest = gap_manifest(db_session, verify=True)

    assert result["unavailable"] == [
        {
            "generation_id": str(generation_id),
            "reason": "reader_snapshot_entry_hash_mismatch",
        }
    ]
    assert manifest["uncaptured"] == [
        {
            "generation_id": str(generation_id),
            "published_at": T0.isoformat(),
            "reason": "reader_snapshot_entry_hash_mismatch",
        }
    ]
    assert db_session.scalar(
        select(func.count()).select_from(EconomicThemeHistoryGeneration)
    ) == 0


HASH_MISMATCH = "reader_snapshot_entry_hash_mismatch"


@pytest.fixture
def unverifiable_second(db_session, scaffold):
    ids = [
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
        for day in range(4)
    ]
    bundle_id = db_session.get(ServingGeneration, ids[1]).reader_snapshot_bundle_id
    db_session.execute(
        update(ReaderSnapshotEntry)
        .where(ReaderSnapshotEntry.reader_snapshot_bundle_id == bundle_id)
        .values(payload_hash="tampered")
    )
    db_session.commit()
    for generation_id in (ids[0], ids[2]):
        capture_generation(SessionLocal, generation_id, source="test")
    return ids


@pytest.fixture
def pruned_unverifiable(db_session, unverifiable_second):
    assert _prune_script().main(["--apply", "--keep-published", "1"]) == 0
    assert db_session.get(ServingGeneration, unverifiable_second[1]) is None
    return unverifiable_second


def test_unverifiable_generation_stays_a_gap_after_gc_prunes_it(db_session, pruned_unverifiable):
    first, unverifiable, _third, _fourth = pruned_unverifiable

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=4), days=4)

    assert history["generations"][0]["generation_id"] == str(first)
    assert history["generations"][0]["available_until"] == (T0 + timedelta(days=1)).isoformat()
    assert history["gaps"] == [
        {
            "start": (T0 + timedelta(days=1)).isoformat(),
            "end": (T0 + timedelta(days=2)).isoformat(),
            "reason": "generation_not_captured",
            "generation_id": str(unverifiable),
        }
    ]


@pytest.mark.parametrize("verify", [False, True])
def test_gap_manifest_keeps_the_reason_recorded_before_gc(db_session, pruned_unverifiable, verify):
    unverifiable = pruned_unverifiable[1]

    manifest = gap_manifest(db_session, verify=verify)

    assert manifest["uncaptured"] == [
        {
            "generation_id": str(unverifiable),
            "published_at": (T0 + timedelta(days=1)).isoformat(),
            "reason": HASH_MISMATCH,
        }
    ]
    assert manifest["parent_gaps"] == []


def test_gap_recorded_for_a_generation_captured_since_is_ignored(db_session, pruned_unverifiable):
    first, unverifiable = pruned_unverifiable[0], pruned_unverifiable[1]
    db_session.add(
        EconomicThemeHistoryGap(generation_id=first, published_at=T0, reason=HASH_MISMATCH)
    )
    db_session.commit()

    manifest = gap_manifest(db_session)

    assert [row["generation_id"] for row in manifest["uncaptured"]] == [str(unverifiable)]


def test_recorded_gap_whose_event_remains_is_reported_once(db_session, unverifiable_second):
    unverifiable, fourth = unverifiable_second[1], unverifiable_second[3]
    record_gaps(SessionLocal, [{"generation_id": str(unverifiable), "reason": HASH_MISMATCH}])

    history = read_history(
        db_session, UUID(MEMORY), as_of=T0 + timedelta(days=2, hours=12), days=2
    )
    manifest = gap_manifest(db_session, verify=True)

    assert [gap["generation_id"] for gap in history["gaps"]] == [str(unverifiable)]
    assert [(row["generation_id"], row["reason"]) for row in manifest["uncaptured"]] == [
        (str(unverifiable), HASH_MISMATCH),
        (str(fourth), "capture_pending"),
    ]


def test_recording_gaps_converges_and_skips_captured_generations(db_session, unverifiable_second):
    first, unverifiable = unverifiable_second[0], unverifiable_second[1]
    unavailable = catch_up(SessionLocal, limit=10)["unavailable"]
    unavailable.append({"generation_id": str(first), "reason": HASH_MISMATCH})

    record_gaps(SessionLocal, unavailable)
    record_gaps(SessionLocal, unavailable)

    assert db_session.scalars(select(EconomicThemeHistoryGap.generation_id)).all() == [
        unverifiable
    ]


def test_gap_without_a_published_event_is_refused(db_session, scaffold):
    with pytest.raises(LookupError, match="generation_not_published"):
        record_gaps(SessionLocal, [{"generation_id": str(uuid4()), "reason": HASH_MISMATCH}])


def test_merge_keeps_original_ids_and_follows_lineage(db_session, scaffold):
    first = _publish(
        db_session,
        scaffold,
        [
            _theme(MEMORY, "AI Memory", [_member(1, "MU")]),
            _theme(DUPLICATE, "HBM Duplicate", [_member(5, "SKH")]),
        ],
        published_at=T0,
    )
    second = _publish(
        db_session,
        scaffold,
        [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0 + timedelta(days=1),
        redirects=[(DUPLICATE, MEMORY)],
    )
    catch_up(SessionLocal, limit=10)

    by_source = read_history(
        db_session, UUID(DUPLICATE), as_of=T0 + timedelta(days=2), days=30
    )
    by_target = read_history(
        db_session, UUID(MEMORY), as_of=T0 + timedelta(days=2), days=30
    )
    before_merge = read_history(
        db_session, UUID(DUPLICATE), as_of=T0 + timedelta(hours=1), days=30
    )

    assert by_source == {**by_target, "requested_economic_theme_id": DUPLICATE}
    assert by_target["canonical_economic_theme_id"] == MEMORY
    first_entry, second_entry = by_target["generations"]
    assert first_entry["generation_id"] == str(first)
    assert sorted(
        (row["economic_theme_id"], row["members"][0]["canonical_symbol"])
        for row in first_entry["observations"]
    ) == sorted([(MEMORY, "MU"), (DUPLICATE, "SKH")])
    assert second_entry["generation_id"] == str(second)
    assert [row["economic_theme_id"] for row in second_entry["observations"]] == [MEMORY]
    # Before the merge was published, the duplicate is its own theme.
    assert before_merge["canonical_economic_theme_id"] == DUPLICATE
    assert [
        row["economic_theme_id"] for row in before_merge["generations"][0]["observations"]
    ] == [DUPLICATE]


def test_methodology_break_is_flagged(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=1),
    )
    _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=2),
        formula="metrics-v2",
    )
    catch_up(SessionLocal, limit=10)

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=3), days=30)

    assert [row["methodology_changed"] for row in history["generations"]] == [
        None,
        False,
        True,
    ]
    assert len(gap_manifest(db_session)["methodology_breaks"]) == 1


def test_absent_theme_in_a_generation_is_explicit(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    _publish(
        db_session, scaffold, [_theme(STORAGE, "Data Storage")],
        published_at=T0 + timedelta(days=1),
    )
    catch_up(SessionLocal, limit=10)

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=2), days=30)

    assert [row["status"] for row in history["generations"]] == ["observed", "absent"]
    assert history["generations"][1]["observations"] == []


def test_unknown_theme_and_theme_unknown_at_as_of_are_not_found(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    _publish(
        db_session, scaffold, [_theme(STORAGE, "Data Storage")],
        published_at=T0 + timedelta(days=1),
    )
    catch_up(SessionLocal, limit=10)

    with pytest.raises(ThemeHistoryNotFound):
        read_history(db_session, uuid4(), as_of=T0 + timedelta(days=2), days=30)
    # Data Storage exists later; at T0 + 1h nothing reveals it.
    with pytest.raises(ThemeHistoryNotFound):
        read_history(db_session, UUID(STORAGE), as_of=T0 + timedelta(hours=1), days=30)


def test_uncaptured_publication_inside_the_window_is_a_gap(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    catch_up(SessionLocal, limit=10)
    pending = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=1),
    )

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=2), days=3)

    assert history["generations"][0]["available_until"] == (
        T0 + timedelta(days=1)
    ).isoformat()
    assert history["gaps"][-1] == {
        "start": (T0 + timedelta(days=1)).isoformat(),
        "end": (T0 + timedelta(days=2)).isoformat(),
        "reason": "generation_not_captured",
        "generation_id": str(pending),
    }


def test_window_reads_use_a_fixed_number_of_queries(db_session, scaffold):
    def count_reads(theme_count):
        themes = [
            _theme(str(uuid4()), f"Theme {index}", [_member(index, f"S{index}")])
            for index in range(theme_count)
        ]
        themes[0]["economic_theme_id"] = MEMORY
        for day in range(2):
            _publish(
                db_session, scaffold, [dict(theme, metrics={}) for theme in themes],
                published_at=T0 + timedelta(days=day + theme_count),
            )
        catch_up(SessionLocal, limit=50)
        statements = []
        engine = db_session.get_bind()

        def record(*_args):
            statements.append(1)

        event.listen(engine, "before_cursor_execute", record)
        try:
            read_history(
                db_session, UUID(MEMORY), as_of=T0 + timedelta(days=500), days=366
            )
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(statements)

    assert count_reads(10) == count_reads(100)


@pytest.fixture
def client(db_session):
    app = FastAPI()
    app.include_router(economic_themes.router, prefix="/v1/economic-themes")
    app.dependency_overrides[get_db] = lambda: db_session
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_history_endpoint_bounds_window_and_reports_missing(client, db_session, scaffold):
    _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory", [_member(2, "0700.HK", "HK")])],
        published_at=T0,
    )
    catch_up(SessionLocal, limit=10)
    as_of = (T0 + timedelta(days=1)).isoformat()

    async with client:
        ok = await client.get(
            f"/v1/economic-themes/{MEMORY}/history",
            params={"as_of": as_of, "days": 7},
        )
        too_long = await client.get(
            f"/v1/economic-themes/{MEMORY}/history", params={"days": 367}
        )
        future = await client.get(
            f"/v1/economic-themes/{MEMORY}/history",
            params={"as_of": (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()},
        )
        missing = await client.get(f"/v1/economic-themes/{uuid4()}/history")

    assert ok.status_code == 200
    body = ok.json()
    assert body["history_contract_version"] == "economic-theme-history-v1"
    assert body["days"] == 7
    assert body["generations"][0]["observations"][0]["members"][0][
        "canonical_symbol"
    ] == "0700.HK"
    assert too_long.status_code == 422
    assert future.status_code == 422
    assert future.json()["detail"]["code"] == "as_of_in_future"
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "economic_theme_history_not_found"


@pytest.mark.asyncio
async def test_history_endpoint_pages_by_cursor_and_refuses_bad_pages(
    client, db_session, scaffold
):
    window, captured, *_ = rich_history(db_session, scaffold)
    url = f"/v1/economic-themes/{MEMORY}/history"
    params = {"as_of": window["as_of"].isoformat(), "days": window["days"]}
    boundary = (T0 + timedelta(days=2), captured[1])
    tampered = [
        theme_history._encode_cursor(*boundary, predecessor)
        for predecessor in (uuid4(), captured[2])  # unknown, and released after the boundary
    ]

    async with client:
        whole = (await client.get(url, params=params)).json()
        pages = [(await client.get(url, params={**params, "limit": 2})).json()]
        while pages[-1]["has_more"]:
            cursor = pages[-1]["next_cursor"]
            pages.append(
                (await client.get(url, params={**params, "limit": 2, "cursor": cursor})).json()
            )
        garbage = await client.get(url, params={**params, "cursor": "not-a-cursor"})
        cursor_past_window = await client.get(
            url,
            params={
                "as_of": (T0 + timedelta(days=2)).isoformat(),
                "cursor": pages[0]["next_cursor"],
            },
        )
        limits = [
            await client.get(url, params={**params, "limit": limit})
            for limit in (0, theme_history.MAX_GENERATIONS + 1)
        ]
        bad_predecessors = [
            await client.get(url, params={**params, "cursor": cursor}) for cursor in tampered
        ]

    assert len(pages) == 3
    assert_pages_join_to_one_read(pages, whole)
    for refused in (garbage, cursor_past_window, *bad_predecessors):
        assert refused.status_code == 422
        assert refused.json()["detail"]["code"] == "invalid_cursor"
    assert [response.status_code for response in limits] == [422, 422]


def _refresh(db_session):
    """Publish one generation through the real refresh job; returns (result, parent)."""
    from app.infra.db.repositories.economic_taxonomy_publication_repo import (
        EconomicTaxonomyPublicationRepository,
    )
    from app.services.economic_taxonomy_publication import (
        EconomicTaxonomyPublicationCoordinator,
    )
    from app.tasks.economic_taxonomy_tasks import EconomicTaxonomyTaskService

    from .test_economic_taxonomy_tasks import _Clock, _published_generation

    _coordinator, first_id, _capability = _published_generation(
        db_session, with_projection=False
    )
    published_at = db_session.scalar(
        select(ServingGenerationEvent.created_at).where(
            ServingGenerationEvent.serving_generation_id == first_id,
            ServingGenerationEvent.event_type == "published",
        )
    )
    clock = _Clock(published_at + timedelta(minutes=6))
    authority = db_session.get(TaxonomyAuthority, 1)
    EconomicTaxonomyPublicationRepository(db_session).append_source_revision(
        producer_kind="economic_taxonomy",
        logical_source_key="classification:history",
        revision_kind="classification_attempt",
        revision_number=1,
        content_hash="history",
        authority_epoch=authority.authority_epoch,
    )
    db_session.commit()
    factory = lambda: db_session.__class__(bind=db_session.get_bind())

    result = EconomicTaxonomyTaskService(
        SessionLocal,
        coordinator=EconomicTaxonomyPublicationCoordinator(factory, clock=clock),
        clock=clock,
    ).refresh()
    return result, first_id


def test_refresh_captures_the_generation_it_publishes(db_session):
    result, first_id = _refresh(db_session)

    assert result["status"] == "published"
    assert result["history"] == {
        "generation_id": result["generation_id"],
        "status": "captured",
        "theme_count": 0,
    }
    header = db_session.get(EconomicThemeHistoryGeneration, UUID(result["generation_id"]))
    assert header.capture_source == "publication"
    assert header.authority_mode == "economic"
    assert header.parent_generation_id == first_id


def test_gap_command_writes_manifest_and_rejects_bad_limit(db_session, scaffold, tmp_path, capsys):
    from app.scripts.theme_history import main

    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    output = tmp_path / "gaps.json"

    assert main(["gaps", "--output", str(output)]) == 0
    assert '"reason": "capture_pending"' in output.read_text()
    assert main(["catch-up", "--limit", "5"]) == 0
    assert '"captured": 1' in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["catch-up", "--limit", "0"])
    assert error.value.code == 2


def test_a_bundle_whose_rows_conflict_is_reported_not_mistaken_for_captured(
    db_session, scaffold
):
    twice = _theme(MEMORY, "AI Memory")
    broken = _publish(db_session, scaffold, [twice, dict(twice)], published_at=T0)
    later = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=1),
    )

    result = catch_up(SessionLocal, limit=10)

    assert result["unavailable"] == [
        {"generation_id": str(broken), "reason": "history_rows_conflict"}
    ]
    assert result["captured"] == 1
    assert db_session.get(EconomicThemeHistoryGeneration, broken) is None
    assert db_session.get(EconomicThemeHistoryGeneration, later) is not None


def test_capture_uses_a_fixed_number_of_statements(db_session, scaffold):
    def count_capture(theme_count):
        generation_id = _publish(
            db_session,
            scaffold,
            [
                _theme(str(uuid4()), f"Theme {index}", [_member(index, f"S{index}")])
                for index in range(theme_count)
            ],
            published_at=T0 + timedelta(days=theme_count),
        )
        statements = []
        engine = db_session.get_bind()

        def record(*_args):
            statements.append(1)

        event.listen(engine, "before_cursor_execute", record)
        try:
            assert capture_generation(SessionLocal, generation_id, source="catch_up")[
                "status"
            ] == "captured"
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(statements)

    assert count_capture(10) == count_capture(100)


def test_refresh_keeps_its_publication_when_capture_fails(db_session, monkeypatch, caplog):
    from sqlalchemy.exc import OperationalError

    from app.tasks import economic_taxonomy_tasks

    def lost_connection(*_a, **_k):
        raise OperationalError("INSERT", {}, Exception("connection reset"))

    monkeypatch.setattr(economic_taxonomy_tasks, "capture_generation", lost_connection)

    result, _ = _refresh(db_session)

    # Published and committed: the task must not fail or retry the refresh.
    assert result["status"] == "published"
    assert result["history"] == {"generation_id": result["generation_id"], "status": "failed"}
    assert "history capture failed" in caplog.text


def test_unverifiable_generations_do_not_block_newer_ones(db_session, scaffold):
    for day in range(2):
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
    db_session.execute(update(ReaderSnapshotEntry).values(payload_hash="tampered"))
    db_session.commit()
    good = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory", [_member(1, "MU")])],
        published_at=T0 + timedelta(days=5),
    )

    result = catch_up(SessionLocal, limit=2)

    assert result["captured"] == 1
    assert len(result["unavailable"]) == 2
    assert db_session.get(EconomicThemeHistoryGeneration, good) is not None


def test_a_generation_that_fails_to_capture_does_not_block_newer_ones(
    db_session, scaffold, monkeypatch
):
    ids = [
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
        for day in range(2)
    ]
    real = theme_history._observations

    def broken_first(list_view, generation_id, research):
        if generation_id == ids[0]:
            raise ValueError("malformed bundle field")
        return real(list_view, generation_id, research)

    monkeypatch.setattr(theme_history, "_observations", broken_first)

    result = catch_up(SessionLocal, limit=10)

    assert result["captured"] == 1
    assert result["unavailable"] == [
        {"generation_id": str(ids[0]), "reason": "capture_failed:ValueError"}
    ]
    assert db_session.get(EconomicThemeHistoryGeneration, ids[1]) is not None


def test_as_of_before_any_history_is_not_found(db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    catch_up(SessionLocal, limit=10)

    with pytest.raises(ThemeHistoryNotFound):
        read_history(
            db_session, UUID(MEMORY), as_of=datetime(1, 1, 2, tzinfo=timezone.utc), days=90
        )


def test_capture_keeps_relationships_a_merge_target_inherits(db_session, scaffold):
    # The snapshot lists a row only on the live theme that is a raw endpoint,
    # so after DUPLICATE merged into MEMORY the row sits on STORAGE alone.
    inherited = {
        "id": "rel-dup",
        "source_theme_id": DUPLICATE,
        "target_theme_id": STORAGE,
        "kind": "adjacent",
        "direction": "symmetric",
        "discriminator": "memory-storage",
    }
    generation_id = _publish(
        db_session,
        scaffold,
        [
            _theme(MEMORY, "AI Memory"),
            _theme(STORAGE, "Data Storage", relationships=[inherited]),
        ],
        published_at=T0,
        redirects=[(DUPLICATE, MEMORY)],
    )

    catch_up(SessionLocal, limit=10)

    memory = db_session.get(EconomicThemeHistoryObservation, (generation_id, UUID(MEMORY)))
    storage = db_session.get(EconomicThemeHistoryObservation, (generation_id, UUID(STORAGE)))
    assert [(rel["relationship_id"], rel["role"]) for rel in memory.relationships] == [
        ("rel-dup", "source")
    ]
    assert [(rel["relationship_id"], rel["role"]) for rel in storage.relationships] == [
        ("rel-dup", "target")
    ]


def test_uncaptured_publication_before_the_first_captured_one_is_a_gap(db_session, scaffold):
    pending = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=1),
    )
    captured = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=2),
    )
    capture_generation(SessionLocal, captured, source="catch_up")

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=3), days=3)

    assert [(gap["reason"], gap.get("generation_id")) for gap in history["gaps"]] == [
        ("history_unavailable", None),
        ("generation_not_captured", str(pending)),
    ]


def _walk(db, theme_id, **window):
    pages = [read_history(db, theme_id, **window)]
    while pages[-1]["has_more"]:
        pages.append(read_history(db, theme_id, **window, cursor=pages[-1]["next_cursor"]))
    return pages


def _releases_by_page(pages):
    return [
        [
            generation_id
            for _, generation_id in sorted(
                [(row["published_at"], row["generation_id"]) for row in page["generations"]]
                + [
                    (gap["start"], gap["generation_id"])
                    for gap in page["gaps"]
                    if gap["reason"] == "generation_not_captured"
                ]
            )
        ]
        for page in pages
    ]


from typing import NamedTuple


class RichHistory(NamedTuple):
    window: dict
    captured: list
    uncaptured: list
    pruned: UUID


def rich_history(db, scaffold) -> RichHistory:
    def publish(day, themes, capture=True, **fields):
        generation_id = _publish(
            db, scaffold, themes, published_at=T0 + timedelta(days=day), **fields
        )
        if capture:
            capture_generation(SessionLocal, generation_id, source="test")
        return generation_id

    both = lambda: [  # noqa: E731
        _theme(MEMORY, "AI Memory", [_member(1, "MU")]),
        _theme(DUPLICATE, "HBM Duplicate", [_member(5, "SKH")]),
    ]
    memory = lambda: [_theme(MEMORY, "AI Memory", [_member(1, "MU")])]  # noqa: E731
    captured, uncaptured = [publish(0, both())], [publish(0.5, both(), capture=False)]
    captured.append(publish(2, both()))
    uncaptured.append(publish(3, both(), capture=False))
    captured.append(publish(4, both(), formula="metrics-v2"))
    pruned = publish(4.5, both(), capture=False, formula="metrics-v2")
    captured += [
        publish(5, both(), formula="metrics-v2"),
        publish(6, memory(), formula="metrics-v2", redirects=[(DUPLICATE, MEMORY)]),
        publish(7, memory(), formula="metrics-v2", redirects=[(DUPLICATE, MEMORY)]),
    ]
    record_gaps(
        SessionLocal,
        [{"generation_id": str(gap), "reason": HASH_MISMATCH} for gap in uncaptured],
    )
    prune_economic_storage(db, keep_published_generations=1, dry_run=False)
    db.commit()
    window = {"as_of": T0 + timedelta(days=8), "days": 7}
    return RichHistory(window=window, captured=captured, uncaptured=uncaptured, pruned=pruned)


def assert_pages_join_to_one_read(pages, whole):
    paged = ("generations", "gaps", "has_more", "next_cursor")
    for page in pages:
        assert {key: page[key] for key in page if key not in paged} == {
            key: whole[key] for key in whole if key not in paged
        }
    assert [row for page in pages for row in page["generations"]] == whole["generations"]
    assert [gap for page in pages for gap in page["gaps"]] == whole["gaps"]
    assert (pages[-1]["has_more"], pages[-1]["next_cursor"]) == (False, None)
    assert (whole["has_more"], whole["next_cursor"]) == (False, None)


@pytest.mark.parametrize(("limit", "page_count"), [(1, 6), (2, 3)])
def test_pages_join_to_the_unpaged_read(db_session, scaffold, limit, page_count):
    window, captured, uncaptured, pruned = rich_history(db_session, scaffold)

    whole = read_history(db_session, UUID(DUPLICATE), **window)
    pages = _walk(db_session, UUID(DUPLICATE), **window, limit=limit)

    assert [row["generation_id"] for row in whole["generations"]] == list(map(str, captured))
    assert [row["methodology_changed"] for row in whole["generations"]] == [
        None, False, True, False, False, False,
    ]
    assert [(gap["reason"], gap["generation_id"]) for gap in whole["gaps"]] == [
        ("generation_not_captured", str(uncaptured[0])),
        ("generation_not_captured", str(uncaptured[1])),
        ("parent_generation_unavailable", str(pruned)),
    ]
    assert whole["canonical_economic_theme_id"] == MEMORY
    assert whole["lineage_theme_ids"] == sorted([MEMORY, DUPLICATE])
    assert len(pages) == page_count
    assert_pages_join_to_one_read(pages, whole)


def test_releases_captured_between_pages_keep_the_walk_equal_to_its_first_read(
    db_session, scaffold
):
    for day, formula, capture in [
        (1, "metrics-v1", False),
        (2, "metrics-v1", True),
        (3, "metrics-v2", False),
        (4, "metrics-v2", True),
    ]:
        generation_id = _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day), formula=formula,
        )
        if capture:
            capture_generation(SessionLocal, generation_id, source="test")
    window = {"as_of": T0 + timedelta(days=5), "days": 5}
    whole = read_history(db_session, UUID(MEMORY), **window)

    pages = [read_history(db_session, UUID(MEMORY), **window, limit=1)]
    while pages[-1]["has_more"]:
        # Catch-up captures each release the walk has just reported as a gap.
        for gap in pages[-1]["gaps"]:
            if gap["reason"] == "generation_not_captured":
                capture_generation(SessionLocal, UUID(gap["generation_id"]), source="test")
        pages.append(
            read_history(
                db_session, UUID(MEMORY), **window, limit=1, cursor=pages[-1]["next_cursor"]
            )
        )

    assert [row["methodology_changed"] for row in whole["generations"]] == [None, True]
    assert_pages_join_to_one_read(pages, whole)


def test_window_longer_than_the_page_cap_is_walked_by_cursor(db_session, scaffold, monkeypatch):
    ids = [
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
        for day in range(1, 6)
    ]
    for generation_id in ids[::2]:
        capture_generation(SessionLocal, generation_id, source="test")
    monkeypatch.setattr(theme_history, "MAX_GENERATIONS", 2)
    window = {"as_of": T0 + timedelta(days=6), "days": 6}

    pages = _walk(db_session, UUID(MEMORY), **window)

    assert _releases_by_page(pages) == [
        [str(ids[0]), str(ids[1])],
        [str(ids[2]), str(ids[3])],
        [str(ids[4])],
    ]
    for limit in (0, 3):
        with pytest.raises(ValueError, match="invalid_limit"):
            read_history(db_session, UUID(MEMORY), **window, limit=limit)


def test_uncaptured_publications_before_the_window_do_not_count_toward_the_cap(
    db_session, scaffold, monkeypatch
):
    anchor = _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    catch_up(SessionLocal, limit=10)
    first_uncaptured, *_ = (
        _publish(
            db_session, scaffold, [_theme(MEMORY, "AI Memory")],
            published_at=T0 + timedelta(days=day),
        )
        for day in (1, 2, 3, 4)
    )
    inside = _publish(
        db_session, scaffold, [_theme(MEMORY, "AI Memory")],
        published_at=T0 + timedelta(days=6),
    )
    capture_generation(SessionLocal, inside, source="test")
    monkeypatch.setattr(theme_history, "MAX_GENERATIONS", 2)

    history = read_history(db_session, UUID(MEMORY), as_of=T0 + timedelta(days=7), days=2)

    assert (history["has_more"], history["next_cursor"]) == (False, None)
    assert [
        (row["generation_id"], row["available_until"]) for row in history["generations"]
    ] == [(str(anchor), (T0 + timedelta(days=1)).isoformat()), (str(inside), None)]
    assert history["gaps"] == [
        {
            "start": (T0 + timedelta(days=1)).isoformat(),
            "end": (T0 + timedelta(days=6)).isoformat(),
            "reason": "generation_not_captured",
            "generation_id": str(first_uncaptured),
        }
    ]


@pytest.mark.asyncio
async def test_far_past_as_of_with_an_offset_is_not_found(client, db_session, scaffold):
    _publish(db_session, scaffold, [_theme(MEMORY, "AI Memory")], published_at=T0)
    catch_up(SessionLocal, limit=10)

    async with client:
        response = await client.get(
            f"/v1/economic-themes/{MEMORY}/history",
            params={"as_of": "0001-01-01T00:00:00+01:00"},
        )

    assert response.status_code == 404

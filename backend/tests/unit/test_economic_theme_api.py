from datetime import timedelta
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import event, select, update

from app.api.v1 import economic_themes
from app.database import get_db
from app.infra.db.repositories.economic_taxonomy_publication_repo import (
    EconomicTaxonomyPublicationRepository,
)
from app.infra.db.repositories.economic_taxonomy_repo import (
    EconomicTaxonomyRepository,
)
from app.models.economic_taxonomy_runtime import (
    GenerationInputManifest,
    InterpretationSet,
    ReaderCapabilityManifest,
    ReaderSnapshotBundle,
    ReaderSnapshotEntry,
    ServingGenerationEvent,
    TaxonomyAuthority,
)
from app.services.economic_taxonomy_snapshot_builder import (
    GenerationSnapshotInputs,
    build_snapshot_bundle,
)
from app.services.economic_theme_metrics_service import (
    EconomicThemeMetricsService,
    MetricObservation,
    ThemeMetricInput,
)
from app.services.theme_research import read_theme_research
from app.utils.file_hashing import canonical_json_sha256

from .economic_taxonomy_reader_helpers import NOW, seed_generation


def seed_ranked_generation(db, theme_count, *, label="ranked"):
    repo = EconomicTaxonomyRepository(db)
    draft = repo.create_draft(actor="test:research", reason=label)
    themes = [
        repo.create_theme(
            draft.id,
            display_name=f"{label} theme {index:03d}",
            definition="Research fixture theme.",
            mechanism="Demand for the fixture rises.",
            lifecycle="established",
            lifecycle_policy_version="lifecycle-v1",
            actor="test:research",
        )
        for index in range(theme_count)
    ]
    taxonomy = repo.seal_draft(draft.id)
    manifest = GenerationInputManifest(
        status="unsealed",
        semantic_invalidation_revision=0,
        committed_revision_tuples=[],
        selections=[],
        created_by="test:research",
    )
    db.add(manifest)
    db.flush()
    manifest.seal(semantic_hash=f"manifest:{label}", artifact_integrity_hash="a")
    interpretation = InterpretationSet(
        status="unsealed",
        generation_input_manifest_id=manifest.id,
        created_by="test:research",
    )
    db.add(interpretation)
    db.flush()
    interpretation.seal(semantic_hash=f"interpretation:{label}", artifact_integrity_hash="a")
    seen = NOW - timedelta(days=1)
    metrics = EconomicThemeMetricsService(db).calculate_metrics(
        taxonomy_version_id=taxonomy.id,
        interpretation_set_id=interpretation.id,
        generation_input_manifest_id=manifest.id,
        as_of=NOW,
        actor="test:research",
        themes=[
            ThemeMetricInput(
                theme_id=theme.id,
                lifecycle="established",
                observations=tuple(
                    MetricObservation(uuid4(), "narrative", seen)
                    for _ in range(index % 4)
                )
                + ((MetricObservation(uuid4(), "technical", seen),) if index == 1 else ()),
            )
            for index, theme in enumerate(themes)
        ],
    )
    bundle = build_snapshot_bundle(
        db,
        GenerationSnapshotInputs(
            taxonomy_version_id=taxonomy.id,
            interpretation_set_id=interpretation.id,
            generation_input_manifest_id=manifest.id,
            metrics_revision_id=metrics.id,
            created_by="test:research",
        ),
    )
    capability = db.scalar(select(ReaderCapabilityManifest).limit(1))
    if capability is None:
        capability = ReaderCapabilityManifest(
            backend_contract=1,
            frontend_contract=1,
            migration_version="0055",
            consumer_test_hash="research-tests-v1",
            verified_by="test:research",
        )
        db.add(capability)
        db.flush()
    generation = EconomicTaxonomyPublicationRepository(db).prepare_generation(
        taxonomy_version_id=taxonomy.id,
        interpretation_set_id=interpretation.id,
        metrics_revision_id=metrics.id,
        generation_input_manifest_id=manifest.id,
        reader_snapshot_bundle_id=bundle.id,
        reader_capability_manifest_id=capability.id,
        semantic_hash=f"generation:{label}",
        artifact_integrity_hash=f"generation-artifact:{label}",
        actor="test:research",
    )
    db.flush()
    db.add(
        ServingGenerationEvent(
            serving_generation_id=generation.id,
            sequence_number=2,
            event_type="published",
            actor="test:research",
            details={},
        )
    )
    authority = db.get(TaxonomyAuthority, 1)
    if authority is None:
        db.add(
            TaxonomyAuthority(
                id=1,
                mode="economic",
                processing_taxonomy_version_id=taxonomy.id,
                processing_head_revision=1,
                serving_generation_id=generation.id,
                authority_epoch=2,
                writes_fenced=False,
                semantic_invalidation_revision=0,
                cutover_catch_up_cursor=[],
                rollback_state="ready",
            )
        )
    else:
        authority.serving_generation_id = generation.id
    db.commit()
    return {"themes": themes, "generation": generation, "bundle": bundle}


async def _request(db_session, method, path, **kwargs):
    app = FastAPI()
    app.include_router(economic_themes.router, prefix="/api/v1/economic-themes")

    def session_override():
        yield db_session

    app.dependency_overrides[get_db] = session_override
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.request(method, path, **kwargs)


async def _get(db_session, path, *, params=None):
    return await _request(db_session, "GET", path, params=params)


async def _lookup(db_session, body):
    return await _request(
        db_session, "POST", "/api/v1/economic-themes/exposures", json=body
    )


@pytest.mark.asyncio
async def test_snapshot_bundle_uses_one_generation(db_session):
    seeded = seed_generation(db_session)

    payload = (await _get(db_session, "/api/v1/economic-themes")).json()

    assert payload["generation_id"] == str(seeded["generation"].id)
    assert payload["taxonomy_version_id"] == payload["generation"][
        "taxonomy_version_id"
    ]
    assert payload["generation_input_manifest_hash"] == payload["generation"][
        "generation_input_manifest_hash"
    ]
    assert payload["themes"][0]["metrics"]["narrative_attention"][
        "availability"
    ] == "available"


@pytest.mark.asyncio
async def test_historical_generation_is_reproducible(db_session):
    old = seed_generation(db_session, display_name="Old Memory")
    current = seed_generation(db_session, display_name="Current Memory")

    response = await _get(
        db_session,
        f"/api/v1/economic-themes?generation_id={old['generation'].id}"
    )

    assert response.status_code == 200
    assert response.json()["generation_id"] == str(old["generation"].id)
    assert response.json()["themes"][0]["display_name"] == "Old Memory"
    assert response.json()["generation_id"] != str(current["generation"].id)


@pytest.mark.asyncio
async def test_interpretation_set_without_generation_is_not_a_product_read(
    db_session,
):
    seeded = seed_generation(db_session)

    response = await _get(
        db_session,
        "/api/v1/economic-themes",
        params={"interpretation_set_id": seeded["interpretation"].id},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_unknown_generation_is_not_found(db_session):
    from uuid import uuid4

    seed_generation(db_session)
    response = await _get(
        db_session,
        "/api/v1/economic-themes",
        params={"generation_id": uuid4()},
    )
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_retired_theme_is_absent_from_catalog_and_rankings(db_session):
    from app.services.economic_theme_read_service import EconomicThemeReader

    seeded = seed_generation(db_session, retire_semiconductors=True)

    catalog = (await _get(db_session, "/api/v1/economic-themes")).json()
    detail = await _get(
        db_session, f"/api/v1/economic-themes/{seeded['semiconductors'].id}"
    )
    ranked = EconomicThemeReader(db_session).ranked_themes()

    assert [row["display_name"] for row in catalog["themes"]] == ["AI Memory"]
    assert [row["display_name"] for row in ranked] == ["AI Memory"]
    assert detail.status_code == 404


@pytest.mark.asyncio
async def test_merged_theme_detail_resolves_to_its_target(db_session):
    from app.services.economic_theme_read_service import EconomicThemeReader

    seeded = seed_generation(db_session, merge_memory_into_semiconductors=True)
    source_id = str(seeded["memory"].id)
    target_id = str(seeded["semiconductors"].id)

    response = await _get(db_session, f"/api/v1/economic-themes/{source_id}")
    found = EconomicThemeReader(db_session).find_theme(source_id)

    assert response.status_code == 200
    assert response.json()["theme"]["economic_theme_id"] == target_id
    assert found["economic_theme_id"] == target_id


@pytest.mark.asyncio
async def test_default_reads_ignore_the_research_projection(db_session):
    seeded = seed_generation(db_session)
    theme_path = f"/api/v1/economic-themes/{seeded['memory'].id}"

    for path in ("/api/v1/economic-themes", theme_path):
        default = await _get(db_session, path)
        opted_out = await _get(db_session, path, params={"research": "false"})

        assert default.status_code == opted_out.status_code == 200
        assert default.content == opted_out.content
        assert "research_contract_version" not in default.json()
    assert "constituents" in (await _get(db_session, theme_path)).json()["theme"]


@pytest.mark.asyncio
async def test_research_list_and_detail_match_the_published_catalog(db_session):
    seeded = seed_ranked_generation(db_session, 8)
    generation_id = str(seeded["generation"].id)
    raw = (await _get(db_session, "/api/v1/economic-themes")).json()

    listed = (
        await _get(db_session, "/api/v1/economic-themes", params={"research": True})
    ).json()
    theme_id = str(seeded["themes"][2].id)
    detail = (
        await _get(
            db_session,
            f"/api/v1/economic-themes/{theme_id}",
            params={"research": True, "generation_id": generation_id},
        )
    ).json()

    assert listed["generation_id"] == detail["generation_id"] == generation_id
    assert listed["published_at"].endswith("+00:00")
    assert listed["ranking_cohorts"] == detail["ranking_cohorts"]
    # Themes 1-3, 5-7 hold 1, 2, 3, 1, 2, 3 families: six ranked, ties in pairs.
    assert listed["ranking_cohorts"]["narrative_attention"] == {
        "status": "known",
        "size": 6,
        "ineligible_reasons": {"no_selected_support": 2},
        "eligibility_unknown_count": 0,
        "reason": None,
    }
    assert listed["ranking_cohorts"]["technical_attention"]["size"] == 1
    summaries = {row["economic_theme_id"]: row for row in listed["themes"]}
    published = {row["economic_theme_id"]: row for row in raw["themes"]}
    assert list(summaries) == list(published)
    for theme_id_, summary in summaries.items():
        for view, ranking in summary["rankings"].items():
            assert ranking["percentile"] == published[theme_id_]["metrics"][view][
                "percentile"
            ]
    assert [
        (
            summaries[str(theme.id)]["rankings"]["narrative_attention"]["rank"],
            summaries[str(theme.id)]["rankings"]["narrative_attention"]["percentile"],
        )
        for theme in seeded["themes"][:4]
    ] == [(None, None), (5, 10.0), (3, 50.0), (1, 90.0)]
    list_only = {"top_symbols", "market_summary", "rank_change"}
    assert {
        key: value for key, value in detail["theme"].items() if key in summaries[theme_id]
    } == {key: value for key, value in summaries[theme_id].items() if key not in list_only}


@pytest.mark.asyncio
async def test_research_reads_stay_on_a_pinned_generation(db_session):
    old = seed_generation(db_session, display_name="Old Memory")
    current = seed_generation(db_session, display_name="Current Memory")
    pinned = {"research": True, "generation_id": str(old["generation"].id)}

    listed = await _get(db_session, "/api/v1/economic-themes", params=pinned)
    current_theme = await _get(
        db_session, f"/api/v1/economic-themes/{current['memory'].id}", params=pinned
    )

    assert listed.json()["generation_id"] == str(old["generation"].id)
    assert listed.json()["generation"]["authority_mode"] == "historical"
    assert [row["display_name"] for row in listed.json()["themes"]] == [
        "Old Memory",
        "Semiconductors",
    ]
    assert current_theme.status_code == 404
    assert current_theme.json()["detail"] == {"code": "economic_theme_not_found"}


@pytest.mark.asyncio
async def test_research_reads_never_substitute_a_missing_generation(db_session):
    seeded = seed_generation(db_session)
    missing = {"research": True, "generation_id": str(uuid4())}

    for path in (
        "/api/v1/economic-themes",
        f"/api/v1/economic-themes/{seeded['memory'].id}",
    ):
        response = await _get(db_session, path, params=missing)
        assert response.status_code == 404
        assert response.json()["detail"] == {"code": "generation_not_found"}


@pytest.mark.asyncio
async def test_research_detail_follows_a_merge_and_keeps_the_requested_id(db_session):
    seeded = seed_generation(db_session, merge_memory_into_semiconductors=True)
    source_id = str(seeded["memory"].id)
    target_id = str(seeded["semiconductors"].id)

    detail = (
        await _get(
            db_session,
            f"/api/v1/economic-themes/{source_id}",
            params={"research": True},
        )
    ).json()
    listed = (
        await _get(db_session, "/api/v1/economic-themes", params={"research": True})
    ).json()

    assert detail["requested_economic_theme_id"] == source_id
    assert detail["economic_theme_id"] == target_id
    assert detail["theme"]["display_name"] == "Semiconductors"
    assert listed["redirects"][0]["source_theme_id"] == source_id
    assert listed["redirects"][0]["canonical_theme_id"] == target_id
    assert source_id not in {row["economic_theme_id"] for row in listed["themes"]}


@pytest.mark.asyncio
async def test_off_formula_percentile_reports_an_unknown_cohort(db_session):
    # The reader fixture publishes one ranked theme at percentile 88, which the
    # deployed formula cannot produce for a one-theme population.
    seed_generation(db_session)

    listed = (
        await _get(db_session, "/api/v1/economic-themes", params={"research": True})
    ).json()
    ranking = listed["themes"][0]["rankings"]["narrative_attention"]

    assert listed["ranking_cohorts"]["narrative_attention"]["status"] == "unknown"
    assert ranking["percentile"] == 88.0
    assert ranking["rank"] is None
    assert ranking["rank_reason"] == "ranking_population_unverified"


@pytest.mark.asyncio
async def test_legacy_authority_stays_distinguishable_in_research_reads(db_session):
    seed_generation(db_session)
    authority = db_session.get(TaxonomyAuthority, 1)
    authority.mode = "legacy"
    db_session.commit()

    default = (await _get(db_session, "/api/v1/economic-themes")).json()
    research = (
        await _get(db_session, "/api/v1/economic-themes", params={"research": True})
    ).json()

    assert default["generation"]["authority_mode"] == "legacy"
    assert research["generation"]["authority_mode"] == "legacy"

    authority.serving_generation_id = None
    db_session.commit()
    for params in (None, {"research": True}):
        response = await _get(db_session, "/api/v1/economic-themes", params=params)
        assert response.status_code == 503
        assert response.json()["detail"] == {"code": "serving_generation_unavailable"}


@pytest.mark.asyncio
async def test_research_reads_leave_snapshot_bytes_and_hashes_unchanged(db_session):
    seeded = seed_ranked_generation(db_session, 4)
    bundle_id = seeded["bundle"].id

    def snapshot():
        db_session.expire_all()
        bundle = db_session.get(ReaderSnapshotBundle, bundle_id)
        entries = db_session.scalars(
            select(ReaderSnapshotEntry).where(
                ReaderSnapshotEntry.reader_snapshot_bundle_id == bundle_id
            )
        ).all()
        return (
            bundle.semantic_hash,
            bundle.artifact_integrity_hash,
            sorted(
                (row.resource_key, row.payload_hash, canonical_json_sha256(row.payload))
                for row in entries
            ),
        )

    before = snapshot()
    await _get(db_session, "/api/v1/economic-themes", params={"research": True})
    await _get(
        db_session,
        f"/api/v1/economic-themes/{seeded['themes'][1].id}",
        params={"research": True},
    )

    assert snapshot() == before
    assert all(stored == recomputed for _, stored, recomputed in before[2])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rehash", "code"),
    [
        (False, "reader_snapshot_entry_hash_mismatch"),
        (True, "reader_snapshot_index_mismatch"),
    ],
)
async def test_every_read_refuses_a_changed_snapshot_entry(db_session, rehash, code):
    seeded = seed_generation(db_session)
    entries = ReaderSnapshotEntry.__table__
    match = (
        (entries.c.reader_snapshot_bundle_id == seeded["bundle"].id)
        & (entries.c.resource_key == "catalog")
    )
    payload = db_session.execute(select(entries.c.payload).where(match)).scalar_one()
    payload["themes"][0]["display_name"] = "Changed after sealing"
    changed = {"payload": payload}
    if rehash:
        changed["payload_hash"] = canonical_json_sha256(payload)
    db_session.execute(update(entries).where(match).values(**changed))
    db_session.commit()

    for path in (
        "/api/v1/economic-themes",
        f"/api/v1/economic-themes/{seeded['memory'].id}",
    ):
        for params in (None, {"research": True}):
            response = await _get(db_session, path, params=params)
            assert response.status_code == 409
            assert response.json()["detail"] == {"code": code}


def test_research_list_query_count_does_not_grow_with_themes(db_session):
    small = seed_ranked_generation(db_session, 10, label="small")
    large = seed_ranked_generation(db_session, 100, label="large")
    engine = db_session.get_bind()

    def statements(generation_id):
        executed = []

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            view = read_theme_research(db_session, generation_id).list_view()
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(view["themes"]), len(executed)

    small_themes, small_count = statements(small["generation"].id)
    large_themes, large_count = statements(large["generation"].id)

    assert (small_themes, large_themes) == (10, 100)
    assert small_count == large_count


@pytest.mark.asyncio
async def test_exposure_lookup_reads_the_serving_generation(db_session):
    seeded = seed_generation(db_session)

    response = await _lookup(db_session, {"symbols": ["MU", " 0700.HK "]})

    assert response.status_code == 200
    payload = response.json()
    assert payload["generation_id"] == str(seeded["generation"].id)
    assert payload["authority_mode"] == "economic"
    assert payload["published_at"].endswith("+00:00")
    assert payload["exposures_by_symbol"] == {"MU": [], "0700.HK": []}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"symbols": []},
        {"symbols": [f"S{index}" for index in range(201)]},
        {"symbols": ["MU", "  "]},
        {"symbols": ["MU"], "generation_id": "not-a-uuid"},
    ],
)
async def test_exposure_lookup_rejects_unbounded_or_blank_symbols(db_session, body):
    seed_generation(db_session)

    assert (await _lookup(db_session, body)).status_code == 422


@pytest.mark.asyncio
async def test_exposure_lookup_is_empty_without_economic_authority(db_session):
    seed_generation(db_session)
    authority = db_session.get(TaxonomyAuthority, 1)
    authority.mode = "dual"
    db_session.commit()

    payload = (await _lookup(db_session, {"symbols": ["MU"]})).json()

    assert payload["authority_mode"] == "dual"
    assert payload["generation_id"] is None
    assert payload["exposures_by_symbol"] == {}


@pytest.mark.asyncio
async def test_exposure_lookup_never_substitutes_a_missing_generation(db_session):
    seed_generation(db_session)

    response = await _lookup(
        db_session, {"symbols": ["MU"], "generation_id": str(uuid4())}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == {"code": "generation_not_found"}

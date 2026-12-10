"""Tests for embedding freshness behavior in ThemeMergingService."""

from __future__ import annotations

from datetime import datetime
from types import MethodType

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.theme import ThemeAlias, ThemeCluster, ThemeEmbedding
from app.services.theme_embedding_service import ThemeEmbeddingRepository
from app.services.theme_merging_service import ThemeMergingService


class _StubEmbeddingEngine:
    def __init__(self):
        self.calls = 0
        self.batch_calls = 0

    def get_encoder(self):
        return object()

    def encode(self, text: str):
        self.calls += 1
        return np.array([float(len(text) % 11), 1.0])

    def encode_many(self, texts: list[str], batch_size: int = 32, normalize_embeddings: bool = True):
        del batch_size
        self.batch_calls += 1
        rows = []
        for text in texts:
            vector = np.array([float(len(text) % 11), 1.0])
            if normalize_embeddings:
                norm = np.linalg.norm(vector)
                if norm != 0:
                    vector = vector / norm
            rows.append(vector)
        return np.vstack(rows)


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _make_service(db_session, engine: _StubEmbeddingEngine) -> ThemeMergingService:
    service = ThemeMergingService.__new__(ThemeMergingService)
    service.db = db_session
    service.embedding_repo = ThemeEmbeddingRepository(db_session)
    service.embedding_engine = engine
    service.EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    service.EMBEDDING_MODEL_VERSION = "embedding-v1"
    service.EMBEDDING_DIM = 2
    return service


def _make_theme(db_session) -> ThemeCluster:
    theme = ThemeCluster(
        canonical_key="ai_infrastructure",
        display_name="AI Infrastructure",
        name="AI Infrastructure",
        aliases=["AI Infra", "Datacenter Buildout"],
        description="Semiconductor and power infra cycle",
        category="technology",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme)
    db_session.commit()
    return theme


def _make_embedding(db_session, theme_id: int, *, stale: bool = False) -> ThemeEmbedding:
    embedding = ThemeEmbedding(
        theme_cluster_id=theme_id,
        embedding="[0.5, 0.5]",
        embedding_model="all-MiniLM-L6-v2",
        model_version="embedding-v1",
        content_hash="hash-v1",
        is_stale=stale,
    )
    db_session.add(embedding)
    db_session.commit()
    return embedding


def _make_theme_with_embedding(
    db_session,
    *,
    canonical_key: str,
    name: str,
    category: str,
    vector: str,
    pipeline: str = "technical",
) -> ThemeCluster:
    theme = ThemeCluster(
        canonical_key=canonical_key,
        display_name=name,
        name=name,
        aliases=[name],
        description=f"{name} description",
        category=category,
        pipeline=pipeline,
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme)
    db_session.flush()
    db_session.add(
        ThemeEmbedding(
            theme_cluster_id=theme.id,
            embedding=vector,
            embedding_model="all-MiniLM-L6-v2",
            model_version="embedding-v1",
            content_hash=f"hash-{canonical_key}",
            is_stale=False,
        )
    )
    db_session.commit()
    return theme


def test_update_theme_embedding_skips_recompute_when_content_and_model_unchanged(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme = _make_theme(db_session)

    first_record, first_refreshed = service.update_theme_embedding(theme)
    second_record, second_refreshed = service.update_theme_embedding(theme)

    assert first_record is not None
    assert first_refreshed is True
    assert second_record is not None
    assert second_refreshed is False
    assert engine.calls == 1


def test_update_theme_embedding_recomputes_when_content_hash_changes(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme = _make_theme(db_session)

    initial_record, initial_refreshed = service.update_theme_embedding(theme)
    assert initial_record is not None
    assert initial_refreshed is True
    initial_hash = initial_record.content_hash

    theme.description = "Grid modernization and datacenter interconnect buildout"
    db_session.commit()

    refreshed_record, refreshed = service.update_theme_embedding(theme)
    assert refreshed_record is not None
    assert refreshed is True
    assert refreshed_record.content_hash != initial_hash
    assert engine.calls == 2


def test_update_theme_embedding_recomputes_when_marked_stale(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme = _make_theme(db_session)

    record, refreshed = service.update_theme_embedding(theme)
    assert record is not None
    assert refreshed is True

    record.is_stale = True
    db_session.commit()

    stale_refresh_record, stale_refreshed = service.update_theme_embedding(theme)
    assert stale_refresh_record is not None
    assert stale_refreshed is True
    assert stale_refresh_record.is_stale is False
    assert engine.calls == 2


def _bare_theme(db_session, key: str) -> ThemeCluster:
    theme = ThemeCluster(
        canonical_key=key,
        display_name=key,
        name=key,
        category="technology",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme)
    db_session.flush()
    return theme


def test_find_similar_themes_compares_stored_vectors_without_encoding(db_session):
    """It serves API requests: stale vectors still compare, nothing is encoded or written."""
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    source, peer, unembedded, other_model = (
        _bare_theme(db_session, key) for key in ("source", "peer", "unembedded", "other_model")
    )
    db_session.add_all(
        [
            ThemeEmbedding(theme_cluster_id=source.id, embedding="[0.0, 1.0]", embedding_model="all-MiniLM-L6-v2",
                           model_version="embedding-v1", is_stale=True),
            ThemeEmbedding(theme_cluster_id=peer.id, embedding="[0.6, 0.8]", embedding_model="all-MiniLM-L6-v2",
                           model_version="embedding-v1", is_stale=True),
            ThemeEmbedding(theme_cluster_id=other_model.id, embedding="[0.0, 1.0]", embedding_model="another-model",
                           model_version="embedding-v1", is_stale=False),
        ]
    )
    db_session.commit()

    similar = service.find_similar_themes(source.id, threshold=0.0)

    assert [(item["theme_id"], item["similarity"]) for item in similar] == [(peer.id, 0.8)]
    assert (engine.calls, engine.batch_calls) == (0, 0)
    assert service.embedding_repo.get_for_cluster(source.id).is_stale is True


def test_find_similar_themes_is_none_without_a_stored_embedding(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    source = _bare_theme(db_session, "source")
    db_session.commit()

    assert service.find_similar_themes(source.id, threshold=0.0) is None
    assert engine.calls == 0


def test_find_similar_themes_loads_peer_embeddings_in_one_query(db_session):
    """#420: one embedding query for all peers, not one per peer."""
    from sqlalchemy import event

    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    vectors = ["[1.0, 0.0]", "[0.8, 0.6]", "[0.6, 0.8]", "[0.0, 1.0]", "[-1.0, 0.0]"]
    themes = [
        _make_theme_with_embedding(
            db_session,
            canonical_key=f"theme_{index}",
            name=f"Theme {index}",
            category="technology",
            vector=vector,
        )
        for index, vector in enumerate(vectors)
    ]
    # Make every stored embedding current, so nothing needs a refresh.
    for theme in themes:
        record = service.embedding_repo.get_for_cluster(theme.id)
        record.content_hash = service.embedding_repo.build_theme_content_hash(theme)
    db_session.commit()

    embedding_queries = []

    def count(conn, cursor, statement, *_args):
        if "FROM theme_embeddings" in statement:
            embedding_queries.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", count)
    try:
        similar = service.find_similar_themes(themes[0].id, threshold=0.5)
    finally:
        event.remove(bind, "before_cursor_execute", count)

    assert len(embedding_queries) == 2  # the source, then every peer at once
    assert engine.calls == 0
    assert [(item["theme_id"], item["similarity"]) for item in similar] == [
        (themes[1].id, 0.8),
        (themes[2].id, 0.6),
    ]


def test_cluster_identity_update_marks_embedding_stale_in_same_commit(db_session):
    theme = _make_theme(db_session)
    _make_embedding(db_session, theme.id, stale=False)

    theme.display_name = "AI Infrastructure and Grid"
    theme.name = "AI Infrastructure and Grid"
    db_session.commit()

    refreshed = db_session.query(ThemeEmbedding).filter(
        ThemeEmbedding.theme_cluster_id == theme.id
    ).one()
    assert refreshed.is_stale is True


def test_alias_insert_marks_embedding_stale(db_session):
    theme = _make_theme(db_session)
    _make_embedding(db_session, theme.id, stale=False)

    db_session.add(
        ThemeAlias(
            theme_cluster_id=theme.id,
            pipeline="technical",
            alias_text="AI Infra Trade",
            alias_key="ai_infra_trade",
            source="llm_extraction",
            confidence=0.82,
            evidence_count=1,
            is_active=True,
            first_seen_at=datetime.utcnow(),
            last_seen_at=datetime.utcnow(),
        )
    )
    db_session.commit()

    refreshed = db_session.query(ThemeEmbedding).filter(
        ThemeEmbedding.theme_cluster_id == theme.id
    ).one()
    assert refreshed.is_stale is True


def test_alias_telemetry_update_does_not_mark_embedding_stale(db_session):
    theme = _make_theme(db_session)
    _make_embedding(db_session, theme.id, stale=False)

    alias = ThemeAlias(
        theme_cluster_id=theme.id,
        pipeline="technical",
        alias_text="AI Infra Trade",
        alias_key="ai_infra_trade",
        source="llm_extraction",
        confidence=0.70,
        evidence_count=1,
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(alias)
    db_session.commit()

    # Reset to isolate telemetry-only update behavior.
    embedding = db_session.query(ThemeEmbedding).filter(
        ThemeEmbedding.theme_cluster_id == theme.id
    ).one()
    embedding.is_stale = False
    db_session.commit()

    alias.confidence = 0.75
    alias.evidence_count = 2
    alias.last_seen_at = datetime.utcnow()
    db_session.commit()

    refreshed = db_session.query(ThemeEmbedding).filter(
        ThemeEmbedding.theme_cluster_id == theme.id
    ).one()
    assert refreshed.is_stale is False


def test_recompute_stale_embeddings_processes_bounded_batches_with_progress(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme_a = _make_theme(db_session)
    theme_b = ThemeCluster(
        canonical_key="grid_modernization",
        display_name="Grid Modernization",
        name="Grid Modernization",
        aliases=["Grid Upgrade"],
        description="Utility capex cycle",
        category="utilities",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme_b)
    db_session.commit()
    _make_embedding(db_session, theme_a.id, stale=True)
    _make_embedding(db_session, theme_b.id, stale=True)

    progress = []
    result = service.recompute_stale_embeddings(
        batch_size=1,
        max_batches=2,
        on_batch=lambda payload: progress.append(dict(payload)),
    )

    assert result["stale_total_before"] == 2
    assert result["processed"] == 2
    assert result["refreshed"] == 2
    assert result["failed"] == 0
    assert result["stale_remaining_after"] == 0
    assert result["has_more"] is False
    assert len(progress) == 2


def test_recompute_stale_embeddings_prevents_failed_row_starvation_in_run(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme_a = _make_theme(db_session)
    theme_b = ThemeCluster(
        canonical_key="ai_datacenter_power",
        display_name="AI Datacenter Power",
        name="AI Datacenter Power",
        aliases=["AI Power"],
        description="Power demand for datacenters",
        category="technology",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme_b)
    db_session.commit()
    _make_embedding(db_session, theme_a.id, stale=True)
    _make_embedding(db_session, theme_b.id, stale=True)

    original_update = service.update_theme_embedding

    def _patched_update(self, theme):
        if theme.id == theme_a.id:
            raise RuntimeError("simulated-encode-failure")
        return original_update(theme)

    service.update_theme_embedding = MethodType(_patched_update, service)

    result = service.recompute_stale_embeddings(batch_size=1, max_batches=2)

    assert result["processed"] == 2
    assert result["failed"] == 1
    assert result["refreshed"] == 1
    assert result["stale_remaining_after"] == 1
    assert result["has_more"] is True
    assert any(item["theme_cluster_id"] == theme_a.id for item in result["failed_clusters"])


def test_recompute_stale_embeddings_prevents_cross_run_starvation(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme_a = _make_theme(db_session)
    theme_b = ThemeCluster(
        canonical_key="ai_power_grid",
        display_name="AI Power Grid",
        name="AI Power Grid",
        aliases=["Power Grid AI"],
        description="Power grid modernization for AI workloads",
        category="utilities",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme_b)
    db_session.commit()
    emb_a = _make_embedding(db_session, theme_a.id, stale=True)
    emb_b = _make_embedding(db_session, theme_b.id, stale=True)
    emb_a.updated_at = datetime(2020, 1, 1, 0, 0, 0)
    emb_b.updated_at = datetime(2021, 1, 1, 0, 0, 0)
    db_session.commit()

    original_update = service.update_theme_embedding

    def _fail_oldest(self, theme):
        if theme.id == theme_a.id:
            raise RuntimeError("simulated-stale-failure")
        return original_update(theme)

    service.update_theme_embedding = MethodType(_fail_oldest, service)
    first = service.recompute_stale_embeddings(batch_size=1, max_batches=1)
    assert first["processed"] == 1
    assert first["failed"] == 1

    # Next run should process theme_b first because failed theme_a was deferred.
    service.update_theme_embedding = original_update
    second = service.recompute_stale_embeddings(batch_size=1, max_batches=1)
    assert second["processed"] == 1
    assert second["refreshed"] == 1

    refreshed_a = db_session.query(ThemeEmbedding).filter(ThemeEmbedding.theme_cluster_id == theme_a.id).one()
    refreshed_b = db_session.query(ThemeEmbedding).filter(ThemeEmbedding.theme_cluster_id == theme_b.id).one()
    assert refreshed_a.is_stale is True
    assert refreshed_b.is_stale is False


def test_update_all_embeddings_batches_encoder_calls(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    _make_theme(db_session)
    db_session.add(
        ThemeCluster(
            canonical_key="power_semiconductors",
            display_name="Power Semiconductors",
            name="Power Semiconductors",
            aliases=["Power Chips"],
            description="Power-management silicon",
            category="technology",
            pipeline="technical",
            is_active=True,
            first_seen_at=datetime.utcnow(),
            last_seen_at=datetime.utcnow(),
        )
    )
    db_session.commit()

    result = service.update_all_embeddings()

    assert result["updated"] == 2
    assert engine.batch_calls == 1
    assert engine.calls == 0


def test_recompute_stale_embeddings_batches_encoder_calls(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    first_theme = _make_theme(db_session)
    second_theme = ThemeCluster(
        canonical_key="ai_power_supply",
        display_name="AI Power Supply",
        name="AI Power Supply",
        aliases=["Power Supply AI"],
        description="Power systems for AI servers",
        category="technology",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(second_theme)
    db_session.commit()
    _make_embedding(db_session, first_theme.id, stale=True)
    _make_embedding(db_session, second_theme.id, stale=True)

    result = service.recompute_stale_embeddings(batch_size=2, max_batches=1)

    assert result["processed"] == 2
    assert result["refreshed"] == 2
    assert engine.batch_calls == 1
    assert engine.calls == 0


def test_run_embedding_refresh_campaign_meets_coverage_and_freshness_gates(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme_a = _make_theme(db_session)
    theme_b = ThemeCluster(
        canonical_key="ai_grid_scaling",
        display_name="AI Grid Scaling",
        name="AI Grid Scaling",
        aliases=["Grid Scaling"],
        description="Transmission and substations for AI demand",
        category="utilities",
        pipeline="technical",
        is_active=True,
        first_seen_at=datetime.utcnow(),
        last_seen_at=datetime.utcnow(),
    )
    db_session.add(theme_b)
    db_session.commit()
    _make_embedding(db_session, theme_b.id, stale=True)

    result = service.run_embedding_refresh_campaign(
        pipeline="technical",
        refresh_batch_size=1,
        stale_batch_size=1,
        stale_max_batches_per_pass=2,
        max_passes=3,
        min_coverage_ratio=1.0,
        min_freshness_ratio=1.0,
    )

    assert result["passes_executed"] >= 1
    assert result["final_metrics"]["coverage_ratio"] == 1.0
    assert result["final_metrics"]["freshness_ratio"] == 1.0
    assert result["final_metrics"]["themes_needing_refresh"] == 0
    assert result["retry_tracking"]["retry_queue_size"] == 0
    assert result["gates"]["ready_for_merge_waves"] is True

    emb_a = db_session.query(ThemeEmbedding).filter(ThemeEmbedding.theme_cluster_id == theme_a.id).one()
    emb_b = db_session.query(ThemeEmbedding).filter(ThemeEmbedding.theme_cluster_id == theme_b.id).one()
    assert emb_a.is_stale is False
    assert emb_b.is_stale is False


def test_run_embedding_refresh_campaign_tracks_retry_pockets_for_failures(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    theme_a = _make_theme(db_session)

    def _always_fail_refresh(self, theme):
        if theme.id == theme_a.id:
            raise RuntimeError("simulated-campaign-refresh-failure")
        return ThemeMergingService.update_theme_embedding(self, theme)

    service.update_theme_embedding = MethodType(_always_fail_refresh, service)

    result = service.run_embedding_refresh_campaign(
        pipeline="technical",
        refresh_batch_size=1,
        stale_batch_size=1,
        stale_max_batches_per_pass=1,
        max_passes=2,
        min_coverage_ratio=1.0,
        min_freshness_ratio=1.0,
    )

    assert result["gates"]["ready_for_merge_waves"] is False
    assert result["retry_tracking"]["failed_attempts"] >= 1
    assert result["retry_tracking"]["retry_queue_size"] == 1
    retry_cluster = result["retry_tracking"]["retry_clusters"][0]
    assert retry_cluster["theme_cluster_id"] == theme_a.id
    assert "simulated-campaign-refresh-failure" in (retry_cluster["last_error"] or "")
    assert result["final_metrics"]["themes_needing_refresh"] == 1


def test_run_embedding_refresh_campaign_clears_retry_queue_after_recovery(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)
    _make_theme(db_session)
    attempts = {"count": 0}
    original_update = service.update_theme_embedding

    def _fail_once_then_recover(self, theme):
        if attempts["count"] == 0:
            attempts["count"] += 1
            raise RuntimeError("transient-refresh-failure")
        return original_update(theme)

    service.update_theme_embedding = MethodType(_fail_once_then_recover, service)

    result = service.run_embedding_refresh_campaign(
        pipeline="technical",
        refresh_batch_size=1,
        stale_batch_size=1,
        stale_max_batches_per_pass=1,
        max_passes=3,
        min_coverage_ratio=1.0,
        min_freshness_ratio=1.0,
    )

    assert result["retry_tracking"]["failed_attempts"] == 1
    assert result["retry_tracking"]["retry_queue_size"] == 0
    assert result["retry_tracking"]["retry_clusters"] == []
    assert result["final_metrics"]["themes_needing_refresh"] == 0
    assert result["gates"]["ready_for_merge_waves"] is True


def test_find_all_similar_pairs_uses_blocking_and_top_k(db_session):
    engine = _StubEmbeddingEngine()
    service = _make_service(db_session, engine)

    _make_theme_with_embedding(
        db_session,
        canonical_key="ai_infrastructure",
        name="AI Infrastructure",
        category="technology",
        vector="[1.0, 0.0]",
    )
    _make_theme_with_embedding(
        db_session,
        canonical_key="ai_chips",
        name="AI Chips",
        category="technology",
        vector="[0.99, 0.01]",
    )
    _make_theme_with_embedding(
        db_session,
        canonical_key="ai_power",
        name="AI Power",
        category="technology",
        vector="[0.98, 0.02]",
    )
    _make_theme_with_embedding(
        db_session,
        canonical_key="defense_primes",
        name="Defense Primes",
        category="industrials",
        vector="[0.0, 1.0]",
    )
    _make_theme_with_embedding(
        db_session,
        canonical_key="defense_budget",
        name="Defense Budget",
        category="industrials",
        vector="[0.01, 0.99]",
    )

    pairs = service.find_all_similar_pairs(
        threshold=0.90,
        top_k=1,
        pipeline="technical",
        recall_sample_size=5,
    )

    # Brute force for 5 themes would be 10 pairwise comparisons in candidate generation.
    # Recall sampling may add extra comparisons, so validate the tracked generation metric.
    metrics = service._last_pair_generation_metrics
    assert metrics["compared_pairs"] < 10
    # At least one strong AI pair and one strong defense pair should remain discoverable.
    pair_ids = {(row["theme1_id"], row["theme2_id"]) for row in pairs}
    assert len(pair_ids) >= 2
    assert metrics["recall_sample_size"] == 5
    assert metrics["sampled_recall"] is not None
    assert 0.0 <= metrics["sampled_recall"] <= 1.0


class _NoModelEngine(_StubEmbeddingEngine):
    def get_encoder(self):
        return None

    def encode(self, text: str):
        self.calls += 1
        return None

    def encode_many(self, texts: list[str], batch_size: int = 32, normalize_embeddings: bool = True):
        self.batch_calls += 1
        return None


def _write_statements(db_session, run):
    from sqlalchemy import event

    writes: list[str] = []

    def record(conn, cursor, statement, *_args):
        if statement.lstrip().split(" ", 1)[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
            writes.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        result = run()
    finally:
        event.remove(bind, "before_cursor_execute", record)
    return result, writes


def test_stale_recompute_without_a_model_writes_nothing(db_session):
    service = _make_service(db_session, _NoModelEngine())
    for key in ("ai_chips", "ai_power"):
        theme = _bare_theme(db_session, key)
        _make_embedding(db_session, theme.id, stale=True)

    result, writes = _write_statements(db_session, lambda: service.recompute_stale_embeddings(batch_size=1))

    assert writes == []
    assert (result["processed"], result["failed"], result["stale_remaining_after"]) == (0, 0, 2)
    assert result["encoder_available"] is False


def test_refresh_campaign_without_a_model_runs_no_pass_and_writes_nothing(db_session):
    service = _make_service(db_session, _NoModelEngine())
    stale = _bare_theme(db_session, "ai_chips")
    _make_embedding(db_session, stale.id, stale=True)
    _bare_theme(db_session, "ai_power")  # no embedding at all
    db_session.commit()

    result, writes = _write_statements(db_session, lambda: service.run_embedding_refresh_campaign(max_passes=6))

    assert writes == []
    assert (result["passes_executed"], result["passes"]) == (0, [])
    assert result["encoder_available"] is False
    assert result["gates"]["ready_for_merge_waves"] is False


def test_find_all_similar_pairs_skips_an_embedding_of_the_wrong_length(db_session):
    service = _make_service(db_session, _StubEmbeddingEngine())
    first = _make_theme_with_embedding(
        db_session, canonical_key="ai_chips", name="AI Chips", category="technology", vector="[1.0, 0.0]"
    )
    second = _make_theme_with_embedding(
        db_session, canonical_key="ai_compute", name="AI Compute", category="technology", vector="[0.99, 0.01]"
    )
    _make_theme_with_embedding(
        db_session, canonical_key="ai_power", name="AI Power", category="technology", vector="[1.0, 0.0, 0.0]"
    )

    pairs = service.find_all_similar_pairs(threshold=0.9, pipeline="technical")

    assert [(row["theme1_id"], row["theme2_id"]) for row in pairs] == [(first.id, second.id)]


def test_find_all_similar_pairs_keeps_model_length_vectors_when_most_are_another_length(db_session):
    service = _make_service(db_session, _StubEmbeddingEngine())
    first = _make_theme_with_embedding(
        db_session, canonical_key="ai_chips", name="AI Chips", category="technology", vector="[1.0, 0.0]"
    )
    second = _make_theme_with_embedding(
        db_session, canonical_key="ai_compute", name="AI Compute", category="technology", vector="[0.99, 0.01]"
    )
    for key in ("ai_power", "ai_cooling", "ai_memory"):
        _make_theme_with_embedding(
            db_session, canonical_key=key, name=key, category="technology", vector="[1.0, 0.0, 0.0]"
        )

    pairs = service.find_all_similar_pairs(threshold=0.9, pipeline="technical")

    assert [(row["theme1_id"], row["theme2_id"]) for row in pairs] == [(first.id, second.id)]

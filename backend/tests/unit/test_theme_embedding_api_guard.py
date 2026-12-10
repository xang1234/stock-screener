"""The API process compares stored theme embeddings and never computes them;
Celery tasks that load the model drop it when they finish."""

from __future__ import annotations

import httpx
import pytest
import pytest_asyncio

from app.database import get_db
from app.main import app
from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.models.theme import ThemeCluster
from app.services import theme_embedding_service
from app.tasks import theme_discovery_tasks


def _legacy_theme(db_session) -> ThemeCluster:
    db_session.add(TaxonomyAuthority(
        id=1, mode="legacy", processing_head_revision=1, authority_epoch=1,
        writes_fenced=False, semantic_invalidation_revision=0,
        cutover_catch_up_cursor=[], rollback_state="ready",
    ))
    theme = ThemeCluster(
        canonical_key="ai_memory", display_name="AI Memory", name="AI Memory",
        pipeline="technical", is_active=True,
    )
    db_session.add(theme)
    db_session.commit()
    return theme


@pytest_asyncio.fixture
async def client(db_session, monkeypatch):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    app.dependency_overrides[get_db] = lambda: db_session
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def serving_api():
    """Live encoding off, as main.lifespan sets it while the API serves."""
    theme_embedding_service.set_live_encoding(False)
    yield
    theme_embedding_service.set_live_encoding(True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("path", "celery_route"),
    [
        ("/api/v1/themes/consolidate?dry_run=false", "POST /api/v1/themes/consolidate/async"),
        ("/api/v1/themes/embeddings/refresh-campaign", "POST /api/v1/themes/consolidate/async"),
        ("/api/v1/themes/extract", "POST /api/v1/themes/pipeline/run"),
    ],
)
async def test_embedding_work_routes_send_the_caller_to_celery(
    client, db_session, serving_api, monkeypatch, path, celery_route
):
    _legacy_theme(db_session)
    published = []
    monkeypatch.setattr(
        theme_discovery_tasks, "queue_themes_bootstrap_publish", lambda *args, **kwargs: published.append(args)
    )

    response = await client.post(path)

    assert response.status_code == 409, response.text
    assert celery_route in response.json()["detail"]
    assert published == []


@pytest.mark.asyncio
async def test_similar_for_a_theme_without_a_stored_embedding_is_409(client, db_session):
    theme = _legacy_theme(db_session)

    response = await client.post(f"/api/v1/themes/{theme.id}/similar")

    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert f"Theme {theme.id} has no stored embedding yet" in detail
    assert "POST /api/v1/themes/consolidate/async" in detail


class _Raises:
    def __init__(self, *_args, **_kwargs):
        raise RuntimeError("no service in this test")


class _StaleRecompute:
    def __init__(self, *_args, **_kwargs):
        pass

    def recompute_stale_embeddings(self, **_kwargs):
        return {"stale_total_before": 0, "processed": 0, "refreshed": 0, "failed": 0, "stale_remaining_after": 0}


def _run_extract_themes(monkeypatch):
    monkeypatch.setattr("app.services.theme_extraction_service.ThemeExtractionService", _Raises)
    return theme_discovery_tasks.extract_themes(pipeline="technical")


def _run_reprocess_failed_themes(monkeypatch):
    monkeypatch.setattr("app.services.theme_extraction_service.ThemeExtractionService", _Raises)
    return theme_discovery_tasks.reprocess_failed_themes(pipeline="technical")


def _run_consolidate_themes(monkeypatch):
    monkeypatch.setattr("app.services.theme_merging_service.ThemeMergingService", _Raises)
    return theme_discovery_tasks.consolidate_themes(dry_run=True)


def _run_recompute_stale_theme_embeddings(monkeypatch):
    monkeypatch.setattr("app.services.theme_merging_service.ThemeMergingService", _StaleRecompute)
    monkeypatch.setattr(theme_discovery_tasks, "_acquire_theme_stale_embedding_lock", lambda _task_id: (object(), "token"))
    monkeypatch.setattr(theme_discovery_tasks, "_release_theme_stale_embedding_lock", lambda *_args: None)
    return theme_discovery_tasks.recompute_stale_theme_embeddings()


@pytest.mark.parametrize(
    "run_task",
    [_run_extract_themes, _run_reprocess_failed_themes, _run_consolidate_themes, _run_recompute_stale_theme_embeddings],
    ids=["extract_themes", "reprocess_failed_themes", "consolidate_themes", "recompute_stale_theme_embeddings"],
)
def test_tasks_that_can_load_the_model_release_it_when_they_finish(db_session, monkeypatch, run_task):
    _legacy_theme(db_session)
    released = []
    monkeypatch.setattr(theme_discovery_tasks, "release_encoders", lambda: released.append(True))

    run_task(monkeypatch)

    assert released == [True]


class _DryRunConsolidation:
    def __init__(self, *_args, **_kwargs):
        pass

    def run_consolidation(self, dry_run):
        detail = {"theme1": "AI Memory", "theme2": "HBM", "similarity": 0.97, "action": "auto_merge"}
        return {
            "embeddings_updated": 0, "pairs_found": 1, "llm_verified": 1, "auto_merged": 1,
            "queued_for_review": 0, "errors": [], "merge_details": [detail],
        }


def test_async_dry_run_reports_the_pairs_the_sync_dry_run_did(db_session, monkeypatch):
    _legacy_theme(db_session)
    monkeypatch.setattr("app.services.theme_merging_service.ThemeMergingService", _DryRunConsolidation)

    result = theme_discovery_tasks.consolidate_themes(dry_run=True)

    assert [(d["theme1"], d["theme2"], d["action"]) for d in result["merge_details"]] == [("AI Memory", "HBM", "auto_merge")]

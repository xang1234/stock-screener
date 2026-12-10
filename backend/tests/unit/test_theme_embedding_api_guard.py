"""Celery tasks that can load the theme embedding model drop it when they finish."""

from __future__ import annotations

import pytest

from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.models.theme import ThemeCluster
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

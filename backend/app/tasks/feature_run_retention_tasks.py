"""Weekly deletion of failed feature runs nothing references."""

from dataclasses import asdict

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services.feature_run_retention import prune_feature_runs


@celery_app.task(name="app.tasks.feature_run_retention_tasks.prune_failed_feature_runs")
def prune_failed_feature_runs() -> dict:
    """Published runs stay: validation reads up to a year of them, so pruning
    those is an operator call (scripts/prune_feature_runs.py)."""
    with SessionLocal() as session:
        report = prune_feature_runs(
            session, keep_published_per_universe=None, dry_run=False
        )
        session.commit()
    return asdict(report)

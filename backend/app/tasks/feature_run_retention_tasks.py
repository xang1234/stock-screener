"""Weekly deletion of failed feature runs nothing references, and compaction
of the details of cold published runs."""

from dataclasses import asdict

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services.feature_run_retention import (
    compact_historical_feature_details,
    prune_feature_runs,
)


@celery_app.task(name="app.tasks.feature_run_retention_tasks.prune_failed_feature_runs")
def prune_failed_feature_runs() -> dict:
    """Published runs stay: validation reads up to a year of them, so pruning
    those is an operator call (scripts/prune_feature_runs.py). Cold ones keep
    only their table details, which is all validation reads."""
    with SessionLocal() as session:
        report = prune_feature_runs(
            session, keep_published_per_universe=None, dry_run=False
        )
        session.commit()
        compacted_rows = compact_historical_feature_details(session, dry_run=False)
    return {**asdict(report), "compacted_rows": compacted_rows}

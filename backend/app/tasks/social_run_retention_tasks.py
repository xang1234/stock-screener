"""Weekly deletion of failed social runs nothing references or still reads.

Runs scoring can read and runs holding a source's collection progress stay
(app/services/social_run_retention.py).
"""

from dataclasses import asdict

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services.social_run_retention import prune_social_runs


@celery_app.task(name="app.tasks.social_run_retention_tasks.prune_failed_social_runs")
def prune_failed_social_runs() -> dict:
    """Published runs stay: pruning those is an operator call
    (scripts/prune_social_runs.py --keep-published)."""
    with SessionLocal() as session:
        report = prune_social_runs(session, dry_run=False)
        session.commit()
    return asdict(report)

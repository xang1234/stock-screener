"""Close scheduled-task runs and runtime activity rows no worker closed."""

from __future__ import annotations

from ..celery_app import celery_app
from ..database import SessionLocal


@celery_app.task(name="app.tasks.task_history_tasks.reconcile_task_runs")
def reconcile_task_runs() -> dict:
    from ..services.market_activity_service import reconcile_stale_market_activities
    from ..services.task_registry_service import TaskRegistryService

    with SessionLocal() as db:
        closed = TaskRegistryService().reconcile_open_runs(db)
        return {
            "closed": closed,
            "reconciled_activities": reconcile_stale_market_activities(db),
        }

"""Close scheduled-task runs and runtime activity rows no worker closed."""

from __future__ import annotations

import multiprocessing
import threading

from ..celery_app import celery_app
from ..database import SessionLocal


def _solo_executing_worker(task) -> str | None:
    """Return this worker's hostname only when running inline on the main
    process/thread (solo pool), where the worker cannot answer its own inspect."""
    hostname = getattr(getattr(task, "request", None), "hostname", None)
    if not hostname:
        return None
    if (
        multiprocessing.current_process().name == "MainProcess"
        and threading.current_thread() is threading.main_thread()
    ):
        return hostname
    return None


@celery_app.task(bind=True, name="app.tasks.task_history_tasks.reconcile_task_runs")
def reconcile_task_runs(self) -> dict:
    from ..services.market_activity_service import reconcile_stale_market_activities
    from ..services.task_registry_service import TaskRegistryService

    ignore_worker = _solo_executing_worker(self)
    with SessionLocal() as db:
        closed = TaskRegistryService().reconcile_open_runs(db, ignore_worker=ignore_worker)
        return {
            "closed": closed,
            "reconciled_activities": reconcile_stale_market_activities(db),
        }

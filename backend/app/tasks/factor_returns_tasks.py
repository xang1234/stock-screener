"""Weekly refresh of the stored Ken French factor returns."""

import logging

from app.celery_app import celery_app
from app.database import SessionLocal
from app.services import factor_returns_service

logger = logging.getLogger(__name__)


@celery_app.task(name="app.tasks.factor_returns_tasks.refresh_factor_returns")
def refresh_factor_returns() -> dict:
    """Upsert the US factors. A failed download or write logs, leaves the stored rows as
    they were, and fails the task."""
    db = SessionLocal()
    try:
        rows = factor_returns_service.refresh(db, "US")
    except Exception:
        logger.exception("Ken French factor refresh failed; stored factor rows are unchanged")
        raise
    finally:
        db.close()
    return {"status": "ok", "rows": rows}

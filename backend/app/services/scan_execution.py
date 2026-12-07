"""Shared scan execution helpers that do not import Celery at module import time."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

from sqlalchemy.orm import Session

from app.config import settings
from app.database import is_corruption_error, safe_rollback
from app.models.scan_result import SCAN_TRIGGER_SOURCE_AUTO, Scan, ScanResult
from app.models.ui_view_snapshot import (
    SCAN_VIEW_KEY,
    UIViewSnapshot,
    UIViewSnapshotPointer,
    scan_variant_key,
)

logger = logging.getLogger(__name__)
SessionFactory = Callable[[], Session]


def delete_scans(db: Session, scan_ids: list[str]) -> tuple[int, int]:
    """Delete scans with their results and their own published UI snapshots.

    Every scan-delete path ends here, so none leaves rows behind (#684).
    Returns ``(deleted_scans, deleted_results)``.
    """
    if not scan_ids:
        return 0, 0
    variants = [scan_variant_key(scan_id) for scan_id in scan_ids]
    # The pointer FK cascades on PostgreSQL; SQLite may not enforce it.
    for snapshot_table in (UIViewSnapshotPointer, UIViewSnapshot):
        db.query(snapshot_table).filter(
            snapshot_table.view_key == SCAN_VIEW_KEY,
            snapshot_table.variant_key.in_(variants),
        ).delete(synchronize_session=False)
    deleted_results = db.query(ScanResult).filter(
        ScanResult.scan_id.in_(scan_ids)
    ).delete(synchronize_session=False)
    deleted_scans = db.query(Scan).filter(
        Scan.scan_id.in_(scan_ids)
    ).delete(synchronize_session=False)
    return deleted_scans, deleted_results


def cleanup_old_scans(db: Session, universe_key: str, keep_count: int = 3) -> None:
    """Delete stale and old scans while keeping recent completed history."""
    from datetime import timedelta

    try:
        total_deleted_scans = 0
        total_deleted_results = 0

        cancelled_scan_ids = [
            scan.scan_id
            for scan in db.query(Scan).filter(
            Scan.universe_key == universe_key,
            Scan.status == "cancelled",
            ).all()
        ]

        if cancelled_scan_ids:
            logger.info(
                "Cleaning up %d cancelled scans for universe_key '%s'",
                len(cancelled_scan_ids),
                universe_key,
            )
            deleted_scans, deleted_results = delete_scans(db, cancelled_scan_ids)
            total_deleted_results += deleted_results
            total_deleted_scans += deleted_scans

        stale_cutoff = datetime.utcnow() - timedelta(hours=1)
        stale_scan_ids = [
            scan.scan_id
            for scan in db.query(Scan).filter(
            Scan.universe_key == universe_key,
            Scan.status.in_(["running", "queued"]),
            Scan.started_at < stale_cutoff,
            ).all()
        ]

        if stale_scan_ids:
            logger.info(
                "Cleaning up %d stale running/queued scans for universe_key '%s'",
                len(stale_scan_ids),
                universe_key,
            )
            deleted_scans, deleted_results = delete_scans(db, stale_scan_ids)
            total_deleted_results += deleted_results
            total_deleted_scans += deleted_scans

        completed_scans = db.query(Scan).filter(
            Scan.universe_key == universe_key,
            Scan.status == "completed",
        ).order_by(Scan.completed_at.desc(), Scan.id.desc()).all()

        # Manual scans share universe keys (e.g. ``market:US``) with the nightly
        # auto scan, so always keep the newest auto scan: bootstrap readiness
        # depends on it, and losing it reopens the setup screen (#682).
        newest_auto = next(
            (
                scan
                for scan in completed_scans
                if scan.trigger_source == SCAN_TRIGGER_SOURCE_AUTO
            ),
            None,
        )
        scans_to_delete = [
            scan for scan in completed_scans[keep_count:] if scan is not newest_auto
        ]
        if scans_to_delete:
            logger.info(
                "Cleaning up %d old completed scans for universe_key '%s'",
                len(scans_to_delete),
                universe_key,
            )
            deleted_scans, deleted_results = delete_scans(
                db,
                [scan.scan_id for scan in scans_to_delete],
            )
            total_deleted_results += deleted_results
            total_deleted_scans += deleted_scans

        if total_deleted_scans > 0:
            db.commit()
            logger.info(
                "Cleanup complete for '%s': deleted %d scans, %d results.",
                universe_key,
                total_deleted_scans,
                total_deleted_results,
            )

    except Exception as exc:  # noqa: BLE001
        if is_corruption_error(exc):
            logger.critical(
                "DATABASE CORRUPTION in cleanup_old_scans: %s — inspect the database and "
                "restore from backup or rerun migrations as appropriate",
                exc,
            )
        else:
            logger.error("Error cleaning up old scans: %s", exc, exc_info=True)
        safe_rollback(db)


def compute_industry_peer_metrics(db: Session, scan_id: str) -> None:
    """Compute aggregate metrics for each industry group in a scan.

    Replaces the scan's cached rows, so a retry converges on the current results.
    """
    from sqlalchemy import func

    from app.infra.db.composite_rank import composite_rank_order
    from app.models.industry import IBDGroupPeerCache

    try:
        ranked = db.query(
            ScanResult.ibd_industry_group,
            ScanResult.symbol,
            ScanResult.composite_score,
            func.row_number().over(
                partition_by=ScanResult.ibd_industry_group,
                order_by=composite_rank_order(ScanResult),
            ).label("group_rank"),
        ).filter(
            ScanResult.scan_id == scan_id,
            ScanResult.ibd_industry_group.isnot(None),
        ).subquery()
        top_by_group = {
            row.ibd_industry_group: row
            for row in db.query(ranked).filter(ranked.c.group_rank == 1)
        }
        groups = db.query(
            ScanResult.ibd_industry_group,
            func.count(ScanResult.symbol).label("total_stocks"),
            func.avg(ScanResult.rs_rating_1m).label("avg_rs_1m"),
            func.avg(ScanResult.rs_rating_3m).label("avg_rs_3m"),
            func.avg(ScanResult.rs_rating_12m).label("avg_rs_12m"),
            func.avg(ScanResult.minervini_score).label("avg_minervini_score"),
            func.avg(ScanResult.composite_score).label("avg_composite_score"),
        ).filter(
            ScanResult.scan_id == scan_id,
            ScanResult.ibd_industry_group.isnot(None),
        ).group_by(
            ScanResult.ibd_industry_group
        ).all()

        db.query(IBDGroupPeerCache).filter(
            IBDGroupPeerCache.scan_id == scan_id
        ).delete(synchronize_session=False)
        for group in groups:
            top = top_by_group.get(group.ibd_industry_group)
            cache = IBDGroupPeerCache(
                scan_id=scan_id,
                industry_group=group.ibd_industry_group,
                total_stocks=group.total_stocks,
                avg_rs_1m=group.avg_rs_1m,
                avg_rs_3m=group.avg_rs_3m,
                avg_rs_12m=group.avg_rs_12m,
                avg_minervini_score=group.avg_minervini_score,
                avg_composite_score=group.avg_composite_score,
                top_symbol=top.symbol if top else None,
                top_score=top.composite_score if top else None,
            )
            db.add(cache)

        db.commit()
    except Exception as exc:  # noqa: BLE001
        if is_corruption_error(exc):
            logger.critical(
                "DATABASE CORRUPTION in compute_industry_peer_metrics: %s — inspect the "
                "database and restore from backup or rerun migrations as appropriate",
                exc,
            )
        else:
            logger.error("Error computing peer metrics: %s", exc, exc_info=True)
        safe_rollback(db)


def _log_setup_engine_distribution(db: Session, scan_id: str) -> None:
    """Log setup-engine score distribution for observability."""
    try:
        from sqlalchemy import select
        from app.infra.db.portability import json_number, json_text

        score_expr = json_number(
            ScanResult.details,
            ("setup_engine", "setup_score"),
            bind_or_session=db,
        )
        ready_expr = json_text(
            ScanResult.details,
            ("setup_engine", "setup_ready"),
            bind_or_session=db,
        )

        scores_rows = db.execute(
            select(
                score_expr,
                ready_expr,
            ).where(
                ScanResult.scan_id == scan_id,
                score_expr.isnot(None),
            )
        ).all()

        if not scores_rows:
            return

        scores = [float(row[0]) for row in scores_rows if row[0] is not None]
        if not scores:
            return

        ready_count = sum(1 for row in scores_rows if row[1] in (True, 1, "true", "1"))
        scores_sorted = sorted(scores)
        n = len(scores_sorted)
        median = (
            scores_sorted[n // 2]
            if n % 2 == 1
            else (scores_sorted[n // 2 - 1] + scores_sorted[n // 2]) / 2.0
        )

        logger.info(
            "SE score distribution [%s]: n=%d min=%.1f max=%.1f mean=%.1f median=%.1f ready=%d",
            scan_id,
            n,
            min(scores),
            max(scores),
            sum(scores) / n,
            median,
            ready_count,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("SE distribution telemetry skipped: %s", exc)


def prune_history_of_scan(db: Session, scan_id: str) -> None:
    """Apply retention to the universe key of a scan that just completed."""
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if scan and scan.universe_key:
        cleanup_old_scans(db, scan.universe_key)


def run_post_scan_pipeline(scan_id: str, *, session_factory: SessionFactory) -> None:
    """Post-scan pipeline used by both Celery and local desktop runs."""
    db = session_factory()
    try:
        compute_industry_peer_metrics(db, scan_id)
        _log_setup_engine_distribution(db, scan_id)
        prune_history_of_scan(db, scan_id)
        try:
            from app.tasks.cache_tasks import prewarm_chart_cache_for_scan

            prewarm_chart_cache_for_scan.delay(scan_id, top_n=50)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chart cache warming failed: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.error("Post-scan pipeline error for %s: %s", scan_id, exc, exc_info=True)
    finally:
        db.close()


def run_bulk_scan_via_use_case(
    task_instance,
    scan_id: str,
    symbol_list: list[str],
    criteria: dict | None,
    *,
    session_factory: SessionFactory,
):
    """Run a scan via the use-case path without importing Celery task modules."""
    from app.infra.db.uow import SqlUnitOfWork
    from app.infra.tasks.cancellation import DbCancellationToken
    from app.infra.tasks.progress_sink import CeleryProgressSink
    from app.use_cases.scanning.run_bulk_scan import RunBulkScanCommand
    from app.wiring.bootstrap import get_run_bulk_scan_use_case

    progress = CeleryProgressSink(task_instance)
    cancel = DbCancellationToken(session_factory, scan_id)

    try:
        uow = SqlUnitOfWork(session_factory)
        use_case = get_run_bulk_scan_use_case()
        cmd = RunBulkScanCommand(
            scan_id=scan_id,
            symbols=symbol_list,
            criteria=criteria or {},
            chunk_size=settings.scan_usecase_chunk_size,
            correlation_id=task_instance.request.id,
        )
        result = use_case.execute(uow, cmd, progress, cancel)
    except Exception:
        logger.error("Fatal error in use case scan %s", scan_id, exc_info=True)
        raise
    finally:
        cancel.close()

    if result.status == "completed":
        run_post_scan_pipeline(scan_id, session_factory=session_factory)

    return {
        "scan_id": result.scan_id,
        "completed": result.total_scanned,
        "passed": result.passed,
        "failed": result.failed,
        "status": result.status,
        "scan_path": "use_case",
    }

"""Social run retention.

Every social run keeps its snapshots and work manifest (megabytes per run), so
``social_*`` tables only grow. ``prune_social_runs`` deletes failed runs, and
optionally old published runs, that nothing references.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, exists, func, or_, select
from sqlalchemy.orm import Session

from app.infra.db.models.social_analysis import SocialRunWork, SocialThemeDecision
from app.infra.db.models.social_signals import (
    SocialSignalRun,
    SocialSignalRunPointer,
    SocialSignalSnapshot,
    _lock_registry,
)
from app.models.theme import ThemeMention

# The pointer serves the published run. Mentions and decisions are theme and
# association history that outlives the run, so a run they name stays.
_UNREFERENCED = ~or_(
    exists().where(SocialSignalRunPointer.run_id == SocialSignalRun.id),
    exists().where(ThemeMention.social_run_id == SocialSignalRun.id),
    exists().where(SocialThemeDecision.run_id == SocialSignalRun.id),
)


@dataclass(frozen=True)
class SocialRunPruneReport:
    dry_run: bool
    failed_run_ids: tuple[str, ...]
    published_run_ids: tuple[str, ...]
    # Child rows deleted with the runs.
    snapshot_rows: int
    work_rows: int


def prune_social_runs(
    session: Session,
    *,
    keep_failed_days: int = 7,
    keep_published_runs: int | None = None,
    dry_run: bool = True,
) -> SocialRunPruneReport:
    """Delete, or only report when ``dry_run``, unreferenced social runs.

    Failed runs go once older than ``keep_failed_days``. Published runs go
    beyond the newest ``keep_published_runs``; None keeps every published run.
    A run the pointer, a theme mention or a theme decision references always
    stays. The caller commits or rolls back.
    """
    if keep_failed_days < 0 or (keep_published_runs or 0) < 0:
        raise ValueError("retention windows must be >= 0")
    if not dry_run:
        # Publication moves the pointer, writes mentions and decisions, and
        # changes run status only under this lock, so no reference appears
        # between the check below and the deletes. Held until commit.
        _lock_registry(session)

    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_failed_days)
    failed_run_ids = tuple(
        session.scalars(
            select(SocialSignalRun.id)
            .where(
                SocialSignalRun.status == "failed",
                SocialSignalRun.created_at < cutoff,
                _UNREFERENCED,
            )
            .order_by(SocialSignalRun.id)
        )
    )
    published_run_ids: tuple[str, ...] = ()
    if keep_published_runs is not None:
        # Publication refuses a run older than the pointer's, so creation
        # order is publication order.
        beyond_newest = (
            select(SocialSignalRun.id)
            .where(SocialSignalRun.status == "published")
            .order_by(SocialSignalRun.created_at.desc(), SocialSignalRun.id.desc())
            .offset(keep_published_runs)
        )
        published_run_ids = tuple(
            session.scalars(
                select(SocialSignalRun.id)
                .where(SocialSignalRun.id.in_(beyond_newest), _UNREFERENCED)
                .order_by(SocialSignalRun.id)
            )
        )

    run_ids = failed_run_ids + published_run_ids
    snapshot_rows = work_rows = 0
    if run_ids:
        snapshot_rows, work_rows = (
            session.scalar(select(func.count()).select_from(table).where(table.c.run_id.in_(run_ids)))
            for table in (SocialSignalSnapshot.__table__, SocialRunWork.__table__)
        )
        if not dry_run:
            # Core table deletes: the ORM guards in social_signals.py refuse
            # ORM deletes of run history, and retention is the one path that
            # removes it. Children first, since every FK is ON DELETE RESTRICT.
            for table in (SocialSignalSnapshot.__table__, SocialRunWork.__table__):
                session.execute(delete(table).where(table.c.run_id.in_(run_ids)))
            runs = SocialSignalRun.__table__
            session.execute(delete(runs).where(runs.c.id.in_(run_ids), _UNREFERENCED))
    return SocialRunPruneReport(
        dry_run=dry_run,
        failed_run_ids=failed_run_ids,
        published_run_ids=published_run_ids,
        snapshot_rows=snapshot_rows,
        work_rows=work_rows,
    )

"""Social run retention.

Every social run keeps its snapshots and work manifest (megabytes per run), so
``social_*`` tables only grow. ``prune_social_runs`` deletes failed runs, and
optionally old published runs, that nothing references or still reads.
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
from app.infra.db.repositories.social_refresh_support import RETAINED_EVIDENCE
from app.infra.db.repositories.social_signal_writer import collection_progress_run_ids
from app.models.theme import ThemeMention

# Runs scoring can read stay whatever the window, so a shorter default would
# state a retention that never applies.
DEFAULT_KEEP_FAILED_DAYS = RETAINED_EVIDENCE.days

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


def _candidates(session: Session, *where):
    return session.execute(
        select(SocialSignalRun.id, SocialSignalRun.provider, SocialSignalRun.source_outcomes_json)
        .where(*where)
        .order_by(SocialSignalRun.id)
    ).all()


def prune_social_runs(
    session: Session,
    *,
    keep_failed_days: int = DEFAULT_KEEP_FAILED_DAYS,
    keep_published_runs: int | None = None,
    dry_run: bool = True,
) -> SocialRunPruneReport:
    """Delete, or only report when ``dry_run``, social runs nothing needs.

    Failed runs go once closed more than ``keep_failed_days`` ago. Published
    runs go beyond the newest ``keep_published_runs``; None keeps every
    published run. Whatever the windows, a run stays while the pointer, a
    theme mention or a theme decision references it, while scoring can read
    it, or while it holds a source's collection progress. The caller commits
    or rolls back.
    """
    if keep_failed_days < 0 or (keep_published_runs or 0) < 0:
        raise ValueError("retention windows must be >= 0")
    if not dry_run:
        # Publication moves the pointer, writes mentions and decisions, and
        # changes run status, and a new run is created, only under this lock,
        # so nothing starts needing a run between the checks below and the
        # deletes. Held until commit.
        _lock_registry(session)

    now = datetime.now(timezone.utc)
    run = SocialSignalRun
    # Scoring as of a moment reads every run created within RETAINED_EVIDENCE
    # before it: now for the next refresh, and its own creation for an open
    # generation (staging, publication) and the published one (evidence page).
    anchors = session.scalars(
        select(run.created_at).where(
            or_(run.status.in_(("running", "staged")), run.id.in_(select(SocialSignalRunPointer.run_id)))
        )
    ).all()
    unread = ~or_(
        run.created_at >= now - RETAINED_EVIDENCE,
        *(run.created_at.between(at - RETAINED_EVIDENCE, at) for at in anchors),
    )
    closed_at = func.coalesce(run.completed_at, run.created_at)
    failed = _candidates(
        session,
        run.status == "failed",
        closed_at < now - timedelta(days=keep_failed_days),
        unread,
        _UNREFERENCED,
    )
    published = []
    if keep_published_runs is not None:
        # Publication refuses a run older than the pointer's, so creation
        # order is publication order.
        beyond_newest = (
            select(run.id)
            .where(run.status == "published")
            .order_by(run.created_at.desc(), run.id.desc())
            .offset(keep_published_runs)
        )
        published = _candidates(session, run.id.in_(beyond_newest), unread, _UNREFERENCED)
    # A source resumes collection from its newest initial read and its newest
    # read of any intent, held by runs of any status and age.
    sources = {(row.provider, source_id) for row in failed + published for source_id in row.source_outcomes_json}
    in_use = set().union(*(collection_progress_run_ids(session, source_id, provider) for provider, source_id in sources))
    failed_run_ids = tuple(row.id for row in failed if row.id not in in_use)
    published_run_ids = tuple(row.id for row in published if row.id not in in_use)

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

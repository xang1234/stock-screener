"""Feature run retention, and compaction of the rows that stay.

``stock_feature_daily`` keeps every row of every run (~10k rows of 30-60 kB
for a US run), so it only grows. ``prune_feature_runs`` deletes runs nothing
references; ``backfill_compact_table_details`` rewrites rows whose derived
columns predate ``table_details()`` stripping the screener copy of the setup
payload, or predate the typed hot columns (20261013_0066).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, exists, func, or_, select, tuple_, update
from sqlalchemy.orm import Session

from app.domain.feature_store.models import RunStatus
from app.infra.db.models.feature_store import (
    SETUP_PAYLOAD_KEYS,
    SETUP_PAYLOAD_PATHS,
    FeatureRun,
    FeatureRunPointer,
    StockFeatureDaily,
    derived_details_columns,
)
from app.infra.db.models.options_analytics import OptionsAnalyticsRun
from app.infra.db.portability import json_text
from app.models.scan_result import Scan

# A run's publish lane: its pointer key, or its market for runs whose config
# predates the key.
_UNIVERSE_KEY = func.coalesce(
    json_text(FeatureRun.config_json, ("publish_pointer_key",)),
    json_text(FeatureRun.config_json, ("market",)),
    json_text(FeatureRun.config_json, ("universe", "market")),
    "",
)

# A pointer's row cascades away with its run, unpublishing that snapshot; scans
# and options runs refuse the delete.
_UNREFERENCED = ~or_(
    exists().where(FeatureRunPointer.run_id == FeatureRun.id),
    exists().where(Scan.feature_run_id == FeatureRun.id),
    exists().where(OptionsAnalyticsRun.source_feature_run_id == FeatureRun.id),
)


@dataclass(frozen=True)
class FeatureRunPruneReport:
    dry_run: bool
    failed_run_ids: tuple[int, ...]
    published_run_ids: tuple[int, ...]
    # stock_feature_daily rows deleted with the runs.
    feature_rows: int


def prune_feature_runs(
    session: Session,
    *,
    keep_published_per_universe: int | None = 14,
    keep_failed_days: int = 7,
    dry_run: bool = True,
) -> FeatureRunPruneReport:
    """Delete, or only report when ``dry_run``, unreferenced feature runs.

    Failed runs go once older than ``keep_failed_days``. Published runs go
    beyond the newest ``keep_published_per_universe`` sessions of their
    universe; None keeps every published run. A run that a pointer, scan or
    options run references always stays. Rows and universe symbols cascade
    with their run. The caller commits or rolls back.
    """
    if keep_failed_days < 0 or (keep_published_per_universe or 0) < 0:
        raise ValueError("retention windows must be >= 0")
    if not dry_run:
        # Hold the pointers until commit, so none moves onto a run between the
        # reference check and the delete and cascades away with it.
        session.execute(select(FeatureRunPointer.key).with_for_update()).all()

    cutoff = datetime.now(timezone.utc) - timedelta(days=keep_failed_days)
    failed_run_ids = tuple(
        session.scalars(
            select(FeatureRun.id)
            .where(
                FeatureRun.status == RunStatus.FAILED.value,
                FeatureRun.created_at < cutoff,
                _UNREFERENCED,
            )
            .order_by(FeatureRun.id)
        )
    )
    published_run_ids: tuple[int, ...] = ()
    if keep_published_per_universe is not None:
        ranked = (
            select(
                FeatureRun.id,
                func.row_number()
                .over(
                    partition_by=_UNIVERSE_KEY,
                    order_by=(FeatureRun.as_of_date.desc(), FeatureRun.id.desc()),
                )
                .label("newest"),
            )
            .where(FeatureRun.status == RunStatus.PUBLISHED.value)
            .subquery()
        )
        published_run_ids = tuple(
            session.scalars(
                select(FeatureRun.id)
                .join(ranked, ranked.c.id == FeatureRun.id)
                .where(ranked.c.newest > keep_published_per_universe, _UNREFERENCED)
                .order_by(FeatureRun.id)
            )
        )

    run_ids = failed_run_ids + published_run_ids
    feature_rows = 0
    if run_ids:
        feature_rows = session.scalar(
            select(func.count())
            .select_from(StockFeatureDaily)
            .where(StockFeatureDaily.run_id.in_(run_ids))
        )
        if not dry_run:
            session.execute(
                delete(FeatureRun)
                .where(FeatureRun.id.in_(run_ids), _UNREFERENCED)
                .execution_options(synchronize_session=False)
            )
    return FeatureRunPruneReport(
        dry_run=dry_run,
        failed_run_ids=failed_run_ids,
        published_run_ids=published_run_ids,
        feature_rows=feature_rows,
    )


# Rows written before 20261013_0066, or before table_details() stripped the
# screener copy of the setup payload.
_STALE_DERIVED_COLUMNS = or_(
    StockFeatureDaily.hot_fields_stored.is_(None),
    *(
        json_text(StockFeatureDaily.table_details_json, (*path, key)).isnot(None)
        for path in SETUP_PAYLOAD_PATHS
        for key in SETUP_PAYLOAD_KEYS
    ),
)


def backfill_compact_table_details(
    session: Session, *, batch_size: int = 500, dry_run: bool = True
) -> int:
    """Recompute the derived columns of every row ``_STALE_DERIVED_COLUMNS``
    flags; return how many rows it rewrote, or would rewrite when ``dry_run``.

    Commits after each batch of ``batch_size`` rows, so the rewrite holds no
    long transaction and a rerun resumes where an interrupted one stopped.
    """
    if dry_run:
        return session.scalar(
            select(func.count()).select_from(StockFeatureDaily).where(_STALE_DERIVED_COLUMNS)
        )
    key = tuple_(StockFeatureDaily.run_id, StockFeatureDaily.symbol)
    rewritten, after = 0, None
    while True:
        query = select(
            StockFeatureDaily.run_id, StockFeatureDaily.symbol, StockFeatureDaily.details_json
        ).where(_STALE_DERIVED_COLUMNS)
        if after is not None:
            query = query.where(key > tuple_(*after))
        # Locked until the batch commits: a details_json rewrite in between
        # (group enrichment) would land under a copy derived from the old one.
        rows = session.execute(
            query.order_by(StockFeatureDaily.run_id, StockFeatureDaily.symbol)
            .limit(batch_size)
            .with_for_update()
        ).all()
        if not rows:
            return rewritten
        # Bulk updates skip the mapper events, so they set every derived column.
        session.execute(
            update(StockFeatureDaily),
            [
                {"run_id": run_id, "symbol": symbol, **derived_details_columns(details)}
                for run_id, symbol, details in rows
            ],
        )
        session.commit()
        rewritten += len(rows)
        after = rows[-1][:2]

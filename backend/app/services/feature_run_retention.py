"""Feature run retention, and compaction of the rows that stay.

``stock_feature_daily`` keeps every row of every run (~10k rows of 30-60 kB
for a US run), so it only grows. ``prune_feature_runs`` deletes runs nothing
references; ``backfill_compact_table_details`` rewrites rows whose derived
columns predate ``table_details()`` stripping the setup payload and screener
breakdowns, or predate the typed hot columns (20261013_0066);
``dedupe_setup_details`` drops the screener copy of the setup payload that
older ``details_json`` rows still carry; ``compact_historical_feature_details``
cuts the ``details_json`` of cold runs down to ``table_details()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, exists, func, or_, select, tuple_, update
from sqlalchemy.orm import Session

from app.domain.feature_store.models import RunStatus
from app.infra.db.models.feature_store import (
    SETUP_PAYLOAD_KEYS,
    FeatureRun,
    FeatureRunPointer,
    StockFeatureDaily,
    derived_details_columns,
    table_details,
)
from app.infra.db.models.options_analytics import OptionsAnalyticsRun
from app.infra.db.portability import json_has, json_text
from app.models.scan_result import Scan

# A run's publish lane: its pointer key, or its market for runs whose config
# predates the key.
_UNIVERSE_KEY = func.coalesce(
    json_text(FeatureRun.config_json, ("publish_pointer_key",)),
    json_text(FeatureRun.config_json, ("market",)),
    json_text(FeatureRun.config_json, ("universe", "market")),
    "",
)

# Runs read in full: a pointer's is the live snapshot, and a scan's feeds its
# setup drawer and explain views.
_POINTED_OR_SCANNED = or_(
    exists().where(FeatureRunPointer.run_id == FeatureRun.id),
    exists().where(Scan.feature_run_id == FeatureRun.id),
)

# A pointer's row cascades away with its run, unpublishing that snapshot; scans
# and options runs refuse the delete.
_UNREFERENCED = ~or_(
    _POINTED_OR_SCANNED,
    exists().where(OptionsAnalyticsRun.source_feature_run_id == FeatureRun.id),
)


def _published_newest_first():
    """Published runs, each numbered ``newest`` from 1 within its universe."""
    return (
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
        ranked = _published_newest_first()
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


def _has_stripped_keys(column):
    """True where ``column`` holds a key ``table_details()`` drops."""
    return or_(
        json_has(column, ("details",)),
        *(json_has(column, ("setup_engine", key)) for key in SETUP_PAYLOAD_KEYS),
    )


# Rows written before 20261013_0066, or before table_details() stripped the
# setup payload or the screener breakdowns.
_STALE_DERIVED_COLUMNS = or_(
    StockFeatureDaily.hot_fields_stored.is_(None),
    _has_stripped_keys(StockFeatureDaily.table_details_json),
)

# Before ScanResultAssembler kept the setup payload once, at ``setup_engine``,
# it also left it in the setup_engine screener's own details.
_SCREENER_SETUP_COPY = ("details", "screeners", "setup_engine", "details", "setup_engine")
_HAS_SCREENER_SETUP_COPY = json_has(StockFeatureDaily.details_json, _SCREENER_SETUP_COPY)


def backfill_compact_table_details(
    session: Session, *, batch_size: int = 500, dry_run: bool = True
) -> int:
    """Recompute the derived columns of every row ``_STALE_DERIVED_COLUMNS``
    flags; return how many rows it rewrote, or would rewrite when ``dry_run``."""
    return _rewrite_in_batches(
        session,
        _STALE_DERIVED_COLUMNS,
        derived_details_columns,
        batch_size=batch_size,
        dry_run=dry_run,
    )


def dedupe_setup_details(
    session: Session, *, batch_size: int = 500, dry_run: bool = True
) -> int:
    """Drop the screener copy of the setup payload from every ``details_json``
    that still has one, promoting it to ``setup_engine`` where that is missing;
    return how many rows it rewrote, or would rewrite when ``dry_run``."""
    return _rewrite_in_batches(
        session,
        _HAS_SCREENER_SETUP_COPY,
        _deduped_columns,
        batch_size=batch_size,
        dry_run=dry_run,
    )


def compact_historical_feature_details(
    session: Session, *, keep_full_days: int = 14, batch_size: int = 500, dry_run: bool = True
) -> int:
    """Cut ``details_json`` down to ``table_details()`` on the rows of cold runs;
    return how many rows it rewrote, or would rewrite when ``dry_run``.

    A cold run is published, as of a session more than ``keep_full_days`` ago,
    not its universe's newest, and referenced by no pointer or scan. Its rows
    lose the setup explain/candidates and the screener breakdowns, keeping the
    VCP base count as ``vcp_num_bases``; every other key, which validation,
    the Matrix, breadth and options read, stays.
    """
    if keep_full_days < 0:
        raise ValueError("retention windows must be >= 0")
    cutoff = datetime.now(timezone.utc).date() - timedelta(days=keep_full_days)
    ranked = _published_newest_first()
    cold_runs = (
        select(FeatureRun.id)
        .join(ranked, ranked.c.id == FeatureRun.id)
        .where(ranked.c.newest > 1, FeatureRun.as_of_date < cutoff, ~_POINTED_OR_SCANNED)
    )
    return _rewrite_in_batches(
        session,
        and_(
            StockFeatureDaily.run_id.in_(cold_runs),
            _has_stripped_keys(StockFeatureDaily.details_json),
        ),
        _compacted_columns,
        batch_size=batch_size,
        dry_run=dry_run,
    )


def _compacted_columns(details) -> dict:
    """``table_details(details)``, first promoting the screener copy of the
    setup payload where ``setup_engine`` lacks one, as the dedupe does."""
    screener_copy = details
    for key in _SCREENER_SETUP_COPY:
        screener_copy = screener_copy.get(key) if isinstance(screener_copy, dict) else None
    if isinstance(screener_copy, dict) and not isinstance(details.get("setup_engine"), dict):
        details = {**details, "setup_engine": screener_copy}
    compact = table_details(details)
    return {"details_json": compact, **derived_details_columns(compact)}


def _deduped_columns(details: dict) -> dict:
    screeners = details["details"]["screeners"]
    screener = screeners["setup_engine"]
    screener_details = dict(screener["details"])
    payload = screener_details.pop("setup_engine")
    deduped = {
        **details,
        "details": {
            **details["details"],
            "screeners": {**screeners, "setup_engine": {**screener, "details": screener_details}},
        },
    }
    if not isinstance(deduped.get("setup_engine"), dict):
        deduped["setup_engine"] = payload
    return {"details_json": deduped, **derived_details_columns(deduped)}


def _rewrite_in_batches(session: Session, where, columns, *, batch_size: int, dry_run: bool) -> int:
    """Set ``columns(details_json)`` on every row ``where`` matches.

    Commits after each batch of ``batch_size`` rows, so the rewrite holds no
    long transaction and a rerun resumes where an interrupted one stopped.
    """
    if dry_run:
        return session.scalar(select(func.count()).select_from(StockFeatureDaily).where(where))
    key = tuple_(StockFeatureDaily.run_id, StockFeatureDaily.symbol)
    rewritten, after = 0, None
    while True:
        query = select(
            StockFeatureDaily.run_id, StockFeatureDaily.symbol, StockFeatureDaily.details_json
        ).where(where)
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
                {"run_id": run_id, "symbol": symbol, **columns(details)}
                for run_id, symbol, details in rows
            ],
        )
        session.commit()
        rewritten += len(rows)
        after = rows[-1][:2]

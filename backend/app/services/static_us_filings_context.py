"""SEC 8-K events, FINRA short interest and SEC fails-to-deliver for the US static site.

``sync_static_us_filings_context`` fills the tables before a static build and
never aborts on one symbol's upstream error. ``build_public_stock_filings_context``
reads them back, in a few bulk queries, into the public fields each static
chart payload carries.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.infra.db.models.feature_store import FeatureRunPointer, StockFeatureDaily
from app.models.sec_8k_event import Sec8kEvent
from app.models.short_interest import SecFtdHistory, ShortInterestHistory
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.schemas.short_interest import SecFtdPoint, ShortInterestPoint
from app.services.sec_8k_service import (
    SecCikNotFoundError,
    SecUpstreamError,
    get_sec_user_agent,
    sync_symbol_8k_events,
)
from app.services.sec_8k_taxonomy import EVENT_TYPE_LABELS
from app.services.short_interest_service import (
    ShortInterestUpstreamError,
    is_finra_configured,
    short_interest_summary,
    sync_sec_ftd_period,
    sync_symbol_short_interest,
)

logger = logging.getLogger(__name__)

# SEC posts each half-month fails-to-deliver file about two weeks after it closes.
SEC_FTD_RELEASE_LAG_DAYS = 20
# Stop calling a provider after this many upstream failures in a row: it is down,
# and each failure can cost a 30 s timeout.
MAX_CONSECUTIVE_UPSTREAM_FAILURES = 5
_QUERY_CHUNK = 500


def recent_sec_ftd_period(reference_date: date) -> tuple[int, int, str]:
    """The newest half-month SEC fails-to-deliver period likely published by ``reference_date``."""
    day = reference_date - timedelta(days=SEC_FTD_RELEASE_LAG_DAYS)
    return day.year, day.month, "a" if day.day <= 15 else "b"


def previous_sec_ftd_period(year: int, month: int, half: str) -> tuple[int, int, str]:
    if half == "b":
        return year, month, "a"
    return (year - 1, 12, "b") if month == 1 else (year, month - 1, "b")


def top_static_us_symbols(db: Session, limit: int) -> list[str]:
    """The best-ranked symbols of the latest published US feature run, else the largest US caps."""
    pointer = db.get(FeatureRunPointer, "latest_published_market:US")
    if pointer is not None:
        symbols = [
            symbol
            for (symbol,) in db.query(StockFeatureDaily.symbol)
            .filter(StockFeatureDaily.run_id == pointer.run_id)
            .order_by(StockFeatureDaily.composite_score.desc().nulls_last(), StockFeatureDaily.symbol)
            .limit(limit)
        ]
        if symbols:
            return symbols
    return [
        symbol
        for (symbol,) in db.query(StockFundamental.symbol)
        .join(StockUniverse, StockUniverse.symbol == StockFundamental.symbol)
        .filter(StockUniverse.market == "US", StockUniverse.is_active.is_(True))
        .order_by(StockFundamental.market_cap_usd.desc().nulls_last(), StockFundamental.symbol)
        .limit(limit)
    ]


def sync_static_us_filings_context(
    db: Session,
    symbols: Sequence[str],
    *,
    as_of_date: date | None = None,
    sec_limit: int = 10,
    short_limit: int = 12,
    max_symbols: int = 200,
) -> dict[str, Any]:
    """Refresh 8-K events, FTDs and FINRA short interest for up to ``max_symbols`` symbols.

    Skips a source whose credentials are unset. One symbol's upstream error is
    logged and counted, never raised; a provider is abandoned after
    ``MAX_CONSECUTIVE_UPSTREAM_FAILURES`` failures in a row.
    """
    targets = list(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))[:max_symbols]
    summary: dict[str, Any] = {
        "symbols_targeted": len(targets),
        "sec_configured": bool(get_sec_user_agent()),
        "finra_configured": is_finra_configured(),
        "sec_8k_synced": 0,
        "sec_8k_errors": 0,
        "short_interest_synced": 0,
        "short_interest_errors": 0,
        "ftd_rows_synced": 0,
        "ftd_period": None,
    }

    def each_symbol(label, sync, errors: tuple[type[Exception], ...], ok_key, error_key):
        streak = 0
        for symbol in targets:
            try:
                sync(symbol)
            except SecCikNotFoundError:
                streak = 0  # SEC answered; the symbol simply has no filer
                summary[error_key] += 1
            except errors as exc:
                db.rollback()
                summary[error_key] += 1
                streak += 1
                logger.warning("%s sync failed for %s: %s", label, symbol, exc)
                if streak >= MAX_CONSECUTIVE_UPSTREAM_FAILURES:
                    logger.warning("%s: %d failures in a row; skipping the rest", label, streak)
                    return
            else:
                streak = 0
                summary[ok_key] += 1

    if summary["sec_configured"] and targets:
        each_symbol(
            "SEC 8-K",
            lambda symbol: sync_symbol_8k_events(db, symbol, limit=sec_limit),
            (SecUpstreamError,),
            "sec_8k_synced",
            "sec_8k_errors",
        )
        period = recent_sec_ftd_period(as_of_date or datetime.now(UTC).date())
        for candidate in (period, previous_sec_ftd_period(*period)):
            try:
                summary["ftd_rows_synced"] = sync_sec_ftd_period(db, *candidate, symbols=set(targets))
            except ShortInterestUpstreamError as exc:
                db.rollback()
                logger.warning("SEC FTD sync failed for %04d%02d%s: %s", *candidate, exc)
                continue
            summary["ftd_period"] = "%04d%02d%s" % candidate
            break
    if summary["finra_configured"] and targets:
        each_symbol(
            "FINRA short interest",
            lambda symbol: sync_symbol_short_interest(db, symbol, limit=short_limit),
            (ShortInterestUpstreamError,),
            "short_interest_synced",
            "short_interest_errors",
        )
    return summary


def _rows_by_symbol(db: Session, query_for, symbols: list[str], per_symbol: int) -> dict[str, list]:
    """``query_for(chunk)`` rows grouped by symbol, keeping the first ``per_symbol`` of each."""
    grouped: dict[str, list] = defaultdict(list)
    for start in range(0, len(symbols), _QUERY_CHUNK):
        for row in query_for(symbols[start : start + _QUERY_CHUNK]):
            # ponytail: trims per symbol in Python; a ROW_NUMBER() window if tables grow large
            if len(grouped[row.symbol]) < per_symbol:
                grouped[row.symbol].append(row)
    return grouped


def _public_event(event: Sec8kEvent) -> dict[str, Any]:
    return {
        "accession_number": event.accession_number,
        "form": event.form,
        "filed_date": event.filed_date.isoformat(),
        "primary_event_type": event.primary_event_type,
        "primary_label": EVENT_TYPE_LABELS.get(event.primary_event_type, event.primary_event_type),
        "item_codes": list(event.item_codes or []),
        "filing_url": event.filing_url,
    }


def build_public_stock_filings_context(
    db: Session,
    symbols: Sequence[str],
    *,
    max_8k: int = 5,
    max_short: int = 12,
    max_ftd: int = 30,
) -> dict[str, dict[str, Any]]:
    """Per symbol: ``sec_events`` (claimable 8-Ks, newest first) and ``short_interest``.

    ``short_interest`` holds a ``summary`` (FINRA, else the fundamentals
    snapshot) and oldest-first ``history`` / ``ftd_history`` for charting. Keys
    without data are left out, and so are symbols with neither.
    """
    wanted = list(dict.fromkeys(s.strip().upper() for s in symbols if s and s.strip()))
    events = _rows_by_symbol(
        db,
        lambda chunk: db.query(Sec8kEvent)
        .filter(Sec8kEvent.symbol.in_(chunk), Sec8kEvent.is_claimable.is_(True))
        .order_by(Sec8kEvent.symbol, Sec8kEvent.filed_date.desc(), Sec8kEvent.accession_number.desc()),
        wanted,
        max_8k,
    )
    reports = _rows_by_symbol(
        db,
        lambda chunk: db.query(ShortInterestHistory)
        .filter(ShortInterestHistory.symbol.in_(chunk))
        .order_by(ShortInterestHistory.symbol, ShortInterestHistory.settlement_date.desc()),
        wanted,
        max_short,
    )
    fails = _rows_by_symbol(
        db,
        lambda chunk: db.query(SecFtdHistory)
        .filter(SecFtdHistory.symbol.in_(chunk))
        .order_by(SecFtdHistory.symbol, SecFtdHistory.settlement_date.desc()),
        wanted,
        max_ftd,
    )
    snapshots = _rows_by_symbol(
        db,
        lambda chunk: db.query(
            StockFundamental.symbol,
            StockFundamental.short_interest,
            StockFundamental.short_float,
            StockFundamental.short_ratio,
            StockFundamental.shares_outstanding,
        ).filter(StockFundamental.symbol.in_(chunk)),
        wanted,
        1,
    )

    context: dict[str, dict[str, Any]] = {}
    for symbol in wanted:
        entry: dict[str, Any] = {}
        if events.get(symbol):
            entry["sec_events"] = [_public_event(event) for event in events[symbol]]
        history = reports.get(symbol, [])
        snapshot = (snapshots.get(symbol) or [None])[0]
        short: dict[str, Any] = {}
        summary = short_interest_summary(history[0] if history else None, snapshot)
        if summary.source != "none":
            short["summary"] = summary.model_dump(mode="json")
        if history:
            short["history"] = [
                ShortInterestPoint.model_validate(row, from_attributes=True).model_dump(mode="json")
                for row in reversed(history)
            ]
        if fails.get(symbol):
            short["ftd_history"] = [
                SecFtdPoint.model_validate(row, from_attributes=True).model_dump(mode="json")
                for row in reversed(fails[symbol])
            ]
        if short:
            entry["short_interest"] = short
        if entry:
            context[symbol] = entry
    return context

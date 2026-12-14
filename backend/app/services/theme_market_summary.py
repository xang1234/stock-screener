"""Per-market price summaries of every theme in a published generation.

Computed once, when the generation publishes, and read back as stored rows. The
math is the market-confirmation read's (theme_market_confirmation): today's
members replayed over the sessions ending on the latest completed scan's date,
or on the last completed session without a scan; ``adj_close`` returns in
percent and relative returns in percentage points. It never reads a partial
bar and never calls a provider. Each market costs one price query and one scan
query, whatever the theme count. ``priced_count`` counts the members with a
valid price on ``as_of_date``.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable
from datetime import datetime, timezone
from statistics import median
from uuid import UUID

from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session

from app.config import settings
from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.models.scan_result import Scan
from app.models.theme_history import EconomicThemeMarketSummary as Summary
from app.services import redis_pool
from app.services.economic_theme_read_service import EconomicThemeReadError
from app.services.theme_market import _scan_symbol, _scan_values, _scan_view
from app.services.theme_market_confirmation import (
    HORIZONS,
    _horizon,
    _metric,
    _prices,
    _sessions,
)
from app.services.theme_research import _exposures_by_security, read_theme_research
from app.utils.datetime_utils import as_aware_utc
from app.wiring.bootstrap import get_market_calendar_service

logger = logging.getLogger(__name__)
_NO_SCAN = "no_completed_market_scan"


def catch_up(session_factory, generation_id: UUID | None = None) -> dict:
    """Capture one generation's missing markets, the serving one by default."""

    with session_factory() as db:
        if generation_id is None:
            authority = db.get(TaxonomyAuthority, 1)
            generation_id = authority.serving_generation_id if authority else None
        if generation_id is None:
            return {"status": "unavailable", "reason": "no_serving_generation"}
        try:
            report = capture_market_summaries(db, generation_id)
        except EconomicThemeReadError as exc:
            return {
                "generation_id": str(generation_id),
                "status": "unavailable",
                "reason": str(exc),
            }
        db.commit()
    status = (
        "captured"
        if report["captured"]
        else ("deferred" if report["deferred"] else "already_captured")
    )
    return {**report, "status": status}


def capture_market_summaries(
    db: Session,
    generation_id: UUID,
    *,
    markets: list[str] | None = None,
    calendar=None,
    now: datetime | None = None,
) -> dict:
    """Store the generation's summaries for each market it lacks. The caller commits."""

    markets = markets or settings.enabled_markets_list
    stored = set(
        db.scalars(
            select(Summary.market).where(Summary.generation_id == generation_id).distinct()
        )
    )
    missing = [market for market in markets if market not in stored]
    report = {
        "generation_id": str(generation_id),
        "captured": [],
        "deferred": [],
        "already_captured": [market for market in markets if market in stored],
    }
    if not missing:
        return report
    research = read_theme_research(db, generation_id)
    calendar = calendar or get_market_calendar_service()
    anchor = as_aware_utc(now or research._published_at() or datetime.now(timezone.utc))
    rows = []
    for market in missing:
        market_rows = _market_rows(db, research.catalog["themes"], market, calendar, anchor)
        if market_rows is None:
            report["deferred"].append(market)
            continue
        report["captured"].append(market)
        rows.extend({"generation_id": generation_id, **row} for row in market_rows)
    if rows:
        dialect = postgresql if db.get_bind().dialect.name == "postgresql" else sqlite
        db.execute(dialect.insert(Summary).values(rows).on_conflict_do_nothing())
    return report


def _completed_scan_as_of(db: Session, market: str, as_of: datetime) -> Scan | None:
    cutoff = as_aware_utc(as_of)
    if db.get_bind().dialect.name == "sqlite":
        cutoff = cutoff.replace(tzinfo=None)
    return (
        db.query(Scan)
        .filter(
            Scan.status == "completed",
            Scan.universe_market == market.upper(),
            Scan.represents_market_view(),
            func.coalesce(Scan.completed_at, Scan.started_at) <= cutoff,
        )
        .order_by(*Scan.newest_first())
        .first()
    )


def _has_active_partial_bars(
    symbols: Iterable[str], market: str, calendar, window: list
) -> bool:
    keys = [f"partial_bar:{symbol.strip().upper()}" for symbol in symbols if symbol]
    if not keys or not redis_pool.is_redis_enabled():
        return False
    client = redis_pool.get_coordination_redis_client()
    if client is None:
        return False
    try:
        raws = client.mget(keys)
    except (RedisError, OSError, RuntimeError) as exc:
        logger.warning(
            "Deferring theme market summary capture for market=%s because partial-bar check failed: %s",
            market,
            exc,
        )
        return True
    first_day, last_day = window[0], window[-1]
    for raw in raws or ():
        if not raw:
            continue
        try:
            marker = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if (
            not isinstance(marker, dict)
            or marker.get("needs_refresh_after_close") is not True
            or (marker.get("market") or market).upper() != market.upper()
        ):
            continue
        ts = marker.get("fetch_timestamp")
        if not ts:
            return True
        try:
            fetched_at = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            session_day = calendar.market_now(market, fetched_at).date()
        except (TypeError, ValueError, AttributeError, KeyError, RuntimeError):
            return True
        if first_day <= session_day <= last_day:
            return True
    return False


def _market_rows(
    db: Session, themes: list[dict], market: str, calendar, anchor: datetime
) -> list[dict] | None:
    scan = _completed_scan_as_of(db, market, anchor)
    scan_view = None if scan is None else _scan_view(scan, market, calendar, anchor)
    sessions = _sessions(calendar, market, scan_view, anchor)
    window = sessions[-HORIZONS[-1] - 1 :] if sessions else None
    benchmark = get_primary_benchmark_symbol(market)
    baskets = {}
    for theme in themes:
        groups = _exposures_by_security(theme.get("constituents"))
        baskets[theme["economic_theme_id"]] = (
            None
            if groups is None
            else [_scan_symbol(group) for group in groups if group["market"] == market]
        )
    listed = sorted({symbol for symbols in baskets.values() for symbol in symbols or [] if symbol})
    if window and _has_active_partial_bars({*listed, benchmark}, market, calendar, window):
        logger.warning(
            "Deferring theme market summary capture for market=%s due to active partial-bar markers",
            market,
        )
        return None
    prices = _prices(db, {*listed, benchmark}, window) if window else {}
    scanned = _scan_values(db, scan, listed)
    out = []
    for theme_id, symbols in baskets.items():
        eligible = None if symbols is None else len(symbols)
        unpublished = None if symbols is not None else "exposures_not_published"
        price_blocked = None if window else "calendar_unavailable"
        members = [prices.get(symbol, {}) for symbol in symbols or []]
        horizons = [
            _horizon(
                length,
                window,
                members,
                prices.get(benchmark, {}),
                eligible,
                unpublished or price_blocked,
                price_blocked,
            )
            for length in HORIZONS
        ]
        relative = [horizon["relative_return"] for horizon in horizons]
        ratings = [
            float(rating)
            for symbol in symbols or []
            if isinstance(rating := scanned.get(symbol, {}).get("rs_rating"), (int, float))
            and not isinstance(rating, bool)
            and math.isfinite(rating)
        ]
        out.append(
            {
                "economic_theme_id": UUID(theme_id),
                "market": market,
                "as_of_date": window[-1] if window else None,
                "benchmark_symbol": benchmark,
                "eligible_count": eligible or 0,
                "priced_count": sum(window[-1] in series for series in members) if window else 0,
                "single_stock": eligible == 1,
                "rel_return_5d": relative[0],
                "rel_return_21d": relative[1],
                "rel_return_63d": relative[2],
                "median_rs_rating": _metric(
                    ratings, eligible, unpublished or (None if scan else _NO_SCAN), median
                )["value"],
                "scan_id": scan.scan_id if scan else None,
                "scan_is_stale": scan_view["is_stale"] if scan_view else None,
                "reason": unpublished
                or (None if eligible else "no_market_members")
                or price_blocked
                or (
                    None
                    if any(value is not None for value in relative)
                    else horizons[0]["reason"] or horizons[0]["benchmark_reason"]
                ),
            }
        )
    return out

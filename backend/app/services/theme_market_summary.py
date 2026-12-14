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

import math
from datetime import datetime, timezone
from statistics import median
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session

from app.config import settings
from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.models.theme_history import EconomicThemeMarketSummary as Summary
from app.services.daily_snapshot_service import latest_completed_scan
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
from app.wiring.bootstrap import get_market_calendar_service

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
    return {**report, "status": "captured" if report["captured"] else "already_captured"}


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
        "captured": missing,
        "already_captured": [market for market in markets if market in stored],
    }
    if not missing:
        return report
    research = read_theme_research(db, generation_id)
    calendar = calendar or get_market_calendar_service()
    now = now or datetime.now(timezone.utc)
    rows = [
        {"generation_id": generation_id, **row}
        for market in missing
        for row in _market_rows(db, research.catalog["themes"], market, calendar, now)
    ]
    if rows:
        dialect = postgresql if db.get_bind().dialect.name == "postgresql" else sqlite
        db.execute(dialect.insert(Summary).values(rows).on_conflict_do_nothing())
    return report


def _market_rows(db: Session, themes: list[dict], market: str, calendar, now: datetime):
    scan = latest_completed_scan(db, market)
    scan_view = None if scan is None else _scan_view(scan, market, calendar, now)
    sessions = _sessions(calendar, market, scan_view, now)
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
    prices = _prices(db, {*listed, benchmark}, window) if window else {}
    scanned = _scan_values(db, scan, listed)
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
        yield {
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

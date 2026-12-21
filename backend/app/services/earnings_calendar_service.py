"""Weekly earnings calendar read from the persisted fundamentals snapshot.

Reads only ``stock_fundamentals.next_earnings_date``; it never calls a
provider, so it behaves the same during and after a trading session.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from ..infra.query.like_pattern import escape_like
from ..models.stock import StockFundamental
from ..models.stock_universe import StockUniverse
from ..models.user_watchlist import UserWatchlist, WatchlistItem
from ..schemas.earnings_calendar import (
    EarningsCalendarDay,
    EarningsCalendarEntry,
    EarningsCalendarResponse,
)

WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI")


def resolve_workweek(
    week_start: date | None, reference_date: date | None = None
) -> tuple[date, date]:
    """Monday..Friday of the week holding the anchor; a weekend anchor rolls to next week."""
    anchor = week_start or reference_date or date.today()
    if anchor.weekday() >= 5:
        anchor += timedelta(days=7 - anchor.weekday())
    monday = anchor - timedelta(days=anchor.weekday())
    return monday, monday + timedelta(days=4)


def _last_surprise_pct(recent_earnings) -> float | None:
    if not isinstance(recent_earnings, list) or not recent_earnings:
        return None
    latest = recent_earnings[0]
    if not isinstance(latest, dict):
        return None
    value = latest.get("surprise_pct")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _sort_key(entry: EarningsCalendarEntry):
    # Largest caps first, unknown caps last, then symbol.
    return (
        entry.market_cap_usd is None,
        -(entry.market_cap_usd or 0),
        entry.market_cap is None,
        -(entry.market_cap or 0),
        entry.symbol,
    )


def get_weekly_earnings_calendar(
    db: Session,
    *,
    week_start: date | None = None,
    market: str | None = None,
    watchlist_id: int | None = None,
    watchlists_only: bool = False,
    search: str | None = None,
    min_market_cap_usd: int | None = None,
    limit_per_day: int = 50,
    reference_date: date | None = None,
) -> EarningsCalendarResponse:
    monday, friday = resolve_workweek(week_start, reference_date)
    market_code = (market or "").strip().upper() or None
    if market_code == "ALL":
        market_code = None

    query = (
        select(
            StockUniverse.symbol,
            StockUniverse.name,
            StockUniverse.market,
            StockUniverse.currency,
            StockUniverse.sector.label("universe_sector"),
            StockUniverse.industry.label("universe_industry"),
            StockUniverse.market_cap.label("universe_market_cap"),
            StockFundamental.next_earnings_date,
            StockFundamental.market_cap,
            StockFundamental.market_cap_usd,
            StockFundamental.sector,
            StockFundamental.industry,
            StockFundamental.eps_next_q,
            StockFundamental.eps_growth_quarterly,
            StockFundamental.sales_growth_qq,
            StockFundamental.eps_rating,
            StockFundamental.recent_earnings,
            StockFundamental.event_calendar_as_of_date,
        )
        .join(StockUniverse, StockUniverse.symbol == StockFundamental.symbol)
        .where(
            StockUniverse.active_filter(),
            StockFundamental.next_earnings_date.between(monday, friday),
        )
    )
    if market_code:
        query = query.where(StockUniverse.market == market_code)
    if watchlist_id is not None:
        query = query.where(
            StockUniverse.symbol.in_(
                select(WatchlistItem.symbol).where(WatchlistItem.watchlist_id == watchlist_id)
            )
        )
    elif watchlists_only:
        query = query.where(StockUniverse.symbol.in_(select(WatchlistItem.symbol)))
    needle = (search or "").strip().lower()
    if needle:
        pattern = f"%{escape_like(needle)}%"
        query = query.where(
            or_(
                func.lower(StockUniverse.symbol).like(pattern, escape="\\"),
                func.lower(func.coalesce(StockUniverse.name, "")).like(pattern, escape="\\"),
            )
        )
    if min_market_cap_usd is not None:
        # A local cap stands in only when it is already in dollars.
        usd_cap = func.coalesce(
            StockFundamental.market_cap_usd,
            case((StockUniverse.currency == "USD", StockFundamental.market_cap)),
        )
        query = query.where(usd_cap >= min_market_cap_usd)

    # ponytail: sorts and groups the whole week in Python; one week of
    # reporters across all markets is a few thousand rows at most.
    by_day: dict[date, list[EarningsCalendarEntry]] = defaultdict(list)
    for row in db.execute(query):
        market_cap = row.market_cap
        universe_cap = row.universe_market_cap
        if market_cap is None and universe_cap is not None and math.isfinite(universe_cap):
            market_cap = int(universe_cap)
        by_day[row.next_earnings_date].append(
            EarningsCalendarEntry(
                symbol=row.symbol,
                name=row.name,
                market=row.market,
                earnings_date=row.next_earnings_date,
                market_cap=market_cap,
                market_cap_usd=row.market_cap_usd,
                currency=row.currency or "USD",
                sector=row.sector or row.universe_sector,
                industry=row.industry or row.universe_industry,
                eps_next_q=row.eps_next_q,
                eps_growth_quarterly=row.eps_growth_quarterly,
                sales_growth_qq=row.sales_growth_qq,
                eps_rating=row.eps_rating,
                last_surprise_pct=_last_surprise_pct(row.recent_earnings),
                event_calendar_as_of_date=row.event_calendar_as_of_date,
            )
        )

    days: list[EarningsCalendarDay] = []
    truncated = False
    for offset, weekday in enumerate(WEEKDAYS):
        day = monday + timedelta(days=offset)
        entries = sorted(by_day.get(day, []), key=_sort_key)
        truncated = truncated or len(entries) > limit_per_day
        days.append(
            EarningsCalendarDay(
                date=day, weekday=weekday, count=len(entries), entries=entries[:limit_per_day]
            )
        )

    shown = {entry.symbol: entry for day in days for entry in day.entries}
    if shown:
        memberships = db.execute(
            select(WatchlistItem.symbol, UserWatchlist.id, UserWatchlist.name)
            .join(UserWatchlist, UserWatchlist.id == WatchlistItem.watchlist_id)
            .where(WatchlistItem.symbol.in_(list(shown)))
            .order_by(UserWatchlist.position, UserWatchlist.id)
        )
        for symbol, list_id, list_name in memberships:
            shown[symbol].watchlist_ids.append(list_id)
            shown[symbol].watchlist_names.append(list_name)

    return EarningsCalendarResponse(
        week_start=monday,
        week_end=friday,
        market=market_code,
        watchlist_id=watchlist_id,
        watchlists_only=watchlists_only,
        total=sum(day.count for day in days),
        truncated=truncated,
        days=days,
    )

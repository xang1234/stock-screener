"""Market confirmation of an economic theme's current constituents.

Every member is the theme's current membership in one market, so the numbers
describe today's basket replayed over recent sessions, not a point-in-time
history. Returns are percent of ``adj_close`` (3.0 is +3%; relative returns are
percentage points), ``_pct`` breadth values are percent of the members with
valid inputs, and ``_share`` / ``_ratio`` values are fractions of one.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from statistics import fmean, median
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.domain.relative_strength.price_validity import is_valid_adjusted_price
from app.models.stock import StockPrice
from app.services.theme_market import _scan_symbol, read_theme_companies
from app.wiring.bootstrap import get_market_calendar_service

MARKET_CONFIRMATION_CONTRACT_VERSION = "economic-theme-market-confirmation-v1"
HORIZONS = (5, 21, 63)
_WINDOW = 252
_MIN_VALID = 5

Series = dict[date, float]


def read_theme_market_confirmation(
    db: Session,
    economic_theme_id: str,
    *,
    market: str,
    generation_id: UUID | None = None,
    scan_id: str | None = None,
    calendar=None,
    now: datetime | None = None,
) -> dict | None:
    """None when the theme is not live in the generation, merges followed."""

    calendar = calendar or get_market_calendar_service()
    now = now or datetime.now(timezone.utc)
    view = read_theme_companies(
        db,
        economic_theme_id,
        market=market,
        generation_id=generation_id,
        scan_id=scan_id,
        calendar=calendar,
        now=now,
    )
    if view is None:
        return None
    coverage = view["coverage"]
    eligible = coverage["market_securities"]
    matched = coverage["matched_in_scan"]
    companies = view["companies"]
    benchmark = get_primary_benchmark_symbol(market)
    sessions = _sessions(calendar, market, view["scan"], now)
    symbols = [_scan_symbol(row) for row in companies]
    prices = (
        _prices(db, {symbol for symbol in symbols if symbol} | {benchmark}, sessions)
        if sessions
        else {}
    )
    members = [prices.get(symbol, {}) for symbol in symbols]
    unpublished = None if eligible is not None else coverage["reason"]
    price_blocked = None if sessions else "calendar_unavailable"
    scan_blocked = unpublished or view["scan_reason"]
    member_price_blocked = unpublished or price_blocked

    def scan_metric(values: list, aggregate: Callable) -> dict:
        return _metric(values, eligible, scan_blocked, aggregate)

    def price_metric(length: int, test: Callable[[list[float]], bool]) -> dict:
        flags = [] if sessions is None else _window_flags(members, sessions[-length:], test)
        return _metric(flags, eligible, member_price_blocked, _pct)

    return {
        "market_confirmation_contract_version": MARKET_CONFIRMATION_CONTRACT_VERSION,
        "methodology": "current_constituents_snapshot",
        "generation_id": view["generation_id"],
        "published_at": view["published_at"],
        "requested_economic_theme_id": view["requested_economic_theme_id"],
        "economic_theme_id": view["economic_theme_id"],
        "market": market,
        "as_of_date": None if sessions is None else sessions[-1].isoformat(),
        "price_convention": "adj_close",
        "return_unit": "percent",
        "benchmark_symbol": benchmark,
        "scan": view["scan"],
        "scan_reason": view["scan_reason"],
        "coverage": {
            **coverage,
            "coverage_ratio": matched / eligible if eligible and matched is not None else None,
        },
        "breadth": {
            "median_rs_rating": scan_metric(
                [
                    float(row["rs_rating"])
                    for row in companies
                    if isinstance(row["rs_rating"], (int, float))
                    and not isinstance(row["rs_rating"], bool)
                    and math.isfinite(row["rs_rating"])
                ],
                median,
            ),
            "stage_2_pct": scan_metric(
                [row["stage"] == 2 for row in companies if row["stage"] is not None],
                _pct,
            ),
            "passes_template_pct": scan_metric(
                [row["passes"] for row in companies if row["passes"] is not None],
                _pct,
            ),
            "above_sma50_pct": price_metric(50, lambda closes: closes[-1] > fmean(closes)),
            "above_sma200_pct": price_metric(200, lambda closes: closes[-1] > fmean(closes)),
            "within_10pct_of_52w_high_pct": price_metric(
                _WINDOW,
                lambda closes: Decimal(str(closes[-1])) * 10 >= Decimal(str(max(closes))) * 9,
            ),
        },
        "horizons": {
            str(length): _horizon(
                length,
                sessions,
                members,
                prices.get(benchmark, {}),
                eligible,
                member_price_blocked,
                price_blocked,
            )
            for length in HORIZONS
        },
    }


def _sessions(calendar, market: str, scan: dict | None, now: datetime) -> list[date] | None:
    try:
        if scan is not None and scan["as_of_date"] is not None:
            as_of = date.fromisoformat(scan["as_of_date"])
        else:
            as_of = calendar.last_completed_trading_day(market, now)
        days = calendar.trading_days(market, as_of - timedelta(days=2 * _WINDOW + 30), as_of)
    except (ValueError, RuntimeError):
        return None
    return days[-_WINDOW:] if len(days) >= _WINDOW else None


def _prices(db: Session, symbols: set[str], sessions: list[date]) -> dict[str, Series]:
    # Core rows: a basket backfill reads ~250k of them, and ORM rows cost twice as much.
    rows = db.connection().execute(
        select(StockPrice.symbol, StockPrice.date, StockPrice.adj_close).where(
            StockPrice.symbol.in_(symbols),
            StockPrice.date >= sessions[0],
            StockPrice.date <= sessions[-1],
        )
    )
    prices: dict[str, Series] = defaultdict(dict)
    for symbol, day, adj_close in rows:
        if is_valid_adjusted_price(adj_close):
            prices[symbol][day] = float(adj_close)
    return prices


def _window_flags(
    members: list[Series], sessions: list[date], test: Callable[[list[float]], bool]
) -> list[bool]:
    flags = []
    for series in members:
        closes = [series.get(day) for day in sessions]
        if None not in closes:
            flags.append(test(closes))
    return flags


def _pct(flags: list[bool]) -> float:
    return 100 * sum(flags) / len(flags)


def _has_breadth_coverage(valid: int, eligible: int) -> bool:
    return valid >= _MIN_VALID and 5 * valid >= 4 * eligible


def _metric(values: list, eligible: int | None, blocked: str | None, aggregate: Callable) -> dict:
    valid = len(values)
    if blocked is None and not _has_breadth_coverage(valid, eligible):
        blocked = "insufficient_breadth_coverage"
    return {
        "value": None if blocked else aggregate(values),
        "valid_count": valid,
        "eligible_count": eligible,
        "reason": blocked,
    }


def _return(series: Series, start: date | None, end: date | None) -> float | None:
    if start not in series or end not in series:
        return None
    return (series[end] / series[start] - 1) * 100


def _horizon(
    length: int,
    sessions: list[date] | None,
    members: list[Series],
    benchmark: Series,
    eligible: int | None,
    member_blocked: str | None,
    price_blocked: str | None,
) -> dict:
    start, end = (sessions[-1 - length], sessions[-1]) if sessions else (None, None)
    returns = [r for r in (_return(series, start, end) for series in members) if r is not None]
    basket = fmean(returns) if returns else None
    basket_reason = None if returns else member_blocked or "no_priced_members"
    benchmark_return = _return(benchmark, start, end)
    total = sum(abs(r) for r in returns)
    return {
        "sessions": length,
        "start_date": None if start is None else start.isoformat(),
        "end_date": None if end is None else end.isoformat(),
        "eligible_count": eligible,
        "priced_count": len(returns),
        "missing_count": None if eligible is None else eligible - len(returns),
        "basket_return": basket,
        "reason": basket_reason,
        "benchmark_return": benchmark_return,
        "benchmark_reason": None
        if benchmark_return is not None
        else price_blocked or "benchmark_data_unavailable",
        "relative_return": None
        if basket is None or benchmark_return is None
        else basket - benchmark_return,
        "top_contributor_share": max(abs(r) for r in returns) / total if total else None,
        "top_contributor_reason": basket_reason or (None if total else "zero_total_contribution"),
    }

"""Chained, equally weighted theme baskets, one per theme and market.

Each captured publication rebalances its themes at the first session that opens
after it was published: the theme's members in the market with a valid
``adj_close`` at that session's close are bought in equal amounts and then
drift. A return over sessions (s, t] chains the baskets in force across it, so
a member counts only from the publication that named it, read from history and
never from today's themes. A held member without a close where the chain needs
one (halted, delisted) leaves that return unknown: nothing is forward-filled or
dropped, and the next publication decides whether the member stays.

Rows are a cache. Each is a pure function of history, prices, scans and the
calendar, so a run recomputes the latest sessions, where late closes and scans
land, and writes only rows whose values changed. A session waits while a
publication before it is still uncaptured. Returns are percent of ``adj_close``
(3.0 is +3%) and relative returns percentage points; ``_pct`` breadth is percent
of the members with valid inputs and ``_share`` a fraction of one.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from functools import cache
from statistics import fmean, median
from uuid import UUID

from sqlalchemy import case, exists, func, literal, select, text, union_all, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session

from app.config import settings
from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.domain.relative_strength.price_validity import is_valid_adjusted_price
from app.models.scan_result import Scan
from app.models.stock import StockPrice
from app.models.theme_basket import EconomicThemeBasketSession as Row
from app.models.theme_history import EconomicThemeHistoryGeneration as Generation
from app.models.theme_history import EconomicThemeHistoryObservation as Observation
from app.services.theme_history import (
    _captured_and_uncaptured_releases,
    _lineage,
    _uncaptured_releases,
)
from app.services.theme_market import _scan_symbol, _scan_values, _scan_view
from app.services.theme_market_confirmation import HORIZONS, _metric, _pct, _prices
from app.services.theme_market_summary import _has_active_partial_bars
from app.utils.datetime_utils import as_aware_utc
from app.wiring.bootstrap import get_market_calendar_service

CALC_VERSION = "economic-theme-basket-v1"
MARKET_HISTORY_CONTRACT_VERSION = "economic-theme-market-history-v1"
DEFAULT_DAYS = 63
MAX_DAYS = 252
# Sessions each run recomputes, so closes and scans that land late are picked up.
RECOMPUTE_SESSIONS = 5
_CHANGE = 5
_WINDOW = 252
_BATCH = 500
_PRICE_BREADTH = ("pct_above_50ma", "pct_above_200ma", "pct_within_10pct_high")
_FIELDS = (
    "generation_id",
    "entry_date",
    "benchmark_symbol",
    "benchmark_close",
    "eligible_count",
    "priced_count",
    "segment_growth",
    "exit_growth",
    "reason",
    "returns",
    "breadth",
    "breadth_change",
    "scan_id",
)


class ThemeBasketNotFound(LookupError):
    pass


class ThemeBasketUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class _Release:
    published_at: datetime
    generation_id: UUID
    kind: str  # captured, pending (history lacks it yet) or gap (it never will)


@dataclass(frozen=True, eq=False)
class _Basket:
    """One theme's holding from a publication's entry session until the next."""

    generation_id: UUID
    entry_date: date
    symbols: tuple[str | None, ...]  # one per member security in the market
    held: tuple[str, ...]  # priced at entry, bought in equal amounts
    entry_closes: tuple[float, ...]  # adj_close on entry_date, parallel to held
    reason: str | None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _lock_market(db: Session, market: str) -> None:
    """Serialize concurrent basket computations for the same market through commit."""

    if db.get_bind().dialect.name == "postgresql":
        db.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": f"economic_theme_baskets:{market.upper()}"},
        )


def catch_up(session_factory, *, markets: list[str] | None = None, now: datetime | None = None) -> dict:
    """Compute each market in its own transaction, the enabled ones by default."""

    report = {}
    for market in markets or settings.enabled_markets_list:
        with session_factory() as db:
            report[market] = compute_market(db, market, now=now)
            db.commit()
    return report


def compute_market(db: Session, market: str, *, now: datetime | None = None, calendar=None) -> dict:
    """Write the market's new and changed rows through its last completed session.

    The caller commits.
    """

    calendar = calendar or get_market_calendar_service()
    now = as_aware_utc(now or _utcnow())
    report = {"market": market, "calc_version": CALC_VERSION}
    _lock_market(db, market)
    releases = _releases(db)
    captured = [release for release in releases if release.kind == "captured"]
    if not captured:
        return {**report, "status": "unavailable", "reason": "no_captured_history"}
    frontier = db.scalar(
        select(func.max(Row.session_date)).where(
            Row.market == market, Row.calc_version == CALC_VERSION
        )
    )
    opens: dict[date, datetime] = {}
    try:
        days = calendar.trading_days(
            market,
            releases[0].published_at.date() - timedelta(days=400),
            calendar.last_completed_trading_day(market, now),
        )
        if not days:
            return {**report, "status": "deferred", "reason": "no_completed_session"}
        end = len(days) - 1
        start = bisect_right(days, frontier) - RECOMPUTE_SESSIONS if frontier else end - MAX_DAYS + 1
        start = max(start, _entry(calendar, market, days, captured[0].published_at, opens))
        need = max(0, start - max(HORIZONS))
        # The last release published two days before the first needed session
        # is in force there, so nothing older matters.
        boundary = datetime.combine(days[need] - timedelta(days=1), time.min, tzinfo=timezone.utc)
        first = max(0, bisect_left([release.published_at for release in releases], boundary) - 1)
        relevant = releases[first:]
        entries = [_entry(calendar, market, days, release.published_at, opens) for release in relevant]
    except (ValueError, RuntimeError):
        return {**report, "status": "deferred", "reason": "calendar_unavailable"}
    reason = None
    pending = next(
        (entry for release, entry in zip(relevant, entries) if release.kind == "pending"), None
    )
    if pending is not None and pending <= end:
        end, reason = pending - 1, "history_capture_pending"
    if start > end:
        return {**report, "status": "deferred", "reason": reason or "no_completed_session"}

    in_force: dict[int, tuple[_Release, int]] = {}
    position = -1
    for index in range(need, end + 1):
        while position + 1 < len(entries) and entries[position + 1] <= index:
            position += 1
        if position >= 0:
            in_force[index] = (relevant[position], entries[position])
    lo = max(0, min(need, start - _CHANGE - _WINDOW + 1))
    window = days[lo : end + 1]
    start, end, need = start - lo, end - lo, need - lo

    members: dict[UUID, dict[UUID, tuple[str | None, ...]]] = defaultdict(dict)
    captured_ids = {release.generation_id for release, _ in in_force.values() if release.kind == "captured"}
    for generation_id, theme_id, rows in db.execute(
        select(Observation.generation_id, Observation.economic_theme_id, Observation.members).where(
            Observation.generation_id.in_(captured_ids)
        )
    ):
        symbols = tuple(_scan_symbol(row) for row in rows if row.get("market") == market)
        if symbols:
            members[generation_id][theme_id] = symbols
    benchmark = get_primary_benchmark_symbol(market)
    listed = {symbol for themes in members.values() for symbols in themes.values() for symbol in symbols if symbol}
    if _has_active_partial_bars({*listed, benchmark}, market, calendar, window[start:]):
        return {**report, "status": "deferred", "reason": "partial_bars_active"}
    prices = _prices(db, listed | {benchmark}, window)
    latest = max((max(series) for series in prices.values() if series), default=None)
    if latest is None or latest < window[start]:
        return {**report, "status": "deferred", "reason": "prices_unavailable"}
    # A session no close has reached yet is not ready.
    end = min(end, bisect_right(window, latest) - 1)
    window = window[: end + 1]
    closes = {symbol: [prices[symbol].get(day) for day in window] for symbol in listed | {benchmark}}

    # Releases that entered before the lookback window only need their entry-day closes.
    early_dates = {
        days[entry]
        for release, entry in in_force.values()
        if release.kind == "captured" and entry < lo
    }
    if early_dates:
        early_symbols = {
            symbol
            for release, entry in in_force.values()
            if release.kind == "captured" and entry < lo
            for symbols in members.get(release.generation_id, {}).values()
            for symbol in symbols
            if symbol
        }
        if early_symbols:
            for symbol, day, adj_close in db.connection().execute(
                select(StockPrice.symbol, StockPrice.date, StockPrice.adj_close).where(
                    StockPrice.symbol.in_(early_symbols),
                    StockPrice.date.in_(early_dates),
                )
            ):
                if is_valid_adjusted_price(adj_close):
                    prices[symbol][day] = float(adj_close)

    timelines: dict[UUID, list[_Basket | None]] = defaultdict(lambda: [None] * len(window))
    built: dict[tuple[UUID, UUID], _Basket] = {}
    for index in range(need, end + 1):
        release, entry = in_force.get(index + lo, (None, None))
        for theme_id, symbols in members.get(release.generation_id if release else None, {}).items():
            key = (release.generation_id, theme_id)
            if key not in built:
                built[key] = _basket(release.generation_id, days[entry], symbols, prices)
            timelines[theme_id][index] = built[key]

    flags = cache(lambda symbol, index: _flags(closes[symbol], index))
    growths = cache(lambda basket, index: _growths(basket, closes, index))
    scans = _session_scans(db, market, calendar, window[start:], now)
    scanned = {
        scan.scan_id: _scan_values(db, scan, sorted(listed)) for scan in {scan.scan_id: scan for scan in scans.values()}.values()
    }
    rows = []
    for theme_id, timeline in timelines.items():
        first_held = next(index for index, basket in enumerate(timeline) if basket is not None)
        for index in range(start, end + 1):
            basket = timeline[index]
            if basket is None:
                continue
            previous = timeline[index - 1] if index > 0 else None
            held = None if basket.reason else growths(basket, index)
            exits = (
                growths(previous, index)
                if basket.entry_date == window[index] and previous is not None and not previous.reason
                else None
            )
            scan = scans.get(window[index])
            rows.append(
                {
                    "economic_theme_id": theme_id,
                    "market": market,
                    "calc_version": CALC_VERSION,
                    "session_date": window[index],
                    "generation_id": basket.generation_id,
                    "entry_date": basket.entry_date,
                    "benchmark_symbol": benchmark,
                    "benchmark_close": closes[benchmark][index],
                    "eligible_count": len(basket.symbols),
                    "priced_count": sum(
                        symbol is not None and closes[symbol][index] is not None
                        for symbol in basket.symbols
                    ),
                    "segment_growth": fmean(held) if held else None,
                    "exit_growth": fmean(exits) if exits else None,
                    "reason": basket.reason or (None if held else "member_price_missing"),
                    "returns": {
                        str(length): _horizon(
                            timeline, growths, closes[benchmark], first_held, window, index, length
                        )
                        for length in HORIZONS
                    },
                    "breadth": _breadth(
                        basket,
                        index,
                        flags,
                        scanned[scan.scan_id] if scan else {},
                        None if scan else "no_scan_for_session",
                    ),
                    "breadth_change": _breadth_change(timeline, index, flags),
                    "scan_id": scan.scan_id if scan else None,
                }
            )
    inserted, updated = _write(db, market, rows, window[start], window[end])
    return {
        **report,
        "status": "computed",
        "reason": reason,
        "start": window[start].isoformat(),
        "end": window[end].isoformat(),
        "themes": len(timelines),
        "inserted": inserted,
        "updated": updated,
    }


def read_market_history(
    db: Session,
    theme_id: UUID,
    *,
    market: str,
    as_of: datetime,
    days: int = DEFAULT_DAYS,
    generation_id: UUID | None = None,
    calendar=None,
) -> dict:
    """The last ``days`` sessions completed by ``as_of``, merges followed.

    A pinned generation also caps ``as_of`` before the next release, so the
    read is what its readers could see.
    """

    calendar = calendar or get_market_calendar_service()
    as_of = as_aware_utc(as_of)
    header = None
    if generation_id is not None:
        header = db.get(Generation, generation_id)
        if header is None or as_aware_utc(header.published_at) > as_of:
            raise ThemeBasketNotFound("generation_not_found")
        releases = _captured_and_uncaptured_releases()
        superseded = db.scalar(
            select(func.min(releases.c.published_at)).where(
                releases.c.published_at > header.published_at
            )
        )
        if superseded is not None:
            as_of = min(as_of, as_aware_utc(superseded) - timedelta(microseconds=1))
    canonical, _ = _lineage(
        db.scalars(
            select(Generation.redirects)
            .where(Generation.published_at <= as_of)
            .order_by(Generation.published_at, Generation.generation_id)
        ),
        str(theme_id),
    )
    if not db.scalar(
        select(
            exists().where(
                Observation.economic_theme_id == UUID(canonical),
                Observation.generation_id == Generation.generation_id,
                Generation.published_at <= as_of,
            )
        )
    ):
        raise ThemeBasketNotFound("economic_theme_history_not_found")
    if header is None:
        header = db.scalars(
            select(Generation)
            .where(Generation.published_at <= as_of)
            .order_by(Generation.published_at.desc(), Generation.generation_id.desc())
            .limit(1)
        ).one()
    try:
        last = calendar.last_completed_trading_day(market, as_of)
        sessions = calendar.trading_days(market, last - timedelta(days=2 * days + 30), last)[-days:]
    except (ValueError, RuntimeError):
        raise ThemeBasketUnavailable("calendar_unavailable") from None
    rows = (
        db.scalars(
            select(Row)
            .where(
                Row.economic_theme_id == UUID(canonical),
                Row.market == market,
                Row.calc_version == CALC_VERSION,
                Row.session_date >= sessions[0],
                Row.session_date <= last,
            )
            .order_by(Row.session_date.asc())
        ).all()
        if sessions
        else []
    )
    scan_overrides = _override_post_cutoff_scans(db, market, calendar, rows, as_of)
    series = _series(rows, scan_overrides=scan_overrides)
    return {
        "market_history_contract_version": MARKET_HISTORY_CONTRACT_VERSION,
        "calc_version": CALC_VERSION,
        "methodology": "chained_point_in_time_equal_weight",
        "requested_economic_theme_id": str(theme_id),
        "economic_theme_id": canonical,
        "generation_id": str(header.generation_id),
        "published_at": as_aware_utc(header.published_at).isoformat(),
        "market": market,
        "as_of": as_of.isoformat(),
        "days": days,
        "benchmark": {
            "symbol": rows[-1].benchmark_symbol if rows else get_primary_benchmark_symbol(market),
            "currency": calendar.default_currency(market),
            "timezone": str(calendar.market_timezone(market)),
        },
        "price_convention": "adj_close",
        "return_unit": "percent",
        "series": series,
        "latest": series[-1] if series else None,
        "reason": None if series else "basket_history_unavailable",
    }


def _releases(db: Session) -> list[_Release]:
    missing = _uncaptured_releases()
    captured_q = select(
        Generation.generation_id.label("generation_id"),
        Generation.published_at.label("published_at"),
        literal("captured").label("kind"),
    )
    uncaptured_q = select(
        missing.c.generation_id.label("generation_id"),
        missing.c.published_at.label("published_at"),
        case((missing.c.reason.is_(None), "pending"), else_="gap").label("kind"),
    )
    rows = db.execute(union_all(captured_q, uncaptured_q)).all()
    return sorted(
        (_Release(as_aware_utc(at), generation_id, kind) for generation_id, at, kind in rows),
        key=lambda release: (release.published_at, release.generation_id),
    )


def _entry(calendar, market: str, days: list[date], published_at: datetime, opens: dict) -> int:
    """Index of the first session opening at or after ``published_at``."""

    local = calendar.market_now(market, published_at).date()
    index = bisect_left(days, local)
    if index < len(days) and days[index] == local:
        if local not in opens:
            opens[local] = calendar.session_open(market, local)
        if opens[local] < published_at:
            index += 1
    return index


def _basket(generation_id: UUID, entry_date: date, symbols: tuple, prices: dict) -> _Basket:
    held = tuple(dict.fromkeys(s for s in symbols if s and entry_date in prices[s]))
    covered = held and 5 * len(held) >= 4 * len(symbols)
    return _Basket(
        generation_id,
        entry_date,
        symbols,
        held,
        tuple(prices[s][entry_date] for s in held),
        None if covered else "insufficient_price_coverage",
    )


def _growths(basket: _Basket, closes: dict, index: int) -> list[float] | None:
    """Each holding's close over its entry close, or None when one has no close."""

    values = [closes[symbol][index] for symbol in basket.held]
    if None in values:
        return None
    return [value / entry_close for entry_close, value in zip(basket.entry_closes, values)]


def _chain(timeline: list, growths, first: int, s: int, t: int):
    """(percent return over sessions (s, t], each holding's contribution, reason)."""

    factor, shares = 1.0, defaultdict(float)
    a = s
    while a < t:
        basket = timeline[a]
        if basket is None:
            return None, None, "insufficient_history" if a < first else "membership_unavailable"
        if basket.reason:
            return None, None, basket.reason
        b = a + 1
        while b < t and timeline[b] is basket:
            b += 1
        before, after = growths(basket, a), growths(basket, b)
        if before is None or after is None:
            return None, None, "member_price_missing"
        level = fmean(before)
        # Each holding's gain as a share of the chain's starting value: they sum
        # to the chained return.
        for symbol, low, high in zip(basket.held, before, after):
            shares[symbol] += factor * (high - low) / (len(before) * level)
        factor *= fmean(after) / level
        a = b
    return (factor - 1) * 100, shares, None


def _horizon(timeline, growths, benchmark, first, window, index, length) -> dict:
    s = index - length
    basket, shares, reason = (
        (None, None, "insufficient_history") if s < 0 else _chain(timeline, growths, first, s, index)
    )
    bench = (
        None
        if s < 0 or benchmark[s] is None or benchmark[index] is None
        else (benchmark[index] / benchmark[s] - 1) * 100
    )
    total = sum(map(abs, shares.values())) if shares else 0
    return {
        "sessions": length,
        "start_date": window[s].isoformat() if s >= 0 else None,
        "basket_return": basket,
        "reason": reason,
        "benchmark_return": bench,
        "benchmark_reason": None
        if bench is not None
        else "insufficient_history"
        if s < 0
        else "benchmark_price_missing",
        "relative_return": None if basket is None or bench is None else basket - bench,
        "top_contributor_share": max(map(abs, shares.values())) / total if total else None,
        "top_contributor_reason": reason or (None if total else "zero_total_contribution"),
    }


def _flags(closes: list, index: int) -> tuple:
    """(above its 50-session mean, above its 200-session mean, within 10% of its 252-session high)."""

    def full(length):
        span = closes[index - length + 1 : index + 1] if index + 1 >= length else []
        return span if len(span) == length and None not in span else None

    w50, w200, w252 = full(50), full(200), full(_WINDOW)
    return (
        None if w50 is None else w50[-1] > fmean(w50),
        None if w200 is None else w200[-1] > fmean(w200),
        None if w252 is None else Decimal(str(w252[-1])) * 10 >= Decimal(str(max(w252))) * 9,
    )


def _share(flags: list[bool]) -> float:
    return sum(flags) / len(flags)


def _scan_breadth(listed: list[str], eligible: int, scanned: dict, scan_reason: str | None) -> dict:
    values = [scanned[symbol] for symbol in listed if symbol in scanned]
    ratings = [
        float(rating)
        for value in values
        if isinstance(rating := value.get("rs_rating"), (int, float))
        and not isinstance(rating, bool)
        and math.isfinite(rating)
    ]
    return {
        "median_rs": _metric(ratings, eligible, scan_reason, median),
        "stage2_share": _metric(
            [value["stage"] == 2 for value in values if value.get("stage") is not None],
            eligible,
            scan_reason,
            _share,
        ),
        "saved_profile_pass_share": _metric(
            [
                value["passes_template"]
                for value in values
                if isinstance(value.get("passes_template"), bool)
            ],
            eligible,
            scan_reason,
            _share,
        ),
    }


def _breadth(basket: _Basket, index: int, flags, scanned: dict, scan_reason: str | None) -> dict:
    eligible = len(basket.symbols)
    listed = [symbol for symbol in basket.symbols if symbol]
    out = {
        name: _metric(
            [flag for symbol in listed if (flag := flags(symbol, index)[k]) is not None],
            eligible,
            None,
            _pct,
        )
        for k, name in enumerate(_PRICE_BREADTH)
    }
    out.update(_scan_breadth(listed, eligible, scanned, scan_reason))
    return out


def _breadth_change(timeline: list, index: int, flags) -> dict:
    """Change in pct_above_50ma on names held both now and _CHANGE sessions ago."""

    out = {"metric": "pct_above_50ma", "sessions": _CHANGE}
    now_basket = timeline[index]
    before = timeline[index - _CHANGE] if index >= _CHANGE else None
    unavailable_reason = (
        "insufficient_history" if before is None else now_basket.reason or before.reason
    )
    if unavailable_reason is not None:
        return {
            **out,
            "value": None,
            "valid_count": 0,
            "eligible_count": None,
            "reason": unavailable_reason,
            "added_count": None,
            "removed_count": None,
        }
    current = set(now_basket.held)
    prior = set(before.held)
    common = sorted(current & prior)
    pairs = [(flags(symbol, index)[0], flags(symbol, index - _CHANGE)[0]) for symbol in common]
    pairs = [pair for pair in pairs if None not in pair]
    return {
        **out,
        **_metric(
            pairs,
            len(common),
            None,
            lambda kept: _pct([now for now, _ in kept]) - _pct([then for _, then in kept]),
        ),
        "added_count": len(current - prior),
        "removed_count": len(prior - current),
    }


def _session_scans(db: Session, market: str, calendar, sessions: list[date], now: datetime) -> dict:
    """The newest completed market scan dated to each session, if any."""

    since = datetime.combine(sessions[0], time.min, tzinfo=timezone.utc)
    until = now
    if db.get_bind().dialect.name == "sqlite":
        since, until = since.replace(tzinfo=None), until.replace(tzinfo=None)
    finished = func.coalesce(Scan.completed_at, Scan.started_at)
    found: dict[date, Scan] = {}
    for scan in db.scalars(
        select(Scan)
        .where(
            Scan.status == "completed",
            Scan.universe_market == market.upper(),
            Scan.represents_market_view(),
            finished >= since,
            finished <= until,
        )
        .order_by(*Scan.newest_first())
    ):
        as_of = _scan_view(scan, market, calendar, now)["as_of_date"]
        if as_of is not None:
            found.setdefault(date.fromisoformat(as_of), scan)
    return {day: found[day] for day in sessions if day in found}


def _write(db: Session, market: str, rows: list[dict], first: date, last: date) -> tuple[int, int]:
    """Insert new rows and rewrite changed ones; identical rows cost no write."""

    stored = {
        (theme_id, day): values
        for theme_id, day, *values in db.execute(
            select(
                Row.economic_theme_id,
                Row.session_date,
                *(getattr(Row, field) for field in _FIELDS),
            ).where(
                Row.market == market,
                Row.calc_version == CALC_VERSION,
                Row.session_date >= first,
                Row.session_date <= last,
            )
        )
    }
    computed_at = datetime.now(timezone.utc)
    fresh, changed = [], []
    for row in rows:
        values = stored.get((row["economic_theme_id"], row["session_date"]))
        if values is None:
            fresh.append(row)
        elif list(values) != [row[field] for field in _FIELDS]:
            changed.append({**row, "computed_at": computed_at})
    dialect = postgresql if db.get_bind().dialect.name == "postgresql" else sqlite
    inserted = 0
    for offset in range(0, len(fresh), _BATCH):
        # A concurrent run computes the same values, so its rows can stand.
        inserted += db.execute(
            dialect.insert(Row).values(fresh[offset : offset + _BATCH]).on_conflict_do_nothing()
        ).rowcount
    if changed:
        db.execute(update(Row), changed)
    return inserted, len(changed)


def _override_post_cutoff_scans(
    db: Session, market: str, calendar, rows: list[Row], as_of: datetime
) -> dict[date, tuple[dict, str | None]]:
    """Replace scan breadth on rows whose cached scan finished after ``as_of``."""

    scan_ids = {row.scan_id for row in rows if row.scan_id}
    if not scan_ids:
        return {}
    finished = {
        scan_id: as_aware_utc(ts)
        for scan_id, ts in db.execute(
            select(Scan.scan_id, func.coalesce(Scan.completed_at, Scan.started_at)).where(
                Scan.scan_id.in_(scan_ids)
            )
        )
        if ts is not None
    }
    stale = [
        row
        for row in rows
        if row.scan_id and (row.scan_id not in finished or finished[row.scan_id] > as_of)
    ]
    if not stale:
        return {}
    eligible = _session_scans(db, market, calendar, [row.session_date for row in stale], as_of)
    members_by_key: dict[tuple[UUID, UUID], list[str]] = {}
    scanned_by_id: dict[str, dict] = {}
    if eligible:
        gen_ids = {row.generation_id for row in stale if row.session_date in eligible}
        theme_ids = {row.economic_theme_id for row in stale if row.session_date in eligible}
        for gen_id, obs_theme_id, obs_members in db.execute(
            select(
                Observation.generation_id, Observation.economic_theme_id, Observation.members
            ).where(
                Observation.generation_id.in_(gen_ids),
                Observation.economic_theme_id.in_(theme_ids),
            )
        ):
            members_by_key[(gen_id, obs_theme_id)] = [
                symbol
                for item in obs_members
                if item.get("market") == market and (symbol := _scan_symbol(item))
            ]
        listed = sorted({symbol for symbols in members_by_key.values() for symbol in symbols})
        scanned_by_id = {
            scan.scan_id: _scan_values(db, scan, listed)
            for scan in {scan.scan_id: scan for scan in eligible.values()}.values()
        }
    overrides: dict[date, tuple[dict, str | None]] = {}
    for row in stale:
        scan = eligible.get(row.session_date)
        breadth = dict(row.breadth or {})
        if scan is None:
            breadth.update(_scan_breadth([], row.eligible_count, {}, "no_scan_for_session"))
            overrides[row.session_date] = (breadth, None)
        else:
            listed = members_by_key.get((row.generation_id, row.economic_theme_id), [])
            breadth.update(
                _scan_breadth(listed, row.eligible_count, scanned_by_id[scan.scan_id], None)
            )
            overrides[row.session_date] = (breadth, scan.scan_id)
    return overrides


def _series(
    rows: list[Row], *, scan_overrides: dict[date, tuple[dict, str | None]] | None = None
) -> list[dict]:
    """API points, with basket and benchmark levels at 100 on the first measurable session.

    The level crosses a rebalance on the outgoing basket's exit growth; when
    that is unknown it restarts, and ``index_base_date`` moves with it.
    """

    overrides = scan_overrides or {}
    points, level, growth, base, base_close, benchmark_base = [], None, None, None, None, None
    for row in rows:
        if row.entry_date == row.session_date and level is not None:
            if row.exit_growth is None:
                level = base = base_close = benchmark_base = None
            else:
                level, growth = level * row.exit_growth / growth, 1.0
        if row.segment_growth is not None:
            if level is None:
                level, base = 100.0, row.session_date
                base_close = benchmark_base = None
            else:
                level *= row.segment_growth / growth
            growth = row.segment_growth
        if level is not None and base_close is None and row.benchmark_close is not None:
            base_close, benchmark_base = row.benchmark_close, row.session_date
        breadth, scan_id = overrides.get(row.session_date, (row.breadth, row.scan_id))
        points.append(
            {
                "session_date": row.session_date.isoformat(),
                "generation_id": str(row.generation_id),
                "entry_date": row.entry_date.isoformat(),
                "rebalanced": row.entry_date == row.session_date,
                "eligible_count": row.eligible_count,
                "priced_count": row.priced_count,
                "missing_count": row.eligible_count - row.priced_count,
                "reason": row.reason,
                "basket_index": level if row.segment_growth is not None else None,
                "benchmark_close": row.benchmark_close,
                "benchmark_index": None
                if base_close is None or row.benchmark_close is None
                else 100 * row.benchmark_close / base_close,
                "index_base_date": base.isoformat() if base else None,
                "benchmark_index_base_date": benchmark_base.isoformat() if benchmark_base else None,
                "returns": row.returns,
                "breadth": breadth,
                "breadth_change": row.breadth_change,
                "scan_id": scan_id,
            }
        )
    return points

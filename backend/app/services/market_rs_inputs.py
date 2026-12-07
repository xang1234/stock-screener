"""Load one bounded, point-in-time input set for canonical Market RS."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from app.domain.relative_strength import HORIZON_SESSIONS
from app.domain.relative_strength.price_validity import is_valid_adjusted_price
from app.models.stock import StockPrice
from app.services.benchmark_registry_service import (
    BenchmarkRegistryService,
    benchmark_registry,
)
from app.services.market_calendar_service import (
    CalendarCoverageExpired,
    MarketCalendarService,
)
from app.services.market_rs_result_contract import (
    MARKET_RS_REASON_BENCHMARK_ADJUSTED_ANCHOR_MISSING,
    MARKET_RS_REASON_CURRENT_ADJUSTED_PRICE_COVERAGE_BELOW_THRESHOLD,
)
from app.services.point_in_time_universe_service import (
    PointInTimeUniverseService,
    PointInTimeUniverseUnavailable,
)
from app.services.static_market_coverage_policy import (
    MAX_NEVER_PRICED_COVERAGE_SHARE,
    market_current_price_min_coverage,
)

EMPTY_UNIVERSE_HASH = hashlib.sha256(b"").hexdigest()
# Dormant symbols leave the current price coverage denominator only while they
# are at most this share of the universe (US: about 3% on 2026-10-02, #478).
MAX_DORMANT_COVERAGE_SHARE = 0.05
HISTORY_GAP_SAMPLE_LIMIT = 20
# Sessions whose anchors one panel query covers: ~185 distinct anchor dates
# per chunk, balancing anchor overlap against bounded per-chunk RAM.
PRICE_PANEL_CHUNK_SESSIONS = 30


@dataclass(frozen=True)
class MarketRsInputs:
    market: str
    as_of_date: date
    benchmark_symbol: str
    benchmark_as_of_date: date
    universe_hash: str
    expected_symbols: tuple[str, ...]
    excess_returns_by_symbol: dict[str, dict[str, float]]
    exclusions: dict[str, str]
    current_price_coverage: float
    # Currently priced symbols missing an interior anchor despite older
    # history (#539); measured here, enforced only by static publication.
    history_gaps: dict[str, object] = field(default_factory=dict)
    # Young listings: still in `exclusions` with their unchanged reason. Each
    # value holds the leading horizons the stock has anchors for, never all.
    young_excess_returns_by_symbol: dict[str, dict[str, float]] = field(
        default_factory=dict
    )


class MarketRsInputUnavailable(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        reason_code: str,
        diagnostics: dict[str, object],
        benchmark_symbol: str = "SPY",
        universe_hash: str = EMPTY_UNIVERSE_HASH,
        expected_symbol_count: int = 0,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.diagnostics = diagnostics
        self.benchmark_symbol = benchmark_symbol
        self.universe_hash = universe_hash
        self.expected_symbol_count = expected_symbol_count


class MarketCalendarForRsInputs(Protocol):
    def session_anchors(
        self,
        market: str,
        as_of_date: date,
        *,
        offsets: tuple[int, ...],
    ) -> dict[int, date]:
        ...

    def calendar_metadata(self, market: str) -> dict[str, str | None]:
        ...


_PG_ROW_TOKEN_EXPR = (
    "symbol || '|' || (date - DATE '1970-01-01')::text || '|' || "
    "encode(float8send(adj_close::double precision), 'hex')"
)
_PG_VALID_PRICE_WHERE = (
    "symbol = ANY(:syms) AND date = ANY(:dates) "
    "AND adj_close IS NOT NULL AND adj_close > 0 AND adj_close - adj_close = 0"
)
_PG_SELECT_VALID_PRICES_SQL = text(
    f"SELECT symbol, date, adj_close FROM stock_prices WHERE {_PG_VALID_PRICE_WHERE}"
)
_PG_SELECT_VALID_PRICES_WITH_HASHES_SQL = text(
    "SELECT symbol, date, adj_close, "
    f"hashtextextended({_PG_ROW_TOKEN_EXPR}, 0) AS h0, "
    f"hashtextextended({_PG_ROW_TOKEN_EXPR}, 1) AS h1 "
    f"FROM stock_prices WHERE {_PG_VALID_PRICE_WHERE}"
)
_PG_REVALIDATE_SLICE_SQL = text(
    "/* panel_revalidate */ "
    "SELECT COUNT(*), "
    f"COALESCE(BIT_XOR(hashtextextended({_PG_ROW_TOKEN_EXPR}, 0)), 0), "
    f"COALESCE(BIT_XOR(hashtextextended({_PG_ROW_TOKEN_EXPR}, 1)), 0) "
    f"FROM stock_prices WHERE {_PG_VALID_PRICE_WHERE}"
)


def _is_postgresql(db: Session) -> bool:
    try:
        bind = db.get_bind(mapper=StockPrice)
    except Exception:
        bind = db.bind
    return bind is not None and bind.dialect.name == "postgresql"


def _valid_adjusted_prices(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
) -> dict[tuple[str, date], float]:
    symbol_list = list(dict.fromkeys(symbols))
    date_list = list(dict.fromkeys(dates))
    if not symbol_list or not date_list:
        return {}
    if _is_postgresql(db):
        rows = db.execute(
            _PG_SELECT_VALID_PRICES_SQL,
            {"syms": symbol_list, "dates": date_list},
        ).fetchall()
        return {(row[0], row[1]): float(row[2]) for row in rows}
    rows = (
        db.query(StockPrice.symbol, StockPrice.date, StockPrice.adj_close)
        .filter(StockPrice.symbol.in_(tuple(symbol_list)), StockPrice.date.in_(tuple(date_list)))
        .all()
    )
    return {
        (row.symbol, row.date): float(row.adj_close)
        for row in rows
        if is_valid_adjusted_price(row.adj_close)
    }


def _valid_adjusted_prices_with_pg_hashes(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
) -> list[tuple[str, date, float, int, int]]:
    symbol_list = list(dict.fromkeys(symbols))
    date_list = list(dict.fromkeys(dates))
    if not symbol_list or not date_list:
        return []
    rows = db.execute(
        _PG_SELECT_VALID_PRICES_WITH_HASHES_SQL,
        {"syms": symbol_list, "dates": date_list},
    ).fetchall()
    return [
        (row[0], row[1], float(row[2]), int(row[3]), int(row[4]))
        for row in rows
    ]


def _postgresql_slice_fingerprint_matches(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
    *,
    expected_count: int,
    expected_xor0: int,
    expected_xor1: int,
) -> bool:
    """Zero-sort 128-bit BIT_XOR(hashtextextended) slice verification on PostgreSQL."""
    symbol_list = list(dict.fromkeys(symbols))
    date_list = list(dict.fromkeys(dates))
    if not symbol_list or not date_list:
        return expected_count == 0 and expected_xor0 == 0 and expected_xor1 == 0
    row = db.execute(
        _PG_REVALIDATE_SLICE_SQL,
        {"syms": symbol_list, "dates": date_list},
    ).one()
    return (int(row[0]), int(row[1]), int(row[2])) == (
        expected_count,
        expected_xor0,
        expected_xor1,
    )


def _valid_adjusted_prices_match_db(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
    cached_slice: dict[tuple[str, date], float],
) -> bool:
    """Exact cross-transaction check of valid adjusted closes for a panel slice (SQLite/fallback)."""
    symbol_tuple = tuple(dict.fromkeys(symbols))
    date_tuple = tuple(dict.fromkeys(dates))
    if not symbol_tuple or not date_tuple:
        return not cached_slice
    filters = (
        StockPrice.symbol.in_(symbol_tuple),
        StockPrice.date.in_(date_tuple),
        StockPrice.adj_close.isnot(None),
        StockPrice.adj_close > 0,
        StockPrice.adj_close - StockPrice.adj_close == 0,
    )
    db_rows = (
        db.query(StockPrice.symbol, StockPrice.date, StockPrice.adj_close)
        .prefix_with("/* panel_revalidate */")
        .filter(*filters)
        .all()
    )
    db_map = {
        (row.symbol, row.date): float(row.adj_close)
        for row in db_rows
        if is_valid_adjusted_price(row.adj_close)
    }
    return db_map == cached_slice


class MarketRsPricePanel:
    """Valid adjusted closes for the session anchors of a run of dates.

    One query covers the anchors of a chunk of upcoming sessions, so a
    multi-date backfill stops querying every symbol per date. Each call
    still returns only the requested symbols and anchor dates, and revalidates
    cached slices against an exact 1-row database fingerprint (zero-sort
    128-bit ``BIT_XOR(hashtextextended)`` on PostgreSQL, exact row check on
    SQLite; safe under PostgreSQL READ COMMITTED even within one transaction).
    """

    def __init__(
        self,
        *,
        market: str,
        sessions: Iterable[date],
        market_calendar: MarketCalendarForRsInputs,
        chunk_sessions: int = PRICE_PANEL_CHUNK_SESSIONS,
    ) -> None:
        self._market = market
        self._sessions = tuple(sorted(sessions))
        self._market_calendar = market_calendar
        self._chunk_sessions = chunk_sessions
        self._pg_mode: bool | None = None
        self._dates: frozenset[date] = frozenset()
        self._symbols: set[str] = set()
        self._by_date: dict[date, dict[str, float]] = {}
        self._hashes_by_date: dict[date, dict[str, tuple[int, int]]] = {}
        self._full_date_fp: dict[date, list[int]] = {}

    def _reset_cache(self) -> None:
        self._dates = frozenset()
        self._symbols = set()
        self._by_date = {}
        self._hashes_by_date = {}
        self._full_date_fp = {}

    def _slice_matches_db(
        self,
        db: Session,
        loaded_symbols: tuple[str, ...],
        anchor_dates: set[date],
    ) -> bool:
        if self._pg_mode:
            exp_count = 0
            exp_x0 = 0
            exp_x1 = 0
            if len(loaded_symbols) == len(self._symbols):
                for anchor in anchor_dates:
                    fp = self._full_date_fp.get(anchor)
                    if fp is not None:
                        exp_count += fp[0]
                        exp_x0 ^= fp[1]
                        exp_x1 ^= fp[2]
            else:
                for anchor in anchor_dates:
                    hashes = self._hashes_by_date.get(anchor)
                    if not hashes:
                        continue
                    for symbol in loaded_symbols:
                        pair = hashes.get(symbol)
                        if pair is not None:
                            exp_count += 1
                            exp_x0 ^= pair[0]
                            exp_x1 ^= pair[1]
            return _postgresql_slice_fingerprint_matches(
                db,
                loaded_symbols,
                anchor_dates,
                expected_count=exp_count,
                expected_xor0=exp_x0,
                expected_xor1=exp_x1,
            )

        cached_slice: dict[tuple[str, date], float] = {}
        for anchor in anchor_dates:
            day_prices = self._by_date.get(anchor)
            if not day_prices:
                continue
            for symbol in loaded_symbols:
                price = day_prices.get(symbol)
                if price is not None:
                    cached_slice[(symbol, anchor)] = price
        return _valid_adjusted_prices_match_db(db, loaded_symbols, anchor_dates, cached_slice)

    def prices(
        self,
        db: Session,
        symbols: tuple[str, ...],
        anchor_dates: set[date],
    ) -> dict[tuple[str, date], float]:
        unique_symbols = tuple(dict.fromkeys(symbols))
        if not unique_symbols or not anchor_dates:
            return {}
        is_pg = _is_postgresql(db)
        if self._pg_mode is not None and self._pg_mode != is_pg:
            self._reset_cache()
        self._pg_mode = is_pg

        if anchor_dates <= self._dates and self._symbols:
            loaded_symbols = tuple(symbol for symbol in unique_symbols if symbol in self._symbols)
            if loaded_symbols and not self._slice_matches_db(db, loaded_symbols, anchor_dates):
                self._reset_cache()
        if not anchor_dates <= self._dates:
            self._reset_cache()
            self._dates = frozenset(anchor_dates) | self._chunk_anchor_dates(
                max(anchor_dates)
            )
        unloaded = [symbol for symbol in unique_symbols if symbol not in self._symbols]
        if unloaded:
            if self._pg_mode:
                for symbol, anchor, adj, h0, h1 in _valid_adjusted_prices_with_pg_hashes(
                    db, unloaded, self._dates
                ):
                    self._by_date.setdefault(anchor, {})[symbol] = adj
                    self._hashes_by_date.setdefault(anchor, {})[symbol] = (h0, h1)
                    fp = self._full_date_fp.get(anchor)
                    if fp is None:
                        self._full_date_fp[anchor] = [1, h0, h1]
                    else:
                        fp[0] += 1
                        fp[1] ^= h0
                        fp[2] ^= h1
            else:
                for (symbol, anchor), adj in _valid_adjusted_prices(
                    db, unloaded, self._dates
                ).items():
                    self._by_date.setdefault(anchor, {})[symbol] = adj
            self._symbols.update(unloaded)
        result: dict[tuple[str, date], float] = {}
        for anchor in anchor_dates:
            day_prices = self._by_date.get(anchor)
            if not day_prices:
                continue
            for symbol in unique_symbols:
                price = day_prices.get(symbol)
                if price is not None:
                    result[(symbol, anchor)] = price
        return result

    def _chunk_anchor_dates(self, current_date: date) -> frozenset[date]:
        start = bisect_left(self._sessions, current_date)
        dates: set[date] = set()
        for session in self._sessions[start : start + self._chunk_sessions]:
            # A session the calendar cannot anchor fails in its own load;
            # it only leaves this prefetch.
            try:
                anchors = self._market_calendar.session_anchors(
                    self._market,
                    session,
                    offsets=tuple(HORIZON_SESSIONS.values()),
                )
            except (ValueError, CalendarCoverageExpired):
                continue
            dates.update(anchors.values())
        return frozenset(dates)


class MarketRsInputLoader:
    def __init__(
        self,
        *,
        point_in_time_universe: PointInTimeUniverseService | None = None,
        market_calendar: MarketCalendarForRsInputs | None = None,
        benchmark_registry: BenchmarkRegistryService = benchmark_registry,
    ) -> None:
        self._point_in_time_universe = (
            point_in_time_universe or PointInTimeUniverseService()
        )
        self._market_calendar = market_calendar or MarketCalendarService()
        self._benchmark_registry = benchmark_registry

    @staticmethod
    def _minimum_current_price_coverage(market: str) -> float:
        return market_current_price_min_coverage(market)

    def load(
        self,
        db: Session,
        *,
        market: str,
        as_of_date: date,
        price_panel: MarketRsPricePanel | None = None,
    ) -> MarketRsInputs:
        normalized = self._benchmark_registry.normalize_market(market)
        benchmark_candidates = tuple(
            self._benchmark_registry.get_candidate_symbols(normalized)
        )
        primary_benchmark = self._benchmark_registry.get_primary_symbol(normalized)
        try:
            universe = self._point_in_time_universe.resolve(
                db,
                market=normalized,
                as_of_date=as_of_date,
            )
        except PointInTimeUniverseUnavailable as exc:
            raise MarketRsInputUnavailable(
                str(exc),
                reason_code="point_in_time_universe_unavailable",
                diagnostics={"error": str(exc)},
                benchmark_symbol=primary_benchmark,
            ) from exc
        context = {
            "benchmark_symbol": primary_benchmark,
            "universe_hash": universe.universe_hash,
            "expected_symbol_count": len(universe.symbols),
        }

        try:
            anchors = self._market_calendar.session_anchors(
                normalized,
                as_of_date,
                offsets=tuple(HORIZON_SESSIONS.values()),
            )
        except ValueError as exc:
            raise MarketRsInputUnavailable(
                str(exc),
                reason_code="session_anchors_unavailable",
                diagnostics={"error": str(exc)},
                **context,
            ) from exc

        anchor_dates = set(anchors.values())
        query_symbols = tuple(
            dict.fromkeys((*universe.symbols, *benchmark_candidates))
        )
        prices = (
            price_panel.prices(db, query_symbols, anchor_dates)
            if price_panel is not None
            else _valid_adjusted_prices(db, query_symbols, anchor_dates)
        )

        benchmark_symbol = next(
            (
                candidate
                for candidate in benchmark_candidates
                if all((candidate, anchor) in prices for anchor in anchor_dates)
            ),
            None,
        )
        if benchmark_symbol is None:
            anchor_count = len(anchor_dates)
            missing_by_candidate = {
                candidate: sorted(
                    anchor.isoformat()
                    for anchor in anchor_dates
                    if (candidate, anchor) not in prices
                )
                for candidate in benchmark_candidates
            }
            price_coverage_by_candidate = {
                candidate: (
                    (anchor_count - len(missing_dates)) / anchor_count
                    if anchor_count
                    else 0.0
                )
                for candidate, missing_dates in missing_by_candidate.items()
            }
            diagnostics: dict[str, object] = {
                "missing_anchor_dates": missing_by_candidate,
                "benchmark_anchor_price_coverage": price_coverage_by_candidate,
                "calendar_metadata": self._market_calendar.calendar_metadata(
                    normalized
                ),
            }
            missing_summary = "; ".join(
                f"{candidate} missing {', '.join(missing_dates)}"
                for candidate, missing_dates in missing_by_candidate.items()
            )
            raise MarketRsInputUnavailable(
                f"No {normalized} benchmark has every exact RS session anchor "
                f"({missing_summary})",
                reason_code=MARKET_RS_REASON_BENCHMARK_ADJUSTED_ANCHOR_MISSING,
                diagnostics=diagnostics,
                **context,
            )

        context["benchmark_symbol"] = benchmark_symbol
        current_date = anchors[0]
        # A dormant symbol's stored history ends before the week-ago session
        # (delisted, long halted): it is not a missing current price, and
        # counting it cost US about 3 points of coverage on 2026-10-02 (#478).
        # A never-priced symbol has no rows at all (CN lists long-delisted
        # codes); it leaves too, under its own share cap in case it is a
        # failed fetch.
        week_ago = anchors[HORIZON_SESSIONS["1w"]]
        missing_current = [
            symbol for symbol in universe.symbols if (symbol, current_date) not in prices
        ]
        # The anchors are sampled dates, so judge each missing symbol by its
        # latest valid price: a history can end before the oldest anchor or
        # between two anchors, and a short halt or gap still counts.
        latest_by_symbol = (
            dict(
                db.query(StockPrice.symbol, func.max(StockPrice.date))
                .filter(
                    StockPrice.symbol.in_(missing_current),
                    StockPrice.date <= current_date,
                    StockPrice.adj_close.isnot(None),
                    StockPrice.adj_close > 0,
                    StockPrice.adj_close < float("inf"),
                )
                .group_by(StockPrice.symbol)
                .all()
            )
            if missing_current
            else {}
        )
        dormant = {
            symbol
            for symbol in missing_current
            if latest_by_symbol.get(symbol) is not None
            and latest_by_symbol[symbol] < week_ago
        }
        # Any stored row, valid or not: rows without a usable adjusted close
        # are a data problem, so those symbols keep counting as missing.
        unpriced = [s for s in missing_current if s not in latest_by_symbol]
        stored = (
            {
                symbol
                for (symbol,) in db.query(StockPrice.symbol)
                .filter(StockPrice.symbol.in_(unpriced), StockPrice.date <= current_date)
                .distinct()
            }
            if unpriced
            else set()
        )
        never_priced = set(unpriced) - stored
        # ponytail: a share cap, not a delisting feed. More dormant symbols than
        # this looks like an outage or a stale price bundle, so none are excluded.
        dormant_excluded = len(dormant) <= MAX_DORMANT_COVERAGE_SHARE * len(universe.symbols)
        never_priced_excluded = (
            len(never_priced) <= MAX_NEVER_PRICED_COVERAGE_SHARE * len(universe.symbols)
        )
        coverage_symbols = [
            symbol
            for symbol in universe.symbols
            if not (dormant_excluded and symbol in dormant)
            and not (never_priced_excluded and symbol in never_priced)
        ]
        current_available = sum(
            (symbol, current_date) in prices for symbol in coverage_symbols
        )
        current_price_coverage = (
            current_available / len(coverage_symbols) if coverage_symbols else 0.0
        )
        minimum_current_price_coverage = self._minimum_current_price_coverage(
            normalized
        )
        if current_price_coverage < minimum_current_price_coverage:
            raise MarketRsInputUnavailable(
                f"{normalized} current price coverage is "
                f"{current_price_coverage:.1%}; "
                f"{minimum_current_price_coverage:.1%} required",
                reason_code=(
                    MARKET_RS_REASON_CURRENT_ADJUSTED_PRICE_COVERAGE_BELOW_THRESHOLD
                ),
                diagnostics={
                    "current_price_coverage": current_price_coverage,
                    "minimum_current_price_coverage": minimum_current_price_coverage,
                    "current_prices_available": current_available,
                    "coverage_symbol_count": len(coverage_symbols),
                    "dormant_symbol_count": len(dormant),
                    "dormant_excluded": dormant_excluded,
                    "never_priced_symbol_count": len(never_priced),
                    "never_priced_excluded": never_priced_excluded,
                    "expected_symbol_count": len(universe.symbols),
                },
                **context,
            )

        benchmark_current = prices[(benchmark_symbol, current_date)]
        benchmark_returns = {
            horizon: benchmark_current / prices[(benchmark_symbol, anchors[offset])]
            - 1.0
            for horizon, offset in HORIZON_SESSIONS.items()
        }
        excess_returns_by_symbol: dict[str, dict[str, float]] = {}
        exclusions: dict[str, str] = {}
        missing_anchor_by_symbol: dict[str, date] = {}
        leading_excess_returns_by_symbol: dict[str, dict[str, float]] = {}
        required_offsets = (0, *HORIZON_SESSIONS.values())
        for symbol in universe.symbols:
            missing_offset = next(
                (
                    offset
                    for offset in required_offsets
                    if (symbol, anchors[offset]) not in prices
                ),
                None,
            )
            if missing_offset is not None:
                label = "current" if missing_offset == 0 else str(missing_offset)
                exclusions[symbol] = f"missing_adjusted_{label}_session_anchor"
                if missing_offset == 0:
                    continue
                missing_anchor_by_symbol[symbol] = anchors[missing_offset]

            current_stock = prices[(symbol, current_date)]
            returns = {
                horizon: (
                    current_stock / prices[(symbol, anchors[offset])] - 1.0
                )
                - benchmark_returns[horizon]
                for horizon, offset in HORIZON_SESSIONS.items()
                if missing_offset is None or offset < missing_offset
            }
            if missing_offset is None:
                excess_returns_by_symbol[symbol] = returns
            elif returns:
                leading_excess_returns_by_symbol[symbol] = returns

        history_gaps, young_symbols = self._classify_missing_anchors(
            db,
            missing_anchor_by_symbol=missing_anchor_by_symbol,
            current_available=current_available,
        )
        return MarketRsInputs(
            market=normalized,
            as_of_date=as_of_date,
            benchmark_symbol=benchmark_symbol,
            benchmark_as_of_date=current_date,
            universe_hash=universe.universe_hash,
            expected_symbols=universe.symbols,
            excess_returns_by_symbol=excess_returns_by_symbol,
            exclusions=exclusions,
            current_price_coverage=current_price_coverage,
            history_gaps=history_gaps,
            young_excess_returns_by_symbol={
                symbol: leading_excess_returns_by_symbol[symbol]
                for symbol in sorted(young_symbols)
                if symbol in leading_excess_returns_by_symbol
            },
        )

    @staticmethod
    def _classify_missing_anchors(
        db: Session,
        *,
        missing_anchor_by_symbol: dict[str, date],
        current_available: int,
    ) -> tuple[dict[str, object], frozenset[str]]:
        """Split currently priced symbols that miss an anchor into the #539
        history-gap diagnostics (first valid price before the missing anchor)
        and young listings (first valid price after it). A first price on the
        anchor date itself is in neither bucket, as before."""
        first_by_symbol: dict[str, date] = {}
        symbols = tuple(missing_anchor_by_symbol)
        for start in range(0, len(symbols), 500):
            first_by_symbol.update(
                db.query(StockPrice.symbol, func.min(StockPrice.date))
                .filter(
                    StockPrice.symbol.in_(symbols[start : start + 500]),
                    StockPrice.adj_close.isnot(None),
                    StockPrice.adj_close > 0,
                )
                .group_by(StockPrice.symbol)
                .all()
            )
        # Short histories (first price after the anchor) are expected exclusions.
        gap_symbols = sorted(
            symbol
            for symbol, anchor in missing_anchor_by_symbol.items()
            if first_by_symbol.get(symbol) is not None
            and first_by_symbol[symbol] < anchor
        )
        young_symbols = frozenset(
            symbol
            for symbol, anchor in missing_anchor_by_symbol.items()
            if first_by_symbol.get(symbol) is not None
            and first_by_symbol[symbol] > anchor
        )
        count_by_anchor: dict[str, int] = {}
        for symbol in gap_symbols:
            key = missing_anchor_by_symbol[symbol].isoformat()
            count_by_anchor[key] = count_by_anchor.get(key, 0) + 1
        history_gaps = {
            "symbol_count": len(gap_symbols),
            "share": len(gap_symbols) / current_available if current_available else 0.0,
            "count_by_anchor": dict(sorted(count_by_anchor.items())),
            "samples": gap_symbols[:HISTORY_GAP_SAMPLE_LIMIT],
            "current_prices_available": current_available,
        }
        return history_gaps, young_symbols

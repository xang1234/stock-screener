"""Load one bounded, point-in-time input set for canonical Market RS."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from sqlalchemy import func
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
# Sessions whose anchors one panel query covers: about 65 anchor dates for
# the market's symbols, so RAM stays bounded on long backfills.
PRICE_PANEL_CHUNK_SESSIONS = 10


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


def _valid_adjusted_prices(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
) -> dict[tuple[str, date], float]:
    rows = (
        db.query(StockPrice.symbol, StockPrice.date, StockPrice.adj_close)
        .filter(StockPrice.symbol.in_(tuple(symbols)), StockPrice.date.in_(tuple(dates)))
        .all()
    )
    return {
        (row.symbol, row.date): float(row.adj_close)
        for row in rows
        if is_valid_adjusted_price(row.adj_close)
    }


def _valid_adjusted_price_signature(
    db: Session,
    symbols: Iterable[str],
    dates: Iterable[date],
) -> tuple[int, float, float | None, float | None]:
    """One-row scalar fingerprint of valid adjusted closes for cache revalidation."""
    row = (
        db.query(
            func.count(StockPrice.adj_close),
            func.sum(StockPrice.adj_close),
            func.min(StockPrice.adj_close),
            func.max(StockPrice.adj_close),
        )
        .filter(
            StockPrice.symbol.in_(symbols),
            StockPrice.date.in_(dates),
            StockPrice.adj_close.isnot(None),
            StockPrice.adj_close > 0,
            StockPrice.adj_close - StockPrice.adj_close == 0,
        )
        .one()
    )
    count = int(row[0] or 0)
    total = float(row[1] or 0.0)
    min_val = float(row[2]) if row[2] is not None else None
    max_val = float(row[3]) if row[3] is not None else None
    return count, total, min_val, max_val


def _signatures_match(
    db_sig: tuple[int, float, float | None, float | None],
    cached_values: list[float],
) -> bool:
    if db_sig[0] != len(cached_values):
        return False
    if not cached_values:
        return True
    cached_sum = sum(cached_values)
    cached_min = min(cached_values)
    cached_max = max(cached_values)
    return (
        math.isclose(db_sig[1], cached_sum, rel_tol=1e-9, abs_tol=1e-9)
        and db_sig[2] is not None
        and db_sig[3] is not None
        and math.isclose(db_sig[2], cached_min, rel_tol=1e-12, abs_tol=1e-12)
        and math.isclose(db_sig[3], cached_max, rel_tol=1e-12, abs_tol=1e-12)
    )


class MarketRsPricePanel:
    """Valid adjusted closes for the session anchors of a run of dates.

    One query covers the anchors of a chunk of upcoming sessions, so a
    multi-date backfill stops querying every symbol per date. Each call
    still returns only the requested symbols and anchor dates, and revalidates
    against a one-row scalar aggregate when a new DB transaction starts.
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
        self._dates: frozenset[date] = frozenset()
        self._symbols: set[str] = set()
        self._prices: dict[tuple[str, date], float] = {}
        self._loaded_tx: object | None = None

    def prices(
        self,
        db: Session,
        symbols: tuple[str, ...],
        anchor_dates: set[date],
    ) -> dict[tuple[str, date], float]:
        current_tx = db.get_transaction()
        if anchor_dates <= self._dates and self._symbols and current_tx is not self._loaded_tx:
            loaded_symbols = tuple(symbol for symbol in symbols if symbol in self._symbols)
            if loaded_symbols:
                cached_slice = [
                    self._prices[key]
                    for symbol in loaded_symbols
                    for anchor in anchor_dates
                    if (key := (symbol, anchor)) in self._prices
                ]
                db_sig = _valid_adjusted_price_signature(db, loaded_symbols, anchor_dates)
                if not _signatures_match(db_sig, cached_slice):
                    self._dates = frozenset()
                    self._symbols = set()
                    self._prices = {}
                    self._loaded_tx = None
        if not anchor_dates <= self._dates:
            self._dates = frozenset(anchor_dates) | self._chunk_anchor_dates(
                max(anchor_dates)
            )
            self._symbols = set()
            self._prices = {}
            self._loaded_tx = current_tx
        unloaded = [symbol for symbol in symbols if symbol not in self._symbols]
        if unloaded:
            self._prices.update(_valid_adjusted_prices(db, unloaded, self._dates))
            self._symbols.update(unloaded)
            if self._loaded_tx is None:
                self._loaded_tx = db.get_transaction()
        return {
            key: self._prices[key]
            for symbol in symbols
            for anchor in anchor_dates
            if (key := (symbol, anchor)) in self._prices
        }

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

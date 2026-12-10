"""StockUniverse row facts used by market-aware enrichment paths."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from sqlalchemy.orm import Session

from ..domain.markets.catalog import get_market_catalog
from ..models.stock_universe import StockUniverse

logger = logging.getLogger(__name__)


def normalize_universe_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    return normalized or None


@dataclass(frozen=True, slots=True)
class UniverseRowFacts:
    market: str | None = None
    currency: str | None = None

    @property
    def complete(self) -> bool:
        return self.market is not None and self.currency is not None


# Symbols bound per universe query, under SQLite's 999-variable limit.
_SYMBOL_QUERY_CHUNK = 500


class UniverseRowFactsResolver:
    """Resolve row-level market facts without coupling callers to StockUniverse."""

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self._session_factory = session_factory

    def resolve(self, symbol: str) -> UniverseRowFacts:
        return self.resolve_many([symbol])[symbol]

    def resolve_many(self, symbols: Iterable[str]) -> dict[str, UniverseRowFacts]:
        """Facts for each symbol, one query per 500 symbols; a symbol with no row gets empty facts."""
        facts = dict.fromkeys(symbols, UniverseRowFacts())
        if not facts:
            return facts
        symbols = list(facts)
        db = None
        try:
            db = self._session_factory()
            for start in range(0, len(symbols), _SYMBOL_QUERY_CHUNK):
                rows = (
                    db.query(StockUniverse.symbol, StockUniverse.market, StockUniverse.currency)
                    .filter(StockUniverse.symbol.in_(symbols[start:start + _SYMBOL_QUERY_CHUNK]))
                    .all()
                )
                for row in rows:
                    facts[row.symbol] = UniverseRowFacts(
                        market=_row_text(row, 1, "market"),
                        currency=_row_text(row, 2, "currency"),
                    )
            return facts
        except Exception as exc:  # pragma: no cover - DB hiccup shouldn't block fetch
            logger.warning("Universe row fact lookup failed for %d symbols (%s)", len(facts), exc)
            return dict.fromkeys(facts, UniverseRowFacts())
        finally:
            if db is not None:
                db.close()

    def resolve_for_payload(
        self,
        symbol: str,
        payload: Mapping[str, Any],
        *,
        market: str | None = None,
        currency: str | None = None,
        fallback: UniverseRowFacts | None = None,
    ) -> UniverseRowFacts:
        stated = self.stated_facts(payload, market=market, currency=currency)
        if stated.complete:
            return stated

        row_facts = fallback if fallback is not None else self.resolve(symbol)
        return UniverseRowFacts(
            market=stated.market or row_facts.market,
            currency=stated.currency or row_facts.currency,
        )

    @staticmethod
    def stated_facts(
        payload: Mapping[str, Any],
        *,
        market: str | None = None,
        currency: str | None = None,
    ) -> UniverseRowFacts:
        """The market and currency the caller or the payload already gives."""
        return UniverseRowFacts(
            market=normalize_universe_text(market) or normalize_universe_text(payload.get("market")),
            currency=normalize_universe_text(currency)
            or normalize_universe_text(payload.get("currency")),
        )


def active_universe_currency_drift(db: Session) -> list[dict[str, object]]:
    catalog = get_market_catalog()
    drift: list[dict[str, object]] = []
    rows = (
        db.query(StockUniverse.symbol, StockUniverse.market, StockUniverse.currency)
        .filter(StockUniverse.active_filter())
        .all()
    )
    for symbol, market, currency in rows:
        market_code = normalize_universe_text(market)
        row_currency = normalize_universe_text(currency)
        entry = catalog.get(market_code)
        if row_currency not in entry.supported_currencies:
            drift.append(
                {
                    "symbol": symbol,
                    "market": market_code,
                    "currency": row_currency,
                    "supported_currencies": entry.supported_currencies,
                }
            )
    return drift


def active_universe_timezone_drift(db: Session) -> list[dict[str, object]]:
    catalog = get_market_catalog()
    drift: list[dict[str, object]] = []
    rows = (
        db.query(
            StockUniverse.symbol,
            StockUniverse.market,
            StockUniverse.exchange,
            StockUniverse.timezone,
        )
        .filter(StockUniverse.active_filter())
        .all()
    )
    for symbol, market, mic, timezone in rows:
        market_code = normalize_universe_text(market)
        row_mic = normalize_universe_text(mic)
        expected_timezone = catalog.get(market_code).mic_facts_for(row_mic).timezone
        if timezone != expected_timezone:
            drift.append(
                {
                    "symbol": symbol,
                    "market": market_code,
                    "mic": row_mic,
                    "timezone": timezone,
                    "expected_timezone": expected_timezone,
                }
            )
    return drift


def _row_text(row: Any, index: int, attr: str) -> str | None:
    value = getattr(row, attr, None)
    if value is None:
        try:
            value = row[index]
        except (IndexError, KeyError, TypeError):
            return None
    return normalize_universe_text(value)

from __future__ import annotations

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock_universe import StockUniverse, UNIVERSE_STATUS_ACTIVE
from app.services.universe_row_facts import (
    UniverseRowFacts,
    UniverseRowFactsResolver,
    active_universe_currency_drift,
    active_universe_timezone_drift,
)


def _make_session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    return factory


def _add_universe_row(
    db,
    *,
    symbol: str,
    market: str,
    exchange: str,
    currency: str,
    timezone: str,
) -> None:
    db.add(
        StockUniverse(
            symbol=symbol,
            market=market,
            exchange=exchange,
            currency=currency,
            timezone=timezone,
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
        )
    )


def test_resolver_returns_normalized_market_and_currency_from_universe_row():
    factory = _make_session_factory()
    db = factory()
    _add_universe_row(
        db,
        symbol="0700.HK",
        market=" hk ",
        exchange="XHKG",
        currency=" hkd ",
        timezone="Asia/Hong_Kong",
    )
    db.commit()
    db.close()

    resolver = UniverseRowFactsResolver(factory)

    assert resolver.resolve("0700.HK") == UniverseRowFacts(
        market="HK",
        currency="HKD",
    )


def test_resolve_many_reads_large_batches_in_bounded_queries():
    factory = _make_session_factory()
    statements = []
    event.listen(
        factory.kw["bind"],
        "before_cursor_execute",
        lambda conn, cursor, statement, *args: statements.append(statement),
    )
    db = factory()
    symbols = [f"S{index:04d}" for index in range(1201)]
    for index, symbol in enumerate(symbols):
        _add_universe_row(
            db, symbol=symbol, market="US", exchange="XNAS",
            currency="USD" if index % 2 else "CAD", timezone="America/New_York",
        )
    db.commit()
    db.close()
    resolver = UniverseRowFactsResolver(factory)

    statements.clear()
    small = resolver.resolve_many(symbols[:500])
    assert len(statements) == 1

    statements.clear()
    facts = resolver.resolve_many([*symbols, "MISSING"])
    assert len(statements) == 3
    assert facts["S0000"] == UniverseRowFacts(market="US", currency="CAD")
    assert facts["S1200"] == UniverseRowFacts(market="US", currency="CAD")
    assert facts["S0999"] == UniverseRowFacts(market="US", currency="USD")
    assert facts["MISSING"] == UniverseRowFacts()
    assert small == {symbol: facts[symbol] for symbol in symbols[:500]}


def test_payload_facts_use_payload_currency_before_universe_row_fallback():
    factory = _make_session_factory()
    db = factory()
    _add_universe_row(
        db,
        symbol="SAP.DE",
        market="DE",
        exchange="XETR",
        currency="EUR",
        timezone="Europe/Berlin",
    )
    db.commit()
    db.close()

    resolver = UniverseRowFactsResolver(factory)

    assert resolver.resolve_for_payload(
        "SAP.DE",
        {"currency": "NOK"},
        market="DE",
    ) == UniverseRowFacts(market="DE", currency="NOK")


def test_active_universe_drift_helpers_report_currency_and_timezone_mismatch():
    factory = _make_session_factory()
    db = factory()
    _add_universe_row(
        db,
        symbol="BAD.HK",
        market="HK",
        exchange="XHKG",
        currency="EUR",
        timezone="Asia/Hong_Kong",
    )
    _add_universe_row(
        db,
        symbol="BAD.SI",
        market="SG",
        exchange="XSES",
        currency="SGD",
        timezone="Asia/Hong_Kong",
    )
    db.commit()

    assert active_universe_currency_drift(db) == [
        {
            "symbol": "BAD.HK",
            "market": "HK",
            "currency": "EUR",
            "supported_currencies": ("HKD",),
        }
    ]
    assert active_universe_timezone_drift(db) == [
        {
            "symbol": "BAD.SI",
            "market": "SG",
            "mic": "XSES",
            "timezone": "Asia/Hong_Kong",
            "expected_timezone": "Asia/Singapore",
        }
    ]
    db.close()

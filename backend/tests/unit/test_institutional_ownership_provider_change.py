"""A change of data provider must not read as a change in institutional ownership.

Yahoo and Finviz count holders differently. US figures moved from Yahoo to
Finviz on 2026-12-19, so the same stock can show a drop nobody sold into.
"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.institutional_ownership import InstitutionalOwnershipHistory
from app.services.fundamentals_cache_service import FundamentalsCacheService
from app.services.fx_service import FXQuote
from app.services.hybrid_fundamentals_service import HybridFundamentalsService
from app.services.institutional_ownership_service import InstitutionalOwnershipService
from app.services.stock_event_context_service import StockEventContextService

TODAY = date.today()
CAUTION = "Institutional ownership has faded over the last 90 days."


@pytest.fixture
def factory():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


@pytest.fixture
def db(factory):
    session = factory()
    yield session
    session.close()


@pytest.fixture
def refresh(factory):
    """Store a refreshed ownership figure the way ``data_source`` delivers it."""
    fx = MagicMock()
    fx.get_usd_rate.return_value = FXQuote(
        from_currency="USD", to_currency="USD", rate=1.0, as_of_date=TODAY, source="identity"
    )
    cache = FundamentalsCacheService(redis_client=MagicMock(), session_factory=factory, fx_service=fx)

    def _refresh(symbol, pct, *, data_source, market):
        assert cache.store(
            symbol, {"institutional_ownership": pct}, data_source=data_source, market=market
        )

    return _refresh


def _stored_100_days_ago(db, symbol, pct, data_source):
    db.add(
        InstitutionalOwnershipHistory(
            symbol=symbol,
            institutional_pct=pct,
            valid_from=TODAY - timedelta(days=100),
            is_current=True,
            data_source=data_source,
        )
    )
    db.commit()


def _stock_page(db, symbol, market):
    service = StockEventContextService(price_cache=MagicMock(), yfinance_service=MagicMock())
    event_risk, actions = service.build(
        db, symbol=symbol, as_of_date=TODAY, regime_label="offense", market=market
    )
    return (
        event_risk["institutional_ownership_current"],
        event_risk["institutional_ownership_delta_90d"],
        actions,
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("yfinance", "bundle_import"),  # the 2026-12-19 US bundle
        ("yfinance", "finviz"),  # a single-stock refresh
        ("bundle_import", "yfinance"),  # Finviz refused, Yahoo answered
        (None, "bundle_import"),  # a row nobody labelled
    ],
)
def test_a_us_provider_change_is_not_a_fall_in_ownership(db, refresh, before, after):
    _stored_100_days_ago(db, "AAPL", 66.35, before)
    refresh("AAPL", 60.1, data_source=after, market="US")

    current, delta, actions = _stock_page(db, "AAPL", "US")

    assert current == 60.1
    assert delta is None
    assert CAUTION not in actions["caution_flags"]
    assert CAUTION not in actions["summary"]


@pytest.mark.parametrize(
    ("symbol", "market", "before", "after"),
    [
        ("AAPL", "US", "yfinance", "yfinance"),
        ("AAPL", "US", "bundle_import", "finviz"),
        # Only Yahoo supplies ownership outside the US, whatever the route.
        ("0700.HK", "HK", "bundle_import", "bundle_import"),
        ("005930.KS", "KR", "bundle_import", "yfinance"),
        ("005930.KS", "KR", "bundle_import", "krx+yfinance"),
    ],
)
def test_a_fall_reported_by_one_provider_still_shows_the_caution(
    db, refresh, symbol, market, before, after
):
    _stored_100_days_ago(db, symbol, 50.0, before)
    refresh(symbol, 45.0, data_source=after, market=market)

    _current, delta, actions = _stock_page(db, symbol, market)

    assert delta == -5.0
    assert CAUTION in actions["caution_flags"]
    assert CAUTION in actions["summary"]


def test_a_fall_after_a_provider_change_that_barely_moved_the_figure(db, refresh):
    """Finviz agreeing with Yahoo within the threshold still starts its own history."""
    _stored_100_days_ago(db, "AAPL", 60.0, "yfinance")
    refresh("AAPL", 60.4, data_source="bundle_import", market="US")
    for row in db.query(InstitutionalOwnershipHistory):
        row.valid_from -= timedelta(days=100)
    db.commit()

    refresh("AAPL", 57.0, data_source="bundle_import", market="US")

    _current, delta, actions = _stock_page(db, "AAPL", "US")
    assert delta == -3.4
    assert CAUTION in actions["caution_flags"]


@pytest.mark.parametrize(
    ("symbol", "market", "before", "routes"),
    [
        ("AAPL", "US", "yfinance", ("bundle_import", "finviz", "bundle_import")),
        ("005930.KS", "KR", "bundle_import", ("yfinance", "bundle_import")),
    ],
)
def test_history_names_the_provider_and_grows_only_when_it_changes(
    db, refresh, symbol, market, before, routes
):
    _stored_100_days_ago(db, symbol, 46.0, before)
    for route in routes:
        refresh(symbol, 46.2, data_source=route, market=market)

    history = [row.data_source for row in InstitutionalOwnershipService(db).get_history(symbol)]
    assert history == (["finviz", "yfinance"] if market == "US" else ["bundle_import"])


def test_a_refresh_of_unknown_origin_keeps_a_known_providers_caution(db, refresh):
    """The US snapshot hydrate cannot name its provider and repeats the same figure."""
    _stored_100_days_ago(db, "AAPL", 65.0, "finviz")
    for route in ("bundle_import", "snapshot", "bundle_import", "snapshot"):
        refresh("AAPL", 55.0, data_source=route, market="US")

    _current, delta, actions = _stock_page(db, "AAPL", "US")

    assert delta == -10.0
    assert CAUTION in actions["caution_flags"]
    assert len(InstitutionalOwnershipService(db).get_history("AAPL")) == 2


def test_a_new_provider_without_a_figure_does_not_hide_the_known_one(db):
    _stored_100_days_ago(db, "AAPL", 62.5, "yfinance")
    db.query(InstitutionalOwnershipHistory).update({"insider_pct": 5.0})

    InstitutionalOwnershipService(db).update_ownership(
        "AAPL", None, 5.0, data_source="finviz", market="US"
    )
    db.commit()

    current, _delta, _actions = _stock_page(db, "AAPL", "US")
    assert current == 62.5


def test_the_hybrid_batch_names_each_symbols_market(db, factory):
    """Without it, a Hong Kong bundle row reads as Finviz and Yahoo as a switch."""
    _stored_100_days_ago(db, "0700.HK", 46.0, "bundle_import")
    cache = MagicMock()
    cache.store_batch.return_value = ["0700.HK"]
    finviz = MagicMock()

    HybridFundamentalsService(price_cache=MagicMock(), finviz_service=finviz).store_all_caches(
        {"0700.HK": {"symbol": "0700.HK", "institutional_ownership": 46.2}},
        cache,
        session_factory=factory,
        market_by_symbol={"0700.HK": "HK"},
    )

    assert len(InstitutionalOwnershipService(db).get_history("0700.HK")) == 1

from __future__ import annotations

from datetime import date

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.services import server_auth
from app.services.earnings_calendar_service import (
    get_weekly_earnings_calendar,
    resolve_workweek,
)

TABLES = [
    StockUniverse.__table__,
    StockFundamental.__table__,
    UserWatchlist.__table__,
    WatchlistItem.__table__,
]
MONDAY = date(2026, 12, 21)


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine, tables=TABLES)
    db = sessionmaker(bind=engine)()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(engine, tables=list(reversed(TABLES)))


def _stock(
    db,
    symbol,
    earnings,
    *,
    market="US",
    name=None,
    cap_usd=None,
    cap=None,
    active=True,
    recent_earnings=None,
    currency="USD",
    universe_cap=None,
):
    db.add(
        StockUniverse(
            symbol=symbol,
            name=name or f"{symbol} Corp",
            market=market,
            currency=currency,
            is_active=active,
            market_cap=universe_cap,
        )
    )
    db.add(
        StockFundamental(
            symbol=symbol,
            next_earnings_date=earnings,
            market_cap=cap,
            market_cap_usd=cap_usd,
            recent_earnings=recent_earnings,
            eps_next_q=1.25,
        )
    )


def _watchlist(db, list_id, name, symbols, position=0):
    db.add(UserWatchlist(id=list_id, name=name, position=position))
    for symbol in symbols:
        db.add(WatchlistItem(watchlist_id=list_id, symbol=symbol))


def _symbols(response, weekday):
    day = next(d for d in response.days if d.weekday == weekday)
    return [entry.symbol for entry in day.entries]


@pytest.mark.parametrize(
    ("anchor", "expected_monday"),
    [
        (date(2026, 12, 21), date(2026, 12, 21)),  # Monday
        (date(2026, 12, 23), date(2026, 12, 21)),  # Wednesday
        (date(2026, 12, 25), date(2026, 12, 21)),  # Friday
        (date(2026, 12, 26), date(2026, 12, 28)),  # Saturday rolls forward
        (date(2026, 12, 27), date(2026, 12, 28)),  # Sunday rolls forward
    ],
)
def test_resolve_workweek(anchor, expected_monday):
    assert resolve_workweek(anchor) == (expected_monday, date.fromordinal(expected_monday.toordinal() + 4))


def test_resolve_workweek_uses_reference_date_when_week_start_missing():
    assert resolve_workweek(None, date(2026, 12, 27)) == (date(2026, 12, 28), date(2027, 1, 1))
    assert resolve_workweek(date(2026, 12, 23), date(2027, 6, 1))[0] == MONDAY


def test_groups_week_into_five_weekday_buckets_and_skips_out_of_scope_rows(session):
    _stock(session, "MON1", MONDAY)
    _stock(session, "WED1", date(2026, 12, 23))
    _stock(session, "FRI1", date(2026, 12, 25))
    _stock(session, "SAT1", date(2026, 12, 26))
    _stock(session, "PREV", date(2026, 12, 18))
    _stock(session, "GONE", date(2026, 12, 22), active=False)
    session.commit()

    response = get_weekly_earnings_calendar(session, reference_date=date(2026, 12, 23))

    assert (response.week_start, response.week_end) == (MONDAY, date(2026, 12, 25))
    assert [d.weekday for d in response.days] == ["MON", "TUE", "WED", "THU", "FRI"]
    assert [d.date for d in response.days] == [date(2026, 12, 21 + i) for i in range(5)]
    assert [d.count for d in response.days] == [1, 0, 1, 0, 1]
    assert response.total == 3
    assert response.truncated is False
    assert _symbols(response, "WED") == ["WED1"]


def test_orders_by_usd_cap_then_local_cap_then_symbol(session):
    _stock(session, "BBB", MONDAY, cap_usd=None, cap=None)
    _stock(session, "AAA", MONDAY, cap_usd=None, cap=None)
    _stock(session, "LOCAL", MONDAY, cap_usd=None, cap=10_000)
    _stock(session, "SMALL", MONDAY, cap_usd=1_000)
    _stock(session, "BIG", MONDAY, cap_usd=5_000)
    session.commit()

    response = get_weekly_earnings_calendar(session, week_start=MONDAY)

    assert _symbols(response, "MON") == ["BIG", "SMALL", "LOCAL", "AAA", "BBB"]


def test_market_filter_is_case_insensitive_and_all_means_every_market(session):
    _stock(session, "AAPL", MONDAY, market="US")
    _stock(session, "0700.HK", MONDAY, market="HK", currency="HKD")
    session.commit()

    hk = get_weekly_earnings_calendar(session, week_start=MONDAY, market="hk")
    assert hk.market == "HK"
    assert _symbols(hk, "MON") == ["0700.HK"]
    assert hk.days[0].entries[0].currency == "HKD"

    every = get_weekly_earnings_calendar(session, week_start=MONDAY, market="ALL")
    assert every.market is None
    assert sorted(_symbols(every, "MON")) == ["0700.HK", "AAPL"]


def test_watchlist_filters_and_memberships(session):
    _stock(session, "AAPL", MONDAY, cap_usd=3)
    _stock(session, "MSFT", MONDAY, cap_usd=2)
    _stock(session, "NVDA", MONDAY, cap_usd=1)
    _watchlist(session, 1, "Leaders", ["AAPL", "MSFT"], position=1)
    _watchlist(session, 2, "Earnings Watch", ["AAPL"], position=0)
    session.commit()

    one = get_weekly_earnings_calendar(session, week_start=MONDAY, watchlist_id=2)
    assert one.watchlist_id == 2
    assert _symbols(one, "MON") == ["AAPL"]

    any_list = get_weekly_earnings_calendar(session, week_start=MONDAY, watchlists_only=True)
    assert _symbols(any_list, "MON") == ["AAPL", "MSFT"]

    everything = get_weekly_earnings_calendar(session, week_start=MONDAY)
    by_symbol = {e.symbol: e for e in everything.days[0].entries}
    assert by_symbol["AAPL"].watchlist_ids == [2, 1]
    assert by_symbol["AAPL"].watchlist_names == ["Earnings Watch", "Leaders"]
    assert by_symbol["MSFT"].watchlist_names == ["Leaders"]
    assert by_symbol["NVDA"].watchlist_ids == []


def test_search_matches_symbol_or_name_literally(session):
    _stock(session, "AAPL", MONDAY, name="Apple Inc.")
    _stock(session, "MSFT", MONDAY, name="Microsoft")
    _stock(session, "PCT", MONDAY, name="100% Pure")
    session.commit()

    assert _symbols(get_weekly_earnings_calendar(session, week_start=MONDAY, search="apple"), "MON") == ["AAPL"]
    assert _symbols(get_weekly_earnings_calendar(session, week_start=MONDAY, search="msf"), "MON") == ["MSFT"]
    # '%' is a literal, not a wildcard.
    assert _symbols(get_weekly_earnings_calendar(session, week_start=MONDAY, search="0%"), "MON") == ["PCT"]
    assert get_weekly_earnings_calendar(session, week_start=MONDAY, search="   ").total == 3


def test_min_market_cap_falls_back_to_local_cap_only_for_usd_listings(session):
    _stock(session, "USD_BIG", MONDAY, cap_usd=2_000_000_000)
    _stock(session, "LOCAL_BIG", MONDAY, cap=3_000_000_000)
    # 3B yen is about $20M, so a JPY cap must never stand in for a USD one.
    _stock(session, "7203.T", MONDAY, market="JP", currency="JPY", cap=3_000_000_000)
    _stock(session, "TINY", MONDAY, cap_usd=10_000_000)
    _stock(session, "UNKNOWN", MONDAY)
    session.commit()

    response = get_weekly_earnings_calendar(session, week_start=MONDAY, min_market_cap_usd=1_000_000_000)

    assert _symbols(response, "MON") == ["USD_BIG", "LOCAL_BIG"]


def test_limit_per_day_caps_entries_but_counts_everything(session):
    for i in range(4):
        _stock(session, f"M{i}", MONDAY, cap_usd=100 - i)
    _stock(session, "T0", date(2026, 12, 22))
    session.commit()

    response = get_weekly_earnings_calendar(session, week_start=MONDAY, limit_per_day=2)

    assert response.truncated is True
    assert response.total == 5
    assert response.days[0].count == 4
    assert _symbols(response, "MON") == ["M0", "M1"]
    assert response.days[1].count == 1


@pytest.mark.parametrize("bad_cap", [float("nan"), float("inf")])
def test_non_finite_universe_cap_reads_as_unknown(session, bad_cap):
    _stock(session, "AAPL", MONDAY, universe_cap=bad_cap)
    _stock(session, "MSFT", MONDAY, universe_cap=5_000.0)
    session.commit()

    by_symbol = {e.symbol: e for e in get_weekly_earnings_calendar(session, week_start=MONDAY).days[0].entries}

    assert by_symbol["AAPL"].market_cap is None
    assert by_symbol["MSFT"].market_cap == 5_000


@pytest.mark.parametrize(
    ("recent", "expected"),
    [
        ([{"surprise_pct": 12.5}, {"surprise_pct": -3}], 12.5),
        ([{"surprise_pct": -4}], -4.0),
        ([{"surprise_pct": float("nan")}], None),
        ([{"surprise_pct": True}], None),
        ([{"surprise_pct": "12"}], None),
        (["not a dict"], None),
        ([], None),
        (None, None),
    ],
)
def test_last_surprise_pct_reads_newest_finite_number(session, recent, expected):
    _stock(session, "AAPL", MONDAY, recent_earnings=recent)
    session.commit()

    entry = get_weekly_earnings_calendar(session, week_start=MONDAY).days[0].entries[0]

    assert entry.last_surprise_pct == expected


@pytest.fixture
def api_session(session, monkeypatch):
    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)

    def _get_db():
        yield session

    app.dependency_overrides[get_db] = _get_db
    yield session
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_weekly_endpoint_returns_calendar(api_session, client):
    _stock(api_session, "AAPL", date(2026, 12, 24), cap_usd=3_000)
    api_session.commit()

    response = await client.get(
        "/api/v1/earnings-calendar/weekly",
        params={"week_start": "2026-12-26", "market": "us"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["week_start"] == "2026-12-28"
    assert body["total"] == 0
    assert [d["weekday"] for d in body["days"]] == ["MON", "TUE", "WED", "THU", "FRI"]

    response = await client.get("/api/v1/earnings-calendar/weekly", params={"week_start": "2026-12-22"})
    body = response.json()
    assert body["total"] == 1
    assert body["days"][3]["entries"][0]["symbol"] == "AAPL"
    assert body["days"][3]["entries"][0]["earnings_date"] == "2026-12-24"


@pytest.mark.asyncio
async def test_weekly_endpoint_rejects_out_of_range_limit(api_session, client):
    response = await client.get("/api/v1/earnings-calendar/weekly", params={"limit_per_day": 0})
    assert response.status_code == 422

"""Chained, equally weighted theme baskets built from point-in-time history."""

from __future__ import annotations

import importlib.util
import io
from datetime import date, datetime, time, timedelta, timezone
from functools import cache
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
from sqlalchemy import event, select

from app.api.v1 import economic_themes
from app.database import SessionLocal, get_db
from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.models.stock import StockPrice
from app.models.theme_basket import EconomicThemeBasketSession as Basket
from app.services.theme_baskets import CALC_VERSION, catch_up
from app.services.theme_history import capture_generation
from app.tasks.economic_taxonomy_tasks import compute_economic_theme_baskets
from app.wiring.bootstrap import get_market_calendar_service
from tests.unit.test_economic_theme_history import _member, _publish, _scaffold, _theme
from tests.unit.test_theme_market import FRIDAY, NOW, _after_close, _row, _scan

BENCHMARK = get_primary_benchmark_symbol("US")
THEME, OTHER = str(uuid4()), str(uuid4())
MIGRATION = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "20261216_0092_economic_theme_baskets.py"
)


@cache
def _days() -> list[date]:
    return get_market_calendar_service().trading_days(
        "US", FRIDAY - timedelta(days=600), FRIDAY
    )


def d(back: int) -> date:
    """The US session ``back`` sessions before FRIDAY."""
    return _days()[-1 - back]


def _before_open(day: date, market: str = "US") -> datetime:
    return get_market_calendar_service().session_open(market, day) - timedelta(hours=1)


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


def _release(db, scaffold, themes, published_at, *, redirects=(), capture=True):
    generation_id = _publish(
        db,
        scaffold,
        [
            _theme(
                theme_id,
                "Theme",
                [_member(s, s, "HK" if s.endswith(".HK") else "US") for s in symbols],
            )
            for theme_id, symbols in themes.items()
        ],
        published_at=published_at,
        redirects=redirects,
    )
    if capture:
        assert capture_generation(SessionLocal, generation_id, source="test")["status"] == (
            "captured"
        )
    return generation_id


def _price(db, symbol, closes):
    db.add_all(
        StockPrice(symbol=symbol, date=day, close=price, adj_close=price)
        for day, price in closes.items()
    )
    db.commit()


def _rising(db, symbols, *, gaps=(), crash=()):
    """Closes rising 1% a session for 260 sessions; crashed names halve over the last three."""
    for symbol in symbols:
        closes = {}
        for index, day in enumerate(_days()[-260:]):
            if (symbol, day) in gaps:
                continue
            closes[day] = 100.0 * 1.01**index * (0.5 if symbol in crash and day >= d(2) else 1)
        _price(db, symbol, closes)


def _compute(markets=("US",), now=NOW):
    return catch_up(SessionLocal, markets=list(markets), now=now)


def _rows(db, theme=THEME, market="US"):
    db.expire_all()
    return {
        row.session_date: row
        for row in db.scalars(
            select(Basket).where(
                Basket.economic_theme_id == UUID(theme), Basket.market == market
            )
        )
    }


def test_two_name_basket_matches_the_roadmap_arithmetic(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["MU", "NVDA"]}, _before_open(d(5)))
    _price(db_session, "MU", {d(5): 100.0, d(0): 110.0})
    _price(db_session, "NVDA", {d(5): 50.0, d(0): 48.0})
    _price(db_session, BENCHMARK, {d(5): 400.0, d(0): 404.0})

    report = _compute()
    row = _rows(db_session)[FRIDAY]
    five = row.returns["5"]

    assert report["US"]["status"] == "computed"
    assert (row.calc_version, row.entry_date, row.eligible_count, row.priced_count) == (
        CALC_VERSION,
        d(5),
        2,
        2,
    )
    assert five["start_date"] == d(5).isoformat()
    assert five["basket_return"] == pytest.approx(3.0)
    assert five["benchmark_return"] == pytest.approx(1.0)
    assert five["relative_return"] == pytest.approx(2.0)
    assert five["top_contributor_share"] == pytest.approx(10 / 14)
    assert (row.returns["63"]["basket_return"], row.returns["63"]["reason"]) == (
        None,
        "insufficient_history",
    )


def test_returns_use_split_adjusted_closes(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["NVDA"]}, _before_open(d(5)))
    db_session.add_all(
        [
            # Before a 10:1 split the raw close is ten times the adjusted one.
            StockPrice(symbol="NVDA", date=d(5), close=1000.0, adj_close=100.0),
            StockPrice(symbol="NVDA", date=d(0), close=110.0, adj_close=110.0),
        ]
    )
    db_session.commit()

    _compute()

    assert _rows(db_session)[FRIDAY].returns["5"]["basket_return"] == pytest.approx(10.0)


def test_a_halted_member_leaves_only_returns_ending_on_its_gap_unknown(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A", "B", "C"]}, _before_open(d(7)))
    _price(db_session, "A", {d(back): 100.0 for back in range(1, 8)} | {d(0): 110.0})
    _price(db_session, "B", {d(back): 50.0 for back in range(8)})
    _price(db_session, "C", {d(back): 20.0 for back in range(2, 8)} | {d(0): 21.0})

    _compute()
    rows = _rows(db_session)
    halted = rows[d(1)]

    assert (halted.eligible_count, halted.priced_count) == (3, 2)
    assert (halted.segment_growth, halted.reason) == (None, "member_price_missing")
    assert (halted.returns["5"]["basket_return"], halted.returns["5"]["reason"]) == (
        None,
        "member_price_missing",
    )
    # The window (d5, d0] needs no close from the halted session.
    assert rows[FRIDAY].returns["5"]["basket_return"] == pytest.approx(5.0)


def test_a_delisted_member_stays_held_until_a_publication_drops_it(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A", "B"]}, _before_open(d(9)))
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(6)))
    _price(db_session, "A", {d(back): 100.0 for back in range(1, 10)} | {d(0): 105.0})
    _price(db_session, "B", {d(9): 50.0, d(8): 40.0})  # no close after d8

    _compute()
    rows = _rows(db_session)

    assert (rows[d(7)].eligible_count, rows[d(7)].priced_count) == (2, 1)
    assert rows[d(7)].reason == "member_price_missing"
    assert rows[d(6)].exit_growth is None
    # (d7, d2] holds B from d7 to d6, where it has no close.
    assert rows[d(2)].returns["5"]["reason"] == "member_price_missing"
    assert rows[FRIDAY].returns["5"]["basket_return"] == pytest.approx(5.0)


def test_weights_drift_between_rebalances(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A", "B"]}, _before_open(d(6)))
    _price(db_session, "A", {d(6): 100.0, d(5): 120.0, d(0): 132.0})
    _price(db_session, "B", {d(6): 100.0, d(5): 80.0, d(0): 80.0})

    _compute()

    # A weighs 0.6 after drifting, so its +10% adds 6%, not the 5% of equal weights.
    assert _rows(db_session)[FRIDAY].returns["5"]["basket_return"] == pytest.approx(6.0)


def test_returns_chain_across_a_rebalance(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A", "B"]}, _before_open(d(5)))
    second = _release(db_session, scaffold, {THEME: ["B", "C"]}, _before_open(d(1)))
    _price(db_session, "A", {d(5): 100.0, d(1): 132.0})
    _price(db_session, "B", {d(5): 100.0, d(1): 80.0, d(0): 88.0})
    _price(db_session, "C", {d(1): 100.0, d(0): 95.0})

    _compute()
    rows = _rows(db_session)
    rebalance = rows[d(1)]
    five = rows[FRIDAY].returns["5"]

    assert (rebalance.generation_id, rebalance.entry_date) == (second, d(1))
    assert rebalance.exit_growth == pytest.approx(1.06)
    assert rebalance.segment_growth == pytest.approx(1.0)
    assert five["basket_return"] == pytest.approx((1.06 * 1.025 - 1) * 100)
    # A +0.16, B -0.10 + 1.06 * 0.05, C 1.06 * -0.025 of the starting value.
    assert five["top_contributor_share"] == pytest.approx(0.16 / (0.16 + 0.047 + 0.0265))


def test_a_publication_before_a_holiday_enters_at_the_next_open_session(
    db_session, scaffold
):
    wednesday, thanksgiving, friday = date(2026, 11, 25), date(2026, 11, 26), date(2026, 11, 27)
    _release(
        db_session,
        scaffold,
        {THEME: ["A"]},
        datetime.combine(wednesday, time(23, 0), tzinfo=timezone.utc),
    )
    _price(db_session, "A", {day: 100.0 for day in _days() if day >= wednesday})

    _compute()
    rows = _rows(db_session)

    assert min(rows) == friday
    assert thanksgiving not in rows
    assert rows[friday].entry_date == friday
    assert rows[date(2026, 12, 4)].returns["5"]["start_date"] == friday.isoformat()


def test_a_publication_counts_only_from_the_first_session_opening_after_it(
    db_session, scaffold
):
    first = _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(5)))
    second = _release(
        db_session,
        scaffold,
        {THEME: ["A", "B"]},
        get_market_calendar_service().session_open("US", d(3)) + timedelta(hours=1),
    )
    _price(db_session, "A", {d(back): 100.0 for back in range(6)})
    _price(db_session, "B", {d(back): 100.0 for back in range(6)} | {d(3): 200.0})

    _compute()
    rows = _rows(db_session)

    assert (rows[d(3)].generation_id, rows[d(3)].eligible_count) == (first, 1)
    assert rows[d(3)].segment_growth == pytest.approx(1.0)
    assert (rows[d(2)].generation_id, rows[d(2)].entry_date, rows[d(2)].eligible_count) == (
        second,
        d(2),
        2,
    )


@pytest.mark.parametrize(("priced", "reason"), [(3, "insufficient_price_coverage"), (4, None)])
def test_a_basket_needs_80pct_of_its_members_priced_at_entry(
    db_session, scaffold, priced, reason
):
    symbols = ["A", "B", "C", "D", "E"]
    _release(db_session, scaffold, {THEME: symbols}, _before_open(d(5)))
    for symbol in symbols[:priced]:
        _price(db_session, symbol, {d(5): 100.0, d(0): 110.0})

    _compute()
    row = _rows(db_session)[FRIDAY]

    assert (row.eligible_count, row.priced_count) == (5, priced)
    assert row.returns["5"]["reason"] == reason
    assert row.returns["5"]["basket_return"] == (None if reason else pytest.approx(10.0))


def test_a_missing_benchmark_suppresses_only_relative_returns(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(5)))
    _price(db_session, "A", {d(5): 100.0, d(0): 100.0})

    _compute()
    five = _rows(db_session)[FRIDAY].returns["5"]

    assert five["basket_return"] == 0.0
    assert (five["benchmark_return"], five["relative_return"], five["benchmark_reason"]) == (
        None,
        None,
        "benchmark_price_missing",
    )
    assert (five["top_contributor_share"], five["top_contributor_reason"]) == (
        None,
        "zero_total_contribution",
    )


@pytest.mark.parametrize(
    ("gapped", "value", "reason"), [(1, 100.0, None), (2, None, "insufficient_breadth_coverage")]
)
def test_price_breadth_needs_five_valid_names_and_80pct_coverage(
    db_session, scaffold, gapped, value, reason
):
    symbols = [f"S{index}" for index in range(6)]
    _release(db_session, scaffold, {THEME: symbols}, _before_open(d(5)))
    _rising(db_session, symbols, gaps={(symbol, d(10)) for symbol in symbols[-gapped:]})

    _compute()
    breadth = _rows(db_session)[FRIDAY].breadth

    for name in ("pct_above_50ma", "pct_above_200ma", "pct_within_10pct_high"):
        assert breadth[name] == {
            "value": value,
            "valid_count": 6 - gapped,
            "eligible_count": 6,
            "reason": reason,
        }


def test_scan_breadth_reads_only_the_scan_of_that_session(db_session, scaffold):
    symbols = [f"S{index}" for index in range(5)]
    _release(db_session, scaffold, {THEME: symbols}, _before_open(d(5)))
    for symbol in symbols:
        _price(db_session, symbol, {d(back): 100.0 for back in range(6)})
    scan = _scan(
        db_session,
        rows=[
            (symbol, _row(rs=80.0 + index, stage=2 if index < 3 else 3, passes=index < 4))
            for index, symbol in enumerate(symbols)
        ],
        completed_at=_after_close(d(1)),
    )

    _compute()
    rows = _rows(db_session)
    thursday = rows[d(1)].breadth

    assert rows[d(1)].scan_id == scan.scan_id
    assert thursday["median_rs"] == {
        "value": 82.0,
        "valid_count": 5,
        "eligible_count": 5,
        "reason": None,
    }
    assert thursday["stage2_share"]["value"] == pytest.approx(0.6)
    assert thursday["saved_profile_pass_share"]["value"] == pytest.approx(0.8)
    # Thursday's scan is stale on Friday, so Friday has no scan breadth.
    assert rows[FRIDAY].scan_id is None
    assert rows[FRIDAY].breadth["median_rs"] == {
        "value": None,
        "valid_count": 0,
        "eligible_count": 5,
        "reason": "no_scan_for_session",
    }


def test_breadth_change_compares_common_names_and_reports_turnover(db_session, scaffold):
    names = [f"S{index}" for index in range(6)]
    _release(db_session, scaffold, {THEME: names}, _before_open(d(8)))
    _release(db_session, scaffold, {THEME: names[:5] + ["N1"]}, _before_open(d(2)))
    _rising(db_session, names + ["N1"], crash={"S0", "S1"})

    _compute()

    assert _rows(db_session)[FRIDAY].breadth_change == {
        "metric": "pct_above_50ma",
        "sessions": 5,
        "value": pytest.approx(-40.0),
        "valid_count": 5,
        "eligible_count": 5,
        "reason": None,
        "added_count": 1,
        "removed_count": 1,
    }


def test_identical_replay_writes_nothing_and_a_late_close_rewrites_its_rows(
    db_session, scaffold
):
    _release(db_session, scaffold, {THEME: ["MU", "NVDA"]}, _before_open(d(5)))
    _price(db_session, "MU", {d(back): 100.0 for back in range(6)})
    _price(db_session, "NVDA", {d(back): 50.0 for back in range(1, 6)})
    engine = db_session.get_bind()
    writes = []

    def record(conn, cursor, statement, *args):
        if statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
            writes.append(statement)

    first = _compute()
    event.listen(engine, "before_cursor_execute", record)
    try:
        replay = _compute()
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert _rows(db_session)[FRIDAY].returns["5"]["reason"] == "member_price_missing"
    _price(db_session, "NVDA", {d(0): 55.0})
    late = _compute()

    assert (first["US"]["inserted"], first["US"]["updated"]) == (6, 0)
    assert (replay["US"]["inserted"], replay["US"]["updated"], writes) == (0, 0, [])
    assert (late["US"]["inserted"], late["US"]["updated"]) == (0, 1)
    assert _rows(db_session)[FRIDAY].returns["5"]["basket_return"] == pytest.approx(5.0)


def test_sessions_wait_for_a_publication_history_has_not_captured(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(5)))
    pending = _release(
        db_session, scaffold, {THEME: ["A", "B"]}, _before_open(d(2)), capture=False
    )
    for symbol in ("A", "B"):
        _price(db_session, symbol, {d(back): 100.0 for back in range(6)})

    report = _compute()
    assert max(_rows(db_session)) == d(3)
    assert report["US"]["reason"] == "history_capture_pending"

    capture_generation(SessionLocal, pending, source="test")
    _compute()

    assert _rows(db_session)[FRIDAY].generation_id == pending


def test_hk_basket_keeps_the_leading_zero_and_its_own_benchmark(db_session, scaffold):
    hk = get_market_calendar_service().trading_days("HK", FRIDAY - timedelta(days=30), FRIDAY)
    _release(db_session, scaffold, {THEME: ["0700.HK"]}, _before_open(hk[-6], "HK"))
    _price(db_session, "0700.HK", {hk[-6]: 400.0, hk[-1]: 440.0})
    _price(db_session, get_primary_benchmark_symbol("HK"), {hk[-6]: 20000.0, hk[-1]: 20400.0})

    _compute(markets=("US", "HK"))
    row = _rows(db_session, market="HK")[hk[-1]]

    assert (row.benchmark_symbol, row.eligible_count) == ("^HSI", 1)
    assert row.returns["5"]["relative_return"] == pytest.approx(8.0)
    assert _rows(db_session, market="US") == {}


def test_the_scheduled_task_computes_every_enabled_market(db_session, scaffold, monkeypatch):
    monkeypatch.setattr("app.services.theme_baskets.settings.enabled_markets", "US")
    monkeypatch.setattr("app.services.theme_baskets._utcnow", lambda: NOW)
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(1)))
    _price(db_session, "A", {d(1): 100.0, d(0): 101.0})

    report = compute_economic_theme_baskets.run()

    assert set(report) == {"US"}
    assert FRIDAY in _rows(db_session)


@pytest.fixture
def client(db_session):
    app = FastAPI()
    app.include_router(economic_themes.router, prefix="/v1/economic-themes")
    app.dependency_overrides[get_db] = lambda: db_session
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.fixture
def merged(db_session, scaffold):
    first = _release(db_session, scaffold, {THEME: ["A"], OTHER: ["A", "B"]}, _before_open(d(5)))
    second = _release(
        db_session,
        scaffold,
        {OTHER: ["B", "C"]},
        _before_open(d(1)),
        redirects=[(THEME, OTHER)],
    )
    _price(db_session, "A", {d(5): 100.0, d(1): 132.0})
    _price(db_session, "B", {d(5): 100.0, d(1): 80.0, d(0): 88.0})
    _price(db_session, "C", {d(1): 100.0, d(0): 95.0})
    _price(db_session, BENCHMARK, {d(5): 400.0, d(1): 404.0, d(0): 408.0})
    _compute()
    return first, second


def _url(theme=THEME):
    return f"/v1/economic-themes/{theme}/market-history"


@pytest.mark.asyncio
async def test_market_history_follows_a_merge_and_chains_the_index(client, merged):
    _, second = merged

    async with client:
        response = await client.get(
            _url(), params={"market": "us", "days": 6, "as_of": NOW.isoformat()}
        )

    body = response.json()
    points = {point["session_date"]: point for point in body["series"]}
    assert response.status_code == 200
    assert body["requested_economic_theme_id"] == THEME
    assert body["economic_theme_id"] == OTHER
    assert (body["generation_id"], body["market"], body["calc_version"]) == (
        str(second),
        "US",
        CALC_VERSION,
    )
    assert body["benchmark"] == {
        "symbol": BENCHMARK,
        "currency": "USD",
        "timezone": "America/New_York",
    }
    assert [point["session_date"] for point in body["series"]] == [
        d(back).isoformat() for back in range(5, -1, -1)
    ]
    assert points[d(5).isoformat()]["basket_index"] == pytest.approx(100.0)
    assert points[d(3).isoformat()]["basket_index"] is None
    assert points[d(1).isoformat()]["basket_index"] == pytest.approx(106.0)
    assert points[FRIDAY.isoformat()]["basket_index"] == pytest.approx(108.65)
    assert points[FRIDAY.isoformat()]["benchmark_index"] == pytest.approx(102.0)
    assert {point["index_base_date"] for point in body["series"]} == {d(5).isoformat()}
    assert points[d(1).isoformat()]["missing_count"] == 0
    assert body["latest"]["session_date"] == FRIDAY.isoformat()
    assert body["latest"]["returns"]["5"]["basket_return"] == pytest.approx(8.65)


@pytest.mark.asyncio
async def test_market_history_reads_only_what_was_known_at_as_of_or_a_pinned_generation(
    client, merged
):
    first, _ = merged
    mid_friday = get_market_calendar_service().session_open("US", FRIDAY) + timedelta(hours=1)

    async with client:
        before_close = await client.get(
            _url(), params={"market": "US", "as_of": mid_friday.isoformat()}
        )
        pinned = await client.get(
            _url(), params={"market": "US", "generation_id": str(first)}
        )

    assert before_close.json()["series"][-1]["session_date"] == d(1).isoformat()
    body = pinned.json()
    assert (body["generation_id"], body["economic_theme_id"]) == (str(first), THEME)
    assert body["series"][-1]["session_date"] == d(2).isoformat()


@pytest.mark.asyncio
async def test_market_history_refusals_carry_a_code(client, merged):
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()

    async with client:
        cases = [
            (await client.get(_url(), params={"market": "US", "days": 0}), 422, None),
            (await client.get(_url(), params={"market": "US", "days": 253}), 422, None),
            (await client.get(_url(), params={"market": "XX"}), 422, "unsupported_market"),
            (await client.get(_url(), params={"market": "US", "as_of": future}), 422, "as_of_in_future"),
            (
                await client.get(_url(), params={"market": "US", "generation_id": str(uuid4())}),
                404,
                "generation_not_found",
            ),
            (
                await client.get(_url(uuid4()), params={"market": "US"}),
                404,
                "economic_theme_history_not_found",
            ),
        ]

    for response, status, code in cases:
        assert response.status_code == status
        if code:
            assert response.json()["detail"] == {"code": code}


@pytest.mark.asyncio
async def test_market_history_without_rows_reports_why(client, merged):
    async with client:
        response = await client.get(_url(OTHER), params={"market": "HK"})

    body = response.json()
    assert (response.status_code, body["series"], body["latest"]) == (200, [], None)
    assert body["reason"] == "basket_history_unavailable"


def test_old_in_force_release_does_not_expand_lookback_price_window(
    db_session, scaffold, monkeypatch
):
    from app.services import theme_baskets

    _release(db_session, scaffold, {THEME: ["A", "B"]}, _before_open(d(350)))
    _price(db_session, "A", {d(350): 100.0, d(300): 110.0, d(5): 120.0, d(1): 126.0, d(0): 132.0})
    _price(db_session, "B", {d(350): 100.0, d(300): 90.0, d(5): 80.0, d(1): 80.0, d(0): 80.0})

    # Establish a frontier at d(1) so the next run is an incremental catch-up.
    assert _compute(now=_after_close(d(1)))["US"]["status"] == "computed"

    seen_windows = []
    real_prices = theme_baskets._prices

    def spy_prices(db, symbols, sessions):
        seen_windows.append(list(sessions))
        return real_prices(db, symbols, sessions)

    monkeypatch.setattr(theme_baskets, "_prices", spy_prices)
    report = _compute(now=NOW)
    row = _rows(db_session)[FRIDAY]

    assert report["US"]["status"] == "computed"
    assert len(seen_windows) == 1
    assert seen_windows[0][0] > d(300)
    assert len(seen_windows[0]) <= 265
    assert row.entry_date == d(350)
    # A drifted to 0.6 weight from its d(350) entry, so +10% adds 6.0%.
    assert row.returns["5"]["basket_return"] == pytest.approx(6.0)


def test_empty_calendar_window_returns_deferred(db_session, scaffold):
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(1)))
    far_past = NOW - timedelta(days=500)

    report = _compute(now=far_past)

    assert report["US"]["status"] == "deferred"
    assert report["US"]["reason"] == "no_completed_session"


def test_partial_bar_check_runs_before_price_read(db_session, scaffold, monkeypatch):
    from app.services import theme_baskets

    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(2)))
    _price(db_session, "A", {d(2): 100.0, d(1): 101.0, d(0): 102.0})
    order = []
    real_prices = theme_baskets._prices

    def spy_partial(*args, **kwargs):
        order.append("partial")
        return True

    def spy_prices(*args, **kwargs):
        order.append("prices")
        return real_prices(*args, **kwargs)

    monkeypatch.setattr(theme_baskets, "_has_active_partial_bars", spy_partial)
    monkeypatch.setattr(theme_baskets, "_prices", spy_prices)

    report = _compute(now=NOW)

    assert report["US"]["status"] == "deferred"
    assert report["US"]["reason"] == "partial_bars_active"
    assert order == ["partial"]


def test_breadth_change_uses_held_names_not_unpriced_nominal_members(db_session, scaffold):
    names = [f"H{index}" for index in range(6)]
    _release(db_session, scaffold, {THEME: names}, _before_open(d(8)))
    _release(db_session, scaffold, {THEME: names}, _before_open(d(2)))
    # H5 lacks an entry close on d(8), so the first basket holds only H0..H4.
    _rising(db_session, names, gaps={("H5", d(8))})

    _compute()
    change = _rows(db_session)[FRIDAY].breadth_change

    assert change["added_count"] == 1
    assert change["removed_count"] == 0
    assert change["eligible_count"] == 5


@pytest.mark.asyncio
async def test_market_history_bounds_days_to_completed_sessions_and_starts_late_benchmark(
    db_session, scaffold, client
):
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(5)))
    # Pending release blocks Friday so only d(5)..d(1) are cached.
    _release(db_session, scaffold, {THEME: ["A"]}, _before_open(d(0)), capture=False)
    _price(db_session, "A", {d(back): 100.0 + (5 - back) for back in range(6)})
    # Benchmark missing on d(5) but present from d(4) onward.
    _price(db_session, BENCHMARK, {d(back): 400.0 + (4 - back) * 4.0 for back in range(5)})
    _compute()

    async with client:
        one_day = await client.get(_url(), params={"market": "US", "days": 1, "as_of": NOW.isoformat()})
        six_days = await client.get(_url(), params={"market": "US", "days": 6, "as_of": NOW.isoformat()})

    # Friday is uncached, so days=1 after Friday close returns empty instead of Thursday.
    assert one_day.json()["series"] == []
    assert one_day.json()["reason"] == "basket_history_unavailable"

    points = {point["session_date"]: point for point in six_days.json()["series"]}
    assert points[d(5).isoformat()]["basket_index"] == pytest.approx(100.0)
    assert points[d(5).isoformat()]["benchmark_index"] is None
    assert points[d(4).isoformat()]["benchmark_index"] == pytest.approx(100.0)
    assert points[d(4).isoformat()]["benchmark_index_base_date"] == d(4).isoformat()
    assert points[d(1).isoformat()]["benchmark_index"] == pytest.approx(103.0)


@pytest.mark.asyncio
async def test_pinned_market_history_excludes_scans_finished_after_superseding_release(
    db_session, scaffold, client
):
    symbols = [f"P{index}" for index in range(5)]
    first = _release(db_session, scaffold, {THEME: symbols}, _before_open(d(5)))
    # Second release supersedes first one hour after d(2)'s close.
    second_at = _after_close(d(2))
    _release(db_session, scaffold, {THEME: symbols}, second_at)
    for symbol in symbols:
        _price(db_session, symbol, {d(back): 100.0 for back in range(6)})
    # Scan for d(2) finishes AFTER the superseding release.
    _scan(
        db_session,
        rows=[(symbol, _row(rs=90.0, stage=2, passes=True)) for symbol in symbols],
        completed_at=second_at + timedelta(minutes=30),
    )
    _compute()

    # Live read sees the scan; pinned read to `first` must exclude it.
    assert _rows(db_session)[d(2)].scan_id is not None
    async with client:
        pinned = await client.get(
            _url(), params={"market": "US", "generation_id": str(first), "as_of": NOW.isoformat()}
        )

    points = {point["session_date"]: point for point in pinned.json()["series"]}
    d2_point = points[d(2).isoformat()]
    assert d2_point["scan_id"] is None
    assert d2_point["breadth"]["median_rs"]["reason"] == "no_scan_for_session"
    assert d2_point["breadth"]["median_rs"]["value"] is None


def test_migration_matches_the_model_and_downgrades():
    def load():
        spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    Basket.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        module = load()
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        primary_key = sa.inspect(connection).get_pk_constraint(Basket.__tablename__)
        module.downgrade()
        remaining = set(sa.inspect(connection).get_table_names())

    buffer = io.StringIO()
    postgres = load()
    postgres.op = Operations(
        MigrationContext.configure(
            dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
        )
    )
    postgres.upgrade()

    assert diff == []
    assert primary_key["constrained_columns"] == [
        "economic_theme_id",
        "market",
        "calc_version",
        "session_date",
    ]
    assert Basket.__tablename__ not in remaining
    assert (module.revision, module.down_revision) == ("20261216_0092", "20261214_0091")
    assert f"CREATE TABLE {Basket.__tablename__}" in buffer.getvalue()

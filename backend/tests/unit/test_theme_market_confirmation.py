from __future__ import annotations

from datetime import date, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event

from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.models.stock import StockPrice
from app.services.theme_market_confirmation import read_theme_market_confirmation
from app.wiring.bootstrap import get_market_calendar_service
from tests.unit.test_economic_theme_history import _member, _publish, _scaffold, _theme
from tests.unit.test_theme_market import FRIDAY, NOW, _after_close, _get, _row, _scan

THEME = str(uuid4())
THURSDAY = date(2026, 12, 10)
BENCHMARK = get_primary_benchmark_symbol("US")


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


@pytest.fixture
def sessions():
    days = get_market_calendar_service().trading_days(
        "US", FRIDAY - timedelta(days=600), FRIDAY
    )
    return days[-252:]


def _publish_theme(db, scaffold, symbols, theme_id=THEME):
    return _publish(
        db,
        scaffold,
        [_theme(theme_id, "Memory", [_member(i, s) for i, s in enumerate(symbols, 1)])],
        published_at=NOW - timedelta(days=1),
    )


def _price(db, sessions, symbol, closes):
    db.add_all(
        StockPrice(symbol=symbol, date=sessions[-1 - back], close=price, adj_close=price)
        for back, price in closes.items()
    )
    db.commit()


def _read(db, theme_id=THEME, **kwargs):
    return read_theme_market_confirmation(db, theme_id, market="US", now=NOW, **kwargs)


def test_two_name_basket_matches_the_roadmap_arithmetic(db_session, scaffold, sessions):
    _publish_theme(db_session, scaffold, ["MU", "NVDA"])
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, "NVDA", {5: 50.0, 0: 48.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    view = _read(db_session)
    five, month = view["horizons"]["5"], view["horizons"]["21"]

    assert view["methodology"] == "current_constituents_snapshot"
    assert view["as_of_date"] == FRIDAY.isoformat()
    assert (view["price_convention"], view["return_unit"]) == ("adj_close", "percent")
    assert view["benchmark_symbol"] == BENCHMARK
    assert (five["start_date"], five["end_date"]) == (
        sessions[-6].isoformat(),
        FRIDAY.isoformat(),
    )
    assert five["basket_return"] == pytest.approx(3.0)
    assert five["benchmark_return"] == pytest.approx(1.0)
    assert five["relative_return"] == pytest.approx(2.0)
    assert five["top_contributor_share"] == pytest.approx(10 / 14)
    assert (five["eligible_count"], five["priced_count"], five["missing_count"]) == (2, 2, 0)
    assert (five["reason"], five["benchmark_reason"], five["top_contributor_reason"]) == (
        None,
        None,
        None,
    )
    assert (month["basket_return"], month["reason"], month["missing_count"]) == (
        None,
        "no_priced_members",
        2,
    )
    assert month["benchmark_reason"] == "benchmark_data_unavailable"


def test_a_flat_basket_returns_zero_and_has_no_top_contributor(
    db_session, scaffold, sessions
):
    _publish_theme(db_session, scaffold, ["MU", "NVDA"])
    _price(db_session, sessions, "MU", {5: 100.0, 0: 100.0})
    _price(db_session, sessions, "NVDA", {5: 20.0, 0: 20.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    five = _read(db_session)["horizons"]["5"]

    assert five["basket_return"] == 0.0
    assert five["reason"] is None
    assert five["relative_return"] == pytest.approx(-1.0)
    assert five["top_contributor_share"] is None
    assert five["top_contributor_reason"] == "zero_total_contribution"


def test_a_missing_benchmark_suppresses_only_the_relative_numbers(
    db_session, scaffold, sessions
):
    _publish_theme(db_session, scaffold, ["MU", "NVDA"])
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, "NVDA", {5: 50.0, 0: 48.0})

    five = _read(db_session)["horizons"]["5"]

    assert five["basket_return"] == pytest.approx(3.0)
    assert five["benchmark_return"] is None
    assert five["relative_return"] is None
    assert five["benchmark_reason"] == "benchmark_data_unavailable"


def test_a_halted_or_unadjusted_member_is_missing_not_forward_filled(
    db_session, scaffold, sessions
):
    _publish_theme(db_session, scaffold, ["MU", "HALT", "ZERO", "RAW"])
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, "HALT", {5: 50.0, 1: 60.0})
    _price(db_session, sessions, "ZERO", {5: 0.0, 0: 30.0})
    db_session.add_all(
        [
            StockPrice(symbol="RAW", date=sessions[-6], close=30.0, adj_close=None),
            StockPrice(symbol="RAW", date=FRIDAY, close=33.0, adj_close=33.0),
        ]
    )
    db_session.commit()

    five = _read(db_session)["horizons"]["5"]

    assert five["basket_return"] == pytest.approx(10.0)
    assert (five["eligible_count"], five["priced_count"], five["missing_count"]) == (4, 1, 3)


def _scan_breadth(db, scaffold, scanned, members):
    symbols = [f"S{index}" for index in range(members)]
    _publish_theme(db, scaffold, symbols)
    _scan(
        db,
        rows=[
            (symbol, _row(rs=80.0 + index, stage=3 if index == 0 else 2, passes=index % 2 == 0))
            for index, symbol in enumerate(symbols[:scanned])
        ],
    )
    return _read(db)


@pytest.mark.parametrize(("scanned", "members"), [(4, 4), (5, 7)])
def test_aggregate_breadth_is_withheld_below_five_names_or_80pct_coverage(
    db_session, scaffold, scanned, members
):
    view = _scan_breadth(db_session, scaffold, scanned, members)

    assert view["coverage"]["coverage_ratio"] == pytest.approx(scanned / members)
    for name in ("median_rs_rating", "stage_2_pct", "passes_template_pct"):
        assert view["breadth"][name] == {
            "value": None,
            "valid_count": scanned,
            "eligible_count": members,
            "reason": "insufficient_breadth_coverage",
        }


def test_aggregate_breadth_is_computed_at_five_of_six_names(db_session, scaffold):
    breadth = _scan_breadth(db_session, scaffold, 5, 6)["breadth"]

    assert breadth["median_rs_rating"]["value"] == 82.0
    assert breadth["stage_2_pct"]["value"] == pytest.approx(80.0)
    assert breadth["passes_template_pct"]["value"] == pytest.approx(60.0)
    for name in ("median_rs_rating", "stage_2_pct", "passes_template_pct"):
        assert breadth[name]["reason"] is None
        assert (breadth[name]["valid_count"], breadth[name]["eligible_count"]) == (5, 6)


def test_moving_average_and_high_breadth_count_only_gap_free_windows(
    db_session, scaffold, sessions
):
    symbols = ["UP1", "UP2", "UP3", "DOWN1", "DOWN2", "GAP"]
    _publish_theme(db_session, scaffold, symbols)
    rising = {back: 100.0 for back in range(1, 252)} | {0: 105.0}
    fallen = {back: 200.0 if back >= 10 else 100.0 for back in range(252)}
    for symbol in symbols[:3]:
        _price(db_session, sessions, symbol, rising)
    for symbol in symbols[3:5]:
        _price(db_session, sessions, symbol, fallen)
    _price(db_session, sessions, "GAP", {k: v for k, v in rising.items() if k != 100})

    breadth = _read(db_session)["breadth"]

    assert breadth["above_sma50_pct"]["value"] == pytest.approx(400 / 6)
    assert breadth["above_sma50_pct"]["valid_count"] == 6
    for name in ("above_sma200_pct", "within_10pct_of_52w_high_pct"):
        assert breadth[name]["value"] == pytest.approx(60.0)
        assert (breadth[name]["valid_count"], breadth[name]["eligible_count"]) == (5, 6)
    assert breadth["stage_2_pct"]["reason"] == "no_completed_market_scan"


def test_returns_end_on_the_scans_own_session(db_session, scaffold, sessions):
    _publish_theme(db_session, scaffold, ["MU"])
    scan = _scan(db_session, rows=[("MU", _row())], completed_at=_after_close(THURSDAY))
    _price(db_session, sessions, "MU", {6: 100.0, 1: 120.0, 0: 200.0})

    view = _read(db_session, scan_id=scan.scan_id)

    assert view["as_of_date"] == THURSDAY.isoformat()
    assert view["horizons"]["5"]["end_date"] == THURSDAY.isoformat()
    assert view["horizons"]["5"]["basket_return"] == pytest.approx(20.0)


def test_query_count_does_not_grow_with_company_count(db_session, scaffold, sessions):
    small, large = str(uuid4()), str(uuid4())
    symbols = [f"S{index:03d}" for index in range(100)]
    _publish(
        db_session,
        scaffold,
        [
            _theme(small, "Small", [_member(i, s) for i, s in enumerate(symbols[:10], 1)]),
            _theme(large, "Large", [_member(i, s) for i, s in enumerate(symbols, 1)]),
        ],
        published_at=NOW - timedelta(days=1),
    )
    _scan(db_session, rows=[(symbol, _row()) for symbol in symbols])
    for symbol in symbols:
        _price(db_session, sessions, symbol, {63: 90.0, 21: 95.0, 5: 100.0, 0: 101.0})
    engine = db_session.get_bind()

    def statements(theme_id):
        db_session.expunge_all()
        executed = []

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            view = _read(db_session, theme_id)
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return view["horizons"]["63"]["priced_count"], len(executed)

    statements(large)
    small_priced, small_count = statements(small)
    large_priced, large_count = statements(large)

    assert (small_priced, large_priced) == (10, 100)
    assert small_count == large_count


@pytest.mark.asyncio
async def test_endpoint_follows_a_merge_to_the_target_theme(db_session, scaffold, sessions):
    target = str(uuid4())
    _publish(
        db_session,
        scaffold,
        [_theme(THEME, "Memory", [_member(1, "MU")]), _theme(target, "Chips", [_member(2, "INTC")])],
        published_at=NOW - timedelta(days=2),
    )
    _publish(
        db_session,
        scaffold,
        [_theme(target, "Chips", [_member(2, "INTC")])],
        published_at=NOW - timedelta(days=1),
        redirects=[(THEME, target)],
    )
    _scan(db_session, "US", completed_at=_after_close(FRIDAY))
    _price(db_session, sessions, "INTC", {5: 100.0, 0: 105.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    response = await _get(
        db_session, f"/api/v1/economic-themes/{THEME}/market-confirmation", {"market": "us"}
    )

    body = response.json()
    assert response.status_code == 200
    assert body["market_confirmation_contract_version"] == "economic-theme-market-confirmation-v1"
    assert (body["requested_economic_theme_id"], body["economic_theme_id"]) == (THEME, target)
    assert body["market"] == "US"
    assert body["horizons"]["5"]["basket_return"] == pytest.approx(5.0)
    assert body["horizons"]["5"]["relative_return"] == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_endpoint_reports_each_refusal_with_a_code(db_session, scaffold):
    _publish_theme(db_session, scaffold, ["MU"])
    hk_scan = _scan(db_session, "HK")
    path = f"/api/v1/economic-themes/{THEME}/market-confirmation"

    cases = [
        ({"market": "XX"}, 422, "unsupported_market"),
        ({"market": "US", "generation_id": str(uuid4())}, 404, "generation_not_found"),
        ({"market": "US", "scan_id": "missing"}, 404, "scan_not_found"),
        ({"market": "US", "scan_id": hk_scan.scan_id}, 422, "scan_market_mismatch"),
    ]
    for params, status, code in cases:
        response = await _get(db_session, path, params)
        assert (response.status_code, response.json()["detail"]) == (status, {"code": code})
    unknown = await _get(
        db_session, f"/api/v1/economic-themes/{uuid4()}/market-confirmation", {"market": "US"}
    )
    assert (unknown.status_code, unknown.json()["detail"]) == (
        404,
        {"code": "economic_theme_not_found"},
    )


def test_hk_market_preserves_leading_zero_and_uses_hsi_benchmark(db_session, scaffold):
    hk_days = get_market_calendar_service().trading_days(
        "HK", FRIDAY - timedelta(days=600), FRIDAY
    )[-252:]
    _publish(
        db_session,
        scaffold,
        [_theme(THEME, "China Cloud", [_member(1, "0700.HK", market="HK")])],
        published_at=NOW - timedelta(days=1),
    )
    _price(db_session, hk_days, "0700.HK", {5: 400.0, 0: 440.0})
    _price(db_session, hk_days, get_primary_benchmark_symbol("HK"), {5: 20000.0, 0: 20400.0})

    view = read_theme_market_confirmation(db_session, THEME, market="HK", now=NOW)
    assert view["benchmark_symbol"] == "^HSI"
    assert view["horizons"]["5"]["basket_return"] == pytest.approx(10.0)
    assert view["horizons"]["5"]["benchmark_return"] == pytest.approx(2.0)
    assert view["horizons"]["5"]["relative_return"] == pytest.approx(8.0)


def test_calendar_failure_and_empty_market_degrade_cleanly(db_session, scaffold):
    _publish_theme(db_session, scaffold, ["MU"])

    class BrokenCalendar:
        def last_completed_trading_day(self, market, now):
            raise RuntimeError("calendar unavailable")

    failed = read_theme_market_confirmation(
        db_session, THEME, market="US", calendar=BrokenCalendar(), now=NOW
    )
    assert failed["as_of_date"] is None
    assert failed["breadth"]["above_sma50_pct"]["reason"] == "calendar_unavailable"
    assert failed["horizons"]["5"]["reason"] == "calendar_unavailable"
    assert failed["horizons"]["5"]["benchmark_reason"] == "calendar_unavailable"

    empty = read_theme_market_confirmation(db_session, THEME, market="HK", now=NOW)
    assert empty["coverage"]["market_securities"] == 0
    assert empty["coverage"]["coverage_ratio"] is None
    assert empty["breadth"]["median_rs_rating"]["reason"] == "no_completed_market_scan"
    assert empty["breadth"]["above_sma50_pct"]["reason"] == "insufficient_breadth_coverage"


def test_exact_ten_percent_drawdown_counts_as_within_52w_high(db_session, scaffold, sessions):
    cases = [("S0", 7.0, 6.3), ("S1", 9.9, 8.91), ("S2", 9.9, 8.91), ("S3", 7.0, 6.3), ("S4", 9.9, 8.90)]
    _publish_theme(db_session, scaffold, [symbol for symbol, _, _ in cases])
    for symbol, high, last in cases:
        closes = {back: high for back in range(1, 252)}
        closes[0] = last
        _price(db_session, sessions, symbol, closes)

    view = _read(db_session)
    assert view["breadth"]["within_10pct_of_52w_high_pct"]["value"] == pytest.approx(80.0)

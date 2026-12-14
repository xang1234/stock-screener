"""Per-market theme price summaries stored at publication."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from redis.exceptions import RedisError
from sqlalchemy import event, func, select

from app.database import SessionLocal
from app.domain.common.benchmarks import get_primary_benchmark_symbol
from app.models.theme_history import EconomicThemeMarketSummary
from app.services.theme_market_confirmation import read_theme_market_confirmation
from app.services.theme_market_summary import capture_market_summaries, catch_up
from app.wiring.bootstrap import get_market_calendar_service
from tests.unit.test_economic_theme_history import _member, _publish, _scaffold, _theme
from tests.unit.test_theme_market import FRIDAY, NOW, _after_close, _row, _scan
from tests.unit.test_theme_market_confirmation import BENCHMARK, _price

PAIR, SINGLE, EMPTY = str(uuid4()), str(uuid4()), str(uuid4())


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


@pytest.fixture
def sessions():
    days = get_market_calendar_service().trading_days("US", FRIDAY - timedelta(days=600), FRIDAY)
    return days[-252:]


def _publish_themes(db, scaffold, themes, days_ago=1):
    return _publish(db, scaffold, themes, published_at=NOW - timedelta(days=days_ago))


def _capture(db, generation_id, markets=("US",), **kwargs):
    report = capture_market_summaries(db, generation_id, markets=list(markets), now=NOW, **kwargs)
    db.commit()
    return report


def _rows(db, generation_id, market="US"):
    return {
        str(row.economic_theme_id): row
        for row in db.scalars(
            select(EconomicThemeMarketSummary).where(
                EconomicThemeMarketSummary.generation_id == generation_id,
                EconomicThemeMarketSummary.market == market,
            )
        )
    }


def test_summary_equals_the_confirmation_read_for_every_theme(db_session, scaffold, sessions):
    generation_id = _publish_themes(
        db_session,
        scaffold,
        [
            _theme(PAIR, "Memory", [_member(1, "MU"), _member(2, "NVDA"), _member(9, "0700.HK", "HK")]),
            _theme(SINGLE, "Fuel Cells", [_member(3, "BE")]),
            _theme(EMPTY, "China Cloud", [_member(4, "9988.HK", "HK")]),
        ],
    )
    _price(db_session, sessions, "MU", {63: 80.0, 21: 90.0, 5: 100.0, 0: 110.0})
    _price(db_session, sessions, "NVDA", {63: 40.0, 21: 45.0, 5: 50.0, 0: 48.0})
    _price(db_session, sessions, "BE", {63: 10.0, 21: 12.0, 5: 11.0, 0: 9.0})
    _price(db_session, sessions, BENCHMARK, {63: 380.0, 21: 390.0, 5: 400.0, 0: 404.0})
    _scan(db_session, rows=[("MU", _row(rs=91.0)), ("NVDA", _row(rs=70.0)), ("BE", _row(rs=40.0))])

    _capture(db_session, generation_id)
    rows = _rows(db_session, generation_id)

    for theme_id in (PAIR, SINGLE):
        view = read_theme_market_confirmation(db_session, theme_id, market="US", now=NOW)
        row = rows[theme_id]
        assert row.as_of_date.isoformat() == view["as_of_date"] == FRIDAY.isoformat()
        assert row.benchmark_symbol == view["benchmark_symbol"]
        assert row.eligible_count == view["coverage"]["market_securities"]
        for length in ("5", "21", "63"):
            assert getattr(row, f"rel_return_{length}d") == pytest.approx(
                view["horizons"][length]["relative_return"]
            )
        assert row.median_rs_rating == view["breadth"]["median_rs_rating"]["value"] is None
        assert row.scan_id == view["scan"]["scan_id"]
        assert row.scan_is_stale is view["scan"]["is_stale"] is False
        assert row.reason is None
    assert rows[PAIR].rel_return_5d == pytest.approx(2.0)
    assert (rows[PAIR].eligible_count, rows[PAIR].priced_count, rows[PAIR].single_stock) == (
        2,
        2,
        False,
    )
    assert (rows[SINGLE].eligible_count, rows[SINGLE].single_stock) == (1, True)
    empty = rows[EMPTY]
    assert (empty.eligible_count, empty.priced_count, empty.single_stock) == (0, 0, False)
    assert (empty.rel_return_5d, empty.reason) == (None, "no_market_members")


def test_hk_summary_keeps_the_leading_zero_and_uses_its_own_benchmark(db_session, scaffold):
    hk_days = get_market_calendar_service().trading_days("HK", FRIDAY - timedelta(days=600), FRIDAY)
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "China Cloud", [_member(1, "0700.HK", "HK")])]
    )
    _price(db_session, hk_days[-252:], "0700.HK", {5: 400.0, 0: 440.0})
    _price(db_session, hk_days[-252:], get_primary_benchmark_symbol("HK"), {5: 20000.0, 0: 20400.0})

    _capture(db_session, generation_id, markets=("HK",))
    row = _rows(db_session, generation_id, "HK")[PAIR]

    assert (row.benchmark_symbol, row.priced_count, row.single_stock) == ("^HSI", 1, True)
    assert row.rel_return_5d == pytest.approx(8.0)
    assert row.reason is None


@pytest.mark.parametrize(
    ("scanned", "members", "median"), [(4, 4, None), (5, 7, None), (5, 6, 82.0)]
)
def test_median_rs_needs_five_names_and_80pct_coverage(
    db_session, scaffold, scanned, members, median
):
    symbols = [f"S{index}" for index in range(members)]
    generation_id = _publish_themes(
        db_session,
        scaffold,
        [_theme(PAIR, "Memory", [_member(i, s) for i, s in enumerate(symbols, 1)])],
    )
    _scan(
        db_session,
        rows=[(symbol, _row(rs=80.0 + index)) for index, symbol in enumerate(symbols[:scanned])],
    )

    _capture(db_session, generation_id)

    assert _rows(db_session, generation_id)[PAIR].median_rs_rating == median


def test_capture_is_idempotent_per_market(db_session, scaffold, sessions):
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    first = _capture(db_session, generation_id)
    _price(db_session, sessions, "MU", {4: 1.0})
    again = _capture(db_session, generation_id, markets=("US", "HK"))

    assert (first["captured"], again["captured"], again["already_captured"]) == (
        ["US"],
        ["HK"],
        ["US"],
    )
    assert _rows(db_session, generation_id)[PAIR].rel_return_5d == pytest.approx(9.0)
    assert db_session.scalar(select(func.count()).select_from(EconomicThemeMarketSummary)) == 2


def test_missing_prices_and_scan_degrade_to_reasons(db_session, scaffold):
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )

    _capture(db_session, generation_id)
    row = _rows(db_session, generation_id)[PAIR]

    assert (row.priced_count, row.rel_return_21d, row.reason) == (0, None, "no_priced_members")
    assert row.as_of_date == FRIDAY
    assert (row.scan_id, row.scan_is_stale, row.median_rs_rating) == (None, None, None)


def test_a_missing_benchmark_is_the_reason_when_members_are_priced(
    db_session, scaffold, sessions
):
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )
    _price(db_session, sessions, "MU", {63: 90.0, 21: 95.0, 5: 100.0, 0: 110.0})

    _capture(db_session, generation_id)
    row = _rows(db_session, generation_id)[PAIR]

    assert (row.priced_count, row.rel_return_5d, row.reason) == (
        1,
        None,
        "benchmark_data_unavailable",
    )


def test_unreadable_calendar_is_the_reason_for_a_priced_market(db_session, scaffold):
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )

    class BrokenCalendar:
        def last_completed_trading_day(self, market, now):
            raise RuntimeError("calendar unavailable")

    _capture(db_session, generation_id, calendar=BrokenCalendar())
    row = _rows(db_session, generation_id)[PAIR]

    assert (row.as_of_date, row.priced_count, row.reason) == (None, 0, "calendar_unavailable")


def test_query_count_does_not_grow_with_theme_or_member_count(db_session, scaffold, sessions):
    def publish(count):
        return _publish_themes(
            db_session,
            scaffold,
            [
                _theme(str(uuid4()), f"T{index}", [_member(index, f"S{index:03d}")])
                for index in range(count)
            ],
            days_ago=count,
        )

    warm, small, large = publish(1), publish(2), publish(40)
    _scan(db_session, rows=[(f"S{index:03d}", _row()) for index in range(40)])
    for index in range(40):
        _price(db_session, sessions, f"S{index:03d}", {63: 90.0, 5: 100.0, 0: 101.0})
    engine = db_session.get_bind()
    _capture(db_session, warm)

    def statements(generation_id):
        db_session.expunge_all()
        executed = []

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            _capture(db_session, generation_id)
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(executed)

    assert statements(small) == statements(large)
    assert len(_rows(db_session, large)) == 40
    assert {row.priced_count for row in _rows(db_session, large).values()} == {1}


def test_catch_up_fills_the_serving_generation(db_session, scaffold):
    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )

    report = catch_up(SessionLocal)

    assert report["generation_id"] == str(generation_id)
    assert report["status"] == "captured"
    assert catch_up(SessionLocal, generation_id)["status"] == "already_captured"
    assert catch_up(SessionLocal, uuid4())["status"] == "unavailable"
    assert set(_rows(db_session, UUID(report["generation_id"]))) == {PAIR}


def test_cli_prints_the_catch_up_report(db_session, scaffold, capsys):
    from app.scripts.theme_market_summary import main
    from app.wiring.bootstrap import clear_runtime_services

    generation_id = _publish_themes(
        db_session, scaffold, [_theme(PAIR, "Memory", [_member(1, "MU")])]
    )

    clear_runtime_services()
    assert main(["--generation-id", str(generation_id)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["generation_id"], report["status"]) == (str(generation_id), "captured")


def test_delayed_capture_anchors_scan_and_sessions_to_publication_time(
    db_session, scaffold, sessions
):
    earlier_sessions = sessions[:-1]
    earlier_day = earlier_sessions[-1]
    later_day = sessions[-1]
    published_at = _after_close(earlier_day) + timedelta(minutes=30)
    generation_id = _publish(
        db_session,
        scaffold,
        [_theme(PAIR, "Memory", [_member(1, "MU")])],
        published_at=published_at,
    )
    _price(db_session, earlier_sessions, "MU", {5: 100.0, 0: 105.0})
    _price(db_session, earlier_sessions, BENCHMARK, {5: 400.0, 0: 404.0})
    _price(db_session, sessions, "MU", {0: 150.0})
    _price(db_session, sessions, BENCHMARK, {0: 404.0})
    earlier_scan = _scan(
        db_session,
        rows=[("MU", _row(rs=75.0))],
        completed_at=_after_close(earlier_day),
    )
    _scan(
        db_session,
        rows=[("MU", _row(rs=95.0))],
        completed_at=_after_close(later_day),
    )

    report = capture_market_summaries(db_session, generation_id, markets=["US"])
    db_session.commit()
    row = _rows(db_session, generation_id)[PAIR]

    assert report["captured"] == ["US"]
    assert row.as_of_date == earlier_day
    assert row.scan_id == earlier_scan.scan_id
    assert row.rel_return_5d == pytest.approx(4.0)


def test_capture_defers_market_with_active_partial_bar_markers_until_settled(
    db_session, scaffold, sessions, monkeypatch
):
    generation_id = _publish(
        db_session,
        scaffold,
        [_theme(PAIR, "Memory", [_member(1, "MU")])],
        published_at=NOW,
    )
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    markers = {
        "partial_bar:MU": json.dumps(
            {
                "fetch_timestamp": datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc).isoformat(),
                "market": "US",
                "needs_refresh_after_close": True,
            }
        )
    }

    class FakeRedis:
        def mget(self, keys):
            return [markers.get(key) for key in keys]

    monkeypatch.setattr(
        "app.services.redis_pool.get_coordination_redis_client",
        lambda: FakeRedis(),
    )

    deferred = _capture(db_session, generation_id)
    assert (deferred["captured"], deferred["deferred"]) == ([], ["US"])
    assert _rows(db_session, generation_id) == {}
    assert catch_up(SessionLocal, generation_id)["status"] == "deferred"

    markers.clear()
    settled = _capture(db_session, generation_id)
    assert (settled["captured"], settled["deferred"]) == (["US"], [])
    assert _rows(db_session, generation_id)[PAIR].rel_return_5d == pytest.approx(9.0)


def test_capture_defers_when_partial_bar_check_errors(
    db_session, scaffold, sessions, monkeypatch
):
    generation_id = _publish(
        db_session,
        scaffold,
        [_theme(PAIR, "Memory", [_member(1, "MU")])],
        published_at=NOW,
    )
    _price(db_session, sessions, "MU", {5: 100.0, 0: 110.0})
    _price(db_session, sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    class FailingRedis:
        def mget(self, keys):
            raise RedisError("coordination redis unavailable")

    monkeypatch.setattr(
        "app.services.redis_pool.get_coordination_redis_client",
        lambda: FailingRedis(),
    )

    report = _capture(db_session, generation_id)

    assert (report["captured"], report["deferred"]) == ([], ["US"])
    assert _rows(db_session, generation_id) == {}
    assert catch_up(SessionLocal, generation_id)["status"] == "deferred"


def test_partial_bar_after_summary_window_does_not_block_historical_backfill(
    db_session, scaffold, sessions, monkeypatch
):
    earlier_sessions = sessions[:-1]
    earlier_day = earlier_sessions[-1]
    generation_id = _publish(
        db_session,
        scaffold,
        [_theme(PAIR, "Memory", [_member(1, "MU")])],
        published_at=_after_close(earlier_day) + timedelta(minutes=30),
    )
    _price(db_session, earlier_sessions, "MU", {5: 100.0, 0: 105.0})
    _price(db_session, earlier_sessions, BENCHMARK, {5: 400.0, 0: 404.0})

    class FakeRedis:
        def mget(self, keys):
            friday_intraday = json.dumps(
                {
                    "fetch_timestamp": datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc).isoformat(),
                    "market": "US",
                    "needs_refresh_after_close": True,
                }
            )
            return [friday_intraday if key == "partial_bar:MU" else None for key in keys]

    monkeypatch.setattr(
        "app.services.redis_pool.get_coordination_redis_client",
        lambda: FakeRedis(),
    )

    report = capture_market_summaries(db_session, generation_id, markets=["US"])
    db_session.commit()

    assert (report["captured"], report["deferred"]) == (["US"], [])
    assert _rows(db_session, generation_id)[PAIR].as_of_date == earlier_day

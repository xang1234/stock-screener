"""Rotation: channel percentiles against captured history 7 and 28 days back."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event

from app.database import SessionLocal
from app.models.theme_basket import EconomicThemeBasketSession as Basket
from app.models.theme_history import EconomicThemeHistoryGeneration as Generation
from app.services.theme_baskets import CALC_VERSION
from app.services.theme_history import capture_generation
from app.services.theme_rotation import ThemeRotationNotFound, read_rotation
from tests.unit.test_economic_theme_history import (
    T0,
    _member,
    _publish,
    _scaffold,
    _theme,
)
from tests.unit.test_theme_market import _get, _scan

NEWS = "narrative_attention"
FUND = "fundamental_attention"
TECH = "technical_attention"
BROAD = "broad_confirmation"
NOW = T0 + timedelta(days=40)
A, B, C = str(uuid4()), str(uuid4()), str(uuid4())


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


def _ladder(size, placed):
    """Raws 0..size-1, so position k has percentile 100 * k / (size - 1)."""

    at = {position: theme_id for theme_id, position in placed.items()}
    return {at.get(k) or str(uuid4()): float(k) for k in range(size)}


def _release(db, scaffold, raws, *, at, formula="metrics-v1", capture=True, redirects=(), members=None):
    """Publish every theme ``raws`` ranks (view -> theme -> raw), captured by default."""

    ids = list(dict.fromkeys(theme_id for values in raws.values() for theme_id in values))
    generation_id = _publish(
        db,
        scaffold,
        [_theme(theme_id, f"Theme {theme_id[:4]}", (members or {}).get(theme_id, ())) for theme_id in ids],
        published_at=at,
        raws=raws,
        formula=formula,
        redirects=redirects,
    )
    if capture:
        assert capture_generation(SessionLocal, generation_id, source="test")["status"] == "captured"
    return generation_id


def _read(db, **kwargs):
    return read_rotation(db, **{"market": "US", "as_of": NOW + timedelta(hours=1), **kwargs})


def _theme_of(view, theme_id):
    return next(row for row in view["themes"] if row["economic_theme_id"] == theme_id)


def _change(view, theme_id, channel, window="7d"):
    return _theme_of(view, theme_id)["channels"][channel]["changes"][window]


@pytest.mark.parametrize(
    ("offset", "found"),
    [
        (timedelta(0), True),
        (-timedelta(days=3), True),
        (-timedelta(days=3, seconds=1), False),
        (timedelta(seconds=1), False),
    ],
    ids=["at-target", "three-days-before", "just-outside", "after-target"],
)
def test_baseline_is_a_capture_within_three_days_at_or_before_the_target(
    db_session, scaffold, offset, found
):
    baseline = _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=7) + offset)
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW)

    window = _read(db_session)["windows"]["7d"]

    assert window["target_at"] == (NOW - timedelta(days=7)).isoformat()
    if found:
        assert (window["baseline_generation_id"], window["reason"]) == (str(baseline), None)
        assert window["baseline_published_at"] == (NOW - timedelta(days=7) + offset).isoformat()
    else:
        assert (window["baseline_generation_id"], window["reason"]) == (None, "baseline_unavailable")
        assert _change(_read(db_session), A, NEWS)["reason"] == "baseline_unavailable"


def test_the_latest_capture_in_the_window_is_the_baseline(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=9))
    later = _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW - timedelta(days=8))
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW)

    assert _read(db_session)["windows"]["7d"]["baseline_generation_id"] == str(later)


def test_changes_print_both_cohorts_and_the_dates_compared(db_session, scaffold):
    # Five ranked a week ago, three now: A moves from the middle to the top.
    _release(db_session, scaffold, {NEWS: _ladder(5, {A: 2})}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: _ladder(3, {A: 2})}, at=NOW)

    view = _read(db_session)
    news = _theme_of(view, A)["channels"][NEWS]

    assert (view["ranking_cohorts"][NEWS]["size"], view["windows"]["7d"]["ranking_cohorts"][NEWS]["size"]) == (3, 5)
    assert view["windows"]["7d"]["baseline_published_at"] == (NOW - timedelta(days=7)).isoformat()
    assert (news["percentile"], news["rank"]) == (100.0, 1)
    assert news["changes"]["7d"] == {
        "percentile_change": 50.0,
        "rank_change": 2,
        "baseline_percentile": 50.0,
        "baseline_rank": 3,
        "reason": None,
    }


def test_changes_land_exactly_on_threshold_values(db_session, scaffold):
    _release(
        db_session,
        scaffold,
        {FUND: _ladder(21, {A: 13}), TECH: _ladder(16, {B: 2}), NEWS: _ladder(5, {C: 2})},
        at=NOW - timedelta(days=7),
    )
    _release(
        db_session,
        scaffold,
        {FUND: _ladder(5, {A: 3}), TECH: _ladder(31, {B: 7}), NEWS: _ladder(5, {C: 2})},
        at=NOW,
    )

    view = _read(db_session)

    # 65 -> 75 is exactly ten points; 13.33... -> 23.33... is ten points that
    # float subtraction puts at 9.999999999999998.
    assert _change(view, A, FUND)["percentile_change"] == 10.0
    assert _theme_of(view, A)["channels"][FUND]["percentile"] == 75.0
    assert _change(view, B, TECH)["percentile_change"] == 10.0
    assert _theme_of(view, C)["channels"][NEWS]["percentile"] == 50.0
    assert _change(view, C, NEWS)["percentile_change"] == 0.0


def test_a_channel_unranked_at_either_end_has_no_change(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}, TECH: {B: 1, C: 2}}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}, TECH: {A: 1, C: 2}}, at=NOW)

    view = _read(db_session)
    fund = _theme_of(view, A)["channels"][FUND]

    assert _change(view, A, TECH)["reason"] == "channel_unavailable"
    assert _change(view, A, TECH)["percentile_change"] is None
    assert (fund["percentile"], fund["reason"]) == (None, "no_selected_support")
    assert _change(view, A, FUND)["reason"] == "channel_unavailable"
    assert _change(view, A, NEWS) == {
        "percentile_change": 100.0,
        "rank_change": 1,
        "baseline_percentile": 0.0,
        "baseline_rank": 2,
        "reason": None,
    }


def test_a_theme_new_since_the_baseline_has_no_change(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: {A: 1, C: 2}}, at=NOW)

    assert _change(_read(db_session), C, NEWS)["reason"] == "baseline_unavailable"


def test_an_unverified_cohort_suppresses_only_its_view(db_session, scaffold):
    baseline = _release(
        db_session, scaffold, {NEWS: {A: 1, B: 2}, TECH: {A: 1, B: 2}}, at=NOW - timedelta(days=7)
    )
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}, TECH: {A: 2, B: 1}}, at=NOW)
    # Stands in for a capture whose sealed metric rows could not reproduce the cohort.
    header = db_session.get(Generation, baseline)
    header.ranking_cohorts = {
        **header.ranking_cohorts,
        NEWS: {"status": "unknown", "size": None, "reason": "ranking_population_unverified"},
    }
    db_session.commit()

    view = _read(db_session)

    assert _change(view, A, NEWS)["reason"] == "cohort_unverified"
    assert _change(view, A, NEWS)["percentile_change"] is None
    assert _change(view, A, TECH)["percentile_change"] == 100.0


def test_a_release_history_lacks_suppresses_the_window_and_breaks_the_trail(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=28))
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=7))
    missing = _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW - timedelta(days=3), capture=False)
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW)

    view = _read(db_session)
    trail = _theme_of(view, A)["trail"]

    assert view["windows"]["7d"]["reason"] == "gap_in_history"
    assert view["windows"]["28d"]["reason"] == "gap_in_history"
    assert _change(view, A, NEWS) == {
        "percentile_change": None,
        "rank_change": None,
        "baseline_percentile": 0.0,
        "baseline_rank": 2,
        "reason": "gap_in_history",
    }
    assert [point["break_before"] for point in trail] == [None, None, "gap_in_history"]
    assert str(missing) not in {point["generation_id"] for point in trail}


def test_an_uncaptured_release_as_the_only_candidate_is_a_gap(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=7), capture=False)
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW)

    assert _read(db_session)["windows"]["7d"]["reason"] == "gap_in_history"


def test_a_methodology_change_suppresses_the_comparison(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW, formula="metrics-v2")

    view = _read(db_session)

    assert (view["windows"]["7d"]["reason"], view["metrics_formula_version"]) == (
        "methodology_changed",
        "metrics-v2",
    )
    assert view["windows"]["7d"]["metrics_formula_version"] == "metrics-v1"
    assert _change(view, A, NEWS)["percentile_change"] is None
    assert [point["break_before"] for point in _theme_of(view, A)["trail"]] == [None, "methodology_changed"]


def test_tied_themes_share_a_rank_and_each_move_from_their_own(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 3, C: 2}}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: {A: 5, B: 5, C: 1}}, at=NOW)

    view = _read(db_session)
    a, b = (_theme_of(view, theme_id)["channels"][NEWS] for theme_id in (A, B))

    assert (a["rank"], a["tied_count"], a["percentile"]) == (1, 2, 75.0)
    assert (b["rank"], b["tied_count"], b["percentile"]) == (1, 2, 75.0)
    assert (a["changes"]["7d"]["rank_change"], b["changes"]["7d"]["rank_change"]) == (2, 0)


def test_trail_holds_each_capture_from_the_28_day_baseline_to_now(db_session, scaffold):
    for back in range(30, -1, -1):
        # A climbs a place in a three-theme cohort every ten days.
        _release(
            db_session,
            scaffold,
            {NEWS: {A: float(2 - back // 11), B: 1.5, C: 0.5}, TECH: {A: 1, B: 2}, BROAD: {A: 1}},
            at=NOW - timedelta(days=back),
        )

    view = _read(db_session)
    trail = _theme_of(view, A)["trail"]

    assert view["windows"]["28d"]["baseline_published_at"] == (NOW - timedelta(days=28)).isoformat()
    assert len(trail) == 29
    assert [point["published_at"] for point in trail] == [
        (NOW - timedelta(days=back)).isoformat() for back in range(28, -1, -1)
    ]
    assert trail[0] == {
        "generation_id": view["windows"]["28d"]["baseline_generation_id"],
        "published_at": (NOW - timedelta(days=28)).isoformat(),
        "fundamental_percentile": None,
        "technical_percentile": 0.0,
        "narrative_percentile": 0.0,
        "narrative_rank": 3,
        "broad_confirmation_rank": 1,
        "break_before": None,
    }
    assert (trail[-1]["narrative_percentile"], trail[-1]["narrative_rank"]) == (100.0, 1)
    assert _change(view, A, NEWS, "28d")["percentile_change"] == 100.0


def test_a_merged_theme_compares_with_the_best_of_its_lineage(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 3, B: 1, C: 2}}, at=NOW - timedelta(days=7))
    _release(db_session, scaffold, {NEWS: {B: 2, C: 1}}, at=NOW, redirects=[(A, B)])

    view = _read(db_session)

    assert {row["economic_theme_id"] for row in view["themes"]} == {B, C}
    assert _change(view, B, NEWS)["baseline_rank"] == 1
    assert _change(view, B, NEWS)["baseline_percentile"] == 100.0


def test_members_count_unique_securities_overall_and_in_the_market(db_session, scaffold):
    members = {A: [_member(1, "MU"), _member(1, "MU", kind="supplier"), _member(2, "0700.HK", "HK")]}
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW, members=members)

    theme = _theme_of(_read(db_session), A)

    assert (theme["member_count"], theme["market_member_count"]) == (2, 1)


# Market strength uses the real US calendar around the week of 2026-12-07.
WEDNESDAY, THURSDAY, FRIDAY = date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)


def _after_close(day):
    return datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=23)


def _basket(db, theme_id, day, *, rel21, scan_id=None):
    db.add(
        Basket(
            economic_theme_id=UUID(theme_id),
            market="US",
            calc_version=CALC_VERSION,
            session_date=day,
            generation_id=uuid4(),
            entry_date=day,
            benchmark_symbol="SPY",
            benchmark_close=400.0,
            eligible_count=5,
            priced_count=5,
            segment_growth=1.0,
            reason=None,
            returns={
                "21": {"relative_return": rel21, "reason": None, "benchmark_reason": None},
                "63": {"relative_return": None, "reason": "insufficient_history", "benchmark_reason": None},
            },
            breadth={"median_rs": {"value": 80.0, "valid_count": 5, "eligible_count": 5, "reason": None}},
            breadth_change={},
            scan_id=scan_id,
        )
    )
    db.commit()


def test_market_strength_is_the_latest_basket_session_completed_by_the_cutoff(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=_after_close(WEDNESDAY))
    for offset, day in enumerate((WEDNESDAY, THURSDAY, FRIDAY)):
        _basket(db_session, A, day, rel21=float(offset))

    view = _read(db_session, as_of=_after_close(THURSDAY))
    strength = _theme_of(view, A)["market_strength"]

    assert view["market_strength"]["last_completed_session"] == THURSDAY.isoformat()
    assert strength == {
        "as_of_date": THURSDAY.isoformat(),
        "benchmark_symbol": "SPY",
        "rel_return_21d": 1.0,
        "rel_return_21d_reason": None,
        "rel_return_63d": None,
        "rel_return_63d_reason": "insufficient_history",
        "median_rs": 80.0,
        "median_rs_reason": None,
        "eligible_count": 5,
        "priced_count": 5,
        "reason": None,
    }
    assert _theme_of(view, B)["market_strength"]["reason"] == "basket_unavailable"


def test_a_pinned_generation_reads_market_strength_before_its_successor(db_session, scaffold):
    pinned = _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=_after_close(WEDNESDAY))
    # The successor is published before Thursday's open.
    _release(
        db_session,
        scaffold,
        {NEWS: {A: 2, B: 1}},
        at=datetime.combine(THURSDAY, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=12),
    )
    for offset, day in enumerate((WEDNESDAY, THURSDAY, FRIDAY)):
        _basket(db_session, A, day, rel21=float(offset))

    view = _read(db_session, as_of=_after_close(FRIDAY), generation_id=pinned)

    assert view["generation_id"] == str(pinned)
    assert _theme_of(view, A)["market_strength"]["as_of_date"] == WEDNESDAY.isoformat()


def test_a_scan_that_finished_after_the_cutoff_leaves_median_rs_unknown(db_session, scaffold):
    _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=_after_close(WEDNESDAY))
    late = _scan(db_session, completed_at=_after_close(FRIDAY))
    db_session.commit()
    _basket(db_session, A, THURSDAY, rel21=1.0, scan_id=late.scan_id)

    strength = _theme_of(_read(db_session, as_of=_after_close(THURSDAY)), A)["market_strength"]

    assert (strength["median_rs"], strength["median_rs_reason"]) == (None, "scan_after_cutoff")
    assert strength["rel_return_21d"] == 1.0


def test_an_uncaptured_newer_release_is_reported(db_session, scaffold):
    current = _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW - timedelta(days=1))
    _release(db_session, scaffold, {NEWS: {A: 2, B: 1}}, at=NOW, capture=False)

    view = _read(db_session)

    assert (view["generation_id"], view["reason"]) == (str(current), "newer_publication_uncaptured")
    assert view["as_of"] == (NOW - timedelta(microseconds=1)).isoformat()


def test_no_captured_history_is_not_found(db_session, scaffold):
    with pytest.raises(ThemeRotationNotFound, match="economic_theme_history_not_found"):
        _read(db_session)
    with pytest.raises(ThemeRotationNotFound, match="generation_not_found"):
        _read(db_session, generation_id=uuid4())


def test_query_count_does_not_grow_with_themes(db_session, scaffold):
    def seed(count, start):
        ids = [str(uuid4()) for _ in range(count)]
        raws = {view: {theme_id: float(index) for index, theme_id in enumerate(ids)} for view in (NEWS, TECH, FUND, BROAD)}
        # Captures 28 and 7 days back, a gap 3 days back, and now.
        for back in (28, 7, 3, 0):
            _release(db_session, scaffold, raws, at=start - timedelta(days=back), capture=back != 3)
        for theme_id in ids:
            _basket(db_session, theme_id, THURSDAY, rel21=1.0)
        return start

    def statements(start):
        db_session.expunge_all()
        executed = []
        engine = db_session.get_bind()

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            themes = _read(db_session, as_of=start + timedelta(hours=1))["themes"]
        finally:
            event.remove(engine, "before_cursor_execute", record)
        assert {theme["market_strength"]["as_of_date"] for theme in themes} == {THURSDAY.isoformat()}
        assert {len(theme["trail"]) for theme in themes} == {3}
        return len(themes), len(executed)

    # The second window starts after the first one's last release.
    small_at, large_at = seed(10, NOW), seed(100, NOW + timedelta(days=40))
    small, large = statements(small_at), statements(large_at)

    assert (small[0], large[0]) == (10, 100)
    assert small[1] == large[1]


@pytest.mark.asyncio
async def test_rotation_route_is_not_read_as_a_theme_id(db_session, scaffold):
    generation_id = _release(db_session, scaffold, {NEWS: {A: 1, B: 2}}, at=NOW)
    path = "/api/v1/economic-themes/rotation"

    ok = await _get(db_session, path, {"market": " us "})
    pinned = await _get(db_session, path, {"market": "US", "generation_id": str(generation_id)})
    unknown_market = await _get(db_session, path, {"market": "XX"})
    no_market = await _get(db_session, path)
    missing = await _get(db_session, path, {"market": "US", "generation_id": str(uuid4())})
    future = await _get(db_session, path, {"market": "US", "as_of": "2999-01-01T00:00:00Z"})

    assert ok.status_code == 200
    assert (ok.json()["market"], ok.json()["rotation_contract_version"]) == ("US", "economic-theme-rotation-v1")
    assert pinned.json()["generation_id"] == str(generation_id)
    assert (unknown_market.status_code, unknown_market.json()["detail"]) == (422, {"code": "unsupported_market"})
    assert no_market.status_code == 422
    assert (missing.status_code, missing.json()["detail"]) == (404, {"code": "generation_not_found"})
    assert (future.status_code, future.json()["detail"]) == (422, {"code": "as_of_in_future"})

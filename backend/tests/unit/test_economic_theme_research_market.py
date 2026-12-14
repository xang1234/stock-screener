"""Research list v2: tickers, stored price summaries and rank history."""

from __future__ import annotations

from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event

from app.config import settings
from app.database import SessionLocal
from app.services.theme_history import capture_generation
from app.services.theme_market_summary import capture_market_summaries
from app.services.theme_research import (
    RANKING_VIEWS,
    ThemeResearch,
    read_theme_research,
)
from tests.unit.test_economic_theme_history import T0, _member, _publish, _scaffold
from tests.unit.test_economic_theme_history import _theme as _published_theme
from tests.unit.test_economic_theme_research import _catalog
from tests.unit.test_economic_theme_research import _theme as _catalog_theme
from tests.unit.test_theme_market import FRIDAY, NOW, _get

NEWS = "narrative_attention"
A, B, C = str(uuid4()), str(uuid4()), str(uuid4())


@pytest.fixture
def scaffold(db_session):
    return _scaffold(db_session)


def _exposure(symbol, market="US", strength=0.5, directness=None, rationale=None):
    return {
        "exposure_id": str(uuid4()),
        "security_id": symbol and f"sec:{symbol}:{market}",
        "canonical_symbol": symbol,
        "market": market,
        "exposure_kind": "constituent",
        "exposure_strength": strength,
        "payload": {"directness": directness, "rationale": rationale},
    }


def _theme_in(view, theme_id):
    return next(row for row in view["themes"] if row["economic_theme_id"] == theme_id)


def _release(db, scaffold, ranks, *, days, capture=True, redirects=(), themes=None):
    """Publish themes ranked in News by ``ranks`` (theme -> rank) ``days`` after T0."""

    generation_id = _publish(
        db,
        scaffold,
        themes or [_published_theme(theme_id, theme_id[:4]) for theme_id in ranks],
        published_at=T0 + timedelta(days=days),
        raws={NEWS: {theme_id: 100.0 - rank for theme_id, rank in ranks.items()}},
        redirects=redirects,
    )
    if capture:
        capture_generation(SessionLocal, generation_id, source="test")
    return generation_id


def _list(db, generation_id, market="US"):
    return read_theme_research(db, generation_id).list_view(market)


def test_top_symbols_put_the_market_first_then_strength_then_symbol(db_session, scaffold):
    theme = _published_theme(A, "Chips")
    theme["constituents"] = [
        _exposure("MU", strength=0.5),
        _exposure("MU", strength=0.7, directness="direct"),
        _exposure("NVDA", strength=0.9),
        _exposure("0700.HK", "HK", strength=0.95),
        _exposure("AMD", strength=None),
        _exposure("INTC", strength=0.2),
        _exposure("TSM", strength=0.6),
        _exposure(None),
    ]
    generation_id = _publish(db_session, scaffold, [theme], published_at=NOW)

    def symbols(market):
        top = _theme_in(_list(db_session, generation_id, market), A)["top_symbols"]
        return [(row["symbol"], row["exposure_strength"]) for row in top]

    assert symbols("US") == [("NVDA", 0.9), ("MU", 0.7), ("TSM", 0.6), ("INTC", 0.2), ("AMD", None)]
    assert symbols("HK") == [("0700.HK", 0.95), ("NVDA", 0.9), ("MU", 0.7), ("TSM", 0.6), ("INTC", 0.2)]
    assert _theme_in(_list(db_session, generation_id), A)["top_symbols"][1] == {
        "symbol": "MU",
        "market": "US",
        "exposure_strength": 0.7,
        "directness": "direct",
    }


def test_channel_activity_and_rationale_come_from_the_published_catalog():
    catalog, population = _catalog(
        [
            _catalog_theme(
                A,
                "Chips",
                constituents=[_exposure("MU", rationale="HBM supplier to every accelerator")],
            )
        ],
        raws={NEWS: {A: 3.0}},
    )
    catalog["themes"][0]["metrics"][NEWS]["components"]["daily_contribution_count"] = 2
    research = ThemeResearch(catalog, population)

    summary = research.list_view()["themes"][0]
    detail = research.detail_view(A)["theme"]

    assert summary["channel_activity"] == {
        "technical_attention": None,
        "fundamental_attention": None,
        "narrative_attention": 2,
    }
    assert detail["channel_activity"] == summary["channel_activity"]
    assert detail["exposures"][0]["exposures"][0]["rationale"] == (
        "HBM supplier to every accelerator"
    )
    assert detail["first_seen_at"] is None
    assert research.list_view()["research_contract_version"] == "economic-theme-research-v2"


def test_market_summary_is_the_stored_row_or_none(db_session, scaffold):
    generation_id = _publish(
        db_session,
        scaffold,
        [_published_theme(A, "Memory", [_member(1, "MU")])],
        published_at=NOW - timedelta(days=1),
    )
    capture_market_summaries(db_session, generation_id, markets=["US"], now=NOW)
    db_session.commit()

    us = _list(db_session, generation_id)
    hk = _list(db_session, generation_id, "HK")

    assert us["market"] == "US"
    assert _theme_in(us, A)["market_summary"] == {
        "market": "US",
        "as_of_date": FRIDAY.isoformat(),
        "benchmark_symbol": "SPY",
        "eligible_count": 1,
        "priced_count": 0,
        "single_stock": True,
        "rel_return_5d": None,
        "rel_return_21d": None,
        "rel_return_63d": None,
        "median_rs_rating": None,
        "scan_id": None,
        "scan_is_stale": None,
        "reason": "no_priced_members",
    }
    assert (hk["market"], _theme_in(hk, A)["market_summary"]) == ("HK", None)


def test_rank_change_compares_with_the_week_old_baseline(db_session, scaffold):
    baseline = _release(db_session, scaffold, {A: 1, B: 2, C: 3}, days=0)
    current = _release(db_session, scaffold, {A: 2, B: 1, C: 3}, days=8, capture=False)

    view = _list(db_session, current)
    moves = {theme_id: _theme_in(view, theme_id)["rank_change"] for theme_id in (A, B, C)}

    assert view["history_window"] == {
        "baseline_generation_id": str(baseline),
        "baseline_published_at": T0.isoformat(),
        "publications_count": 1,
        "unchanged_since": None,
        "has_gap": False,
        "reason": None,
    }
    assert [moves[theme_id][NEWS]["delta"] for theme_id in (A, B, C)] == [-1, 1, 0]
    assert moves[A][NEWS] == {
        "previous_rank": 1,
        "delta": -1,
        "previous_published_at": T0.isoformat(),
    }
    assert set(moves[A]) == set(RANKING_VIEWS)
    assert moves[A]["technical_attention"] == {
        "previous_rank": None,
        "delta": None,
        "previous_published_at": T0.isoformat(),
    }


def test_rank_change_follows_a_merge_back_to_the_baseline(db_session, scaffold):
    _release(db_session, scaffold, {A: 2, B: 1}, days=0)
    current = _release(db_session, scaffold, {B: 1}, days=8, capture=False, redirects=[(A, B)])

    move = _theme_in(_list(db_session, current), B)["rank_change"][NEWS]

    assert (move["previous_rank"], move["delta"]) == (1, 0)


def test_a_history_gap_leaves_every_rank_change_unknown(db_session, scaffold):
    _release(db_session, scaffold, {A: 1, B: 2}, days=0)
    _release(db_session, scaffold, {A: 1, B: 2}, days=4, capture=False)
    current = _release(db_session, scaffold, {A: 2, B: 1}, days=8, capture=False)

    view = _list(db_session, current)

    assert (view["history_window"]["has_gap"], view["history_window"]["reason"]) == (
        True,
        "history_gap",
    )
    assert [_theme_in(view, theme_id)["rank_change"] for theme_id in (A, B)] == [None, None]


def test_unchanged_since_counts_identical_captured_releases(db_session, scaffold):
    first = _release(db_session, scaffold, {A: 1, B: 2}, days=0)
    _release(db_session, scaffold, {A: 1, B: 2}, days=1)
    current = _release(db_session, scaffold, {A: 1, B: 2}, days=2, capture=False)

    view = _list(db_session, current)

    assert view["history_window"] == {
        "baseline_generation_id": None,
        "baseline_published_at": None,
        "publications_count": 3,
        "unchanged_since": T0.isoformat(),
        "has_gap": False,
        "reason": "baseline_unavailable",
    }
    assert _theme_in(view, A)["rank_change"] is None
    assert _theme_in(view, A)["first_seen_at"] == T0.isoformat()
    assert _theme_in(view, A)["first_seen_at"] == _theme_in(_list(db_session, first), A)[
        "first_seen_at"
    ]


@pytest.mark.parametrize(
    ("ranks", "middle", "captured"),
    [({A: 1, B: 2}, {A: 2, B: 1}, True), ({}, {}, False)],
    ids=["a_rank_moved", "an_uncaptured_release_with_nothing_ranked"],
)
def test_unchanged_since_stops_at_a_change_or_a_gap(db_session, scaffold, ranks, middle, captured):
    themes = [_published_theme(theme_id, theme_id[:4]) for theme_id in (A, B)]
    _release(db_session, scaffold, ranks, days=0, themes=themes)
    _release(db_session, scaffold, middle, days=1, capture=captured, themes=themes)
    current = _release(db_session, scaffold, ranks, days=2, capture=False, themes=themes)

    window = _list(db_session, current)["history_window"]

    assert (window["publications_count"], window["unchanged_since"]) == (1, None)


def test_first_seen_follows_lineage_and_skips_uncaptured_releases(db_session, scaffold):
    _release(db_session, scaffold, {A: 1}, days=0)
    _release(db_session, scaffold, {B: 1}, days=1)
    current = _release(
        db_session,
        scaffold,
        {B: 1, C: 2},
        days=2,
        capture=False,
        redirects=[(A, B)],
    )

    view = _list(db_session, current)
    detail = read_theme_research(db_session, current).detail_view(A)["theme"]

    assert _theme_in(view, B)["first_seen_at"] == T0.isoformat()
    assert _theme_in(view, C)["first_seen_at"] is None
    assert (detail["economic_theme_id"], detail["first_seen_at"]) == (B, T0.isoformat())


def test_market_list_query_count_does_not_grow_with_themes(db_session, scaffold):
    def release(count, days):
        ranks = {str(uuid4()): rank for rank in range(1, count + 1)}
        return _release(db_session, scaffold, ranks, days=days, capture=False)

    small, large = release(3, 0), release(30, 1)
    engine = db_session.get_bind()

    def statements(generation_id):
        db_session.expunge_all()
        executed = []

        def record(*args):
            executed.append(args[2])

        event.listen(engine, "before_cursor_execute", record)
        try:
            themes = _list(db_session, generation_id)["themes"]
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(themes), len(executed)

    (small_themes, small_count), (large_themes, large_count) = statements(small), statements(large)

    assert (small_themes, large_themes) == (3, 30)
    assert small_count == large_count


@pytest.mark.asyncio
async def test_endpoint_takes_a_market_and_refuses_an_unknown_one(db_session, scaffold):
    generation_id = _publish(
        db_session,
        scaffold,
        [_published_theme(A, "China Cloud", [_member(1, "0700.HK", "HK")])],
        published_at=NOW - timedelta(days=1),
    )
    capture_market_summaries(db_session, generation_id, markets=["HK"], now=NOW)
    db_session.commit()
    path = "/api/v1/economic-themes"

    hk = await _get(db_session, path, {"research": "true", "market": " hk "})
    default = await _get(db_session, path, {"research": "true"})
    unknown = await _get(db_session, path, {"research": "true", "market": "XX"})

    assert hk.status_code == 200
    body = hk.json()
    assert (body["market"], body["research_contract_version"]) == ("HK", "economic-theme-research-v2")
    theme = _theme_in(body, A)
    assert theme["market_summary"]["benchmark_symbol"] == "^HSI"
    assert theme["top_symbols"][0]["symbol"] == "0700.HK"
    assert default.json()["market"] == settings.enabled_markets_list[0]
    assert (unknown.status_code, unknown.json()["detail"]) == (422, {"code": "unsupported_market"})

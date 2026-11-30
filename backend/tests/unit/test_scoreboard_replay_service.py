from __future__ import annotations

from app.scanners import scan_orchestrator

from app.infra.db.models.relative_strength import StockRsPlacementSnapshot
from app.models.stock_universe import StockUniverse
from app.scripts.scoreboard_ledger import Origin, canonical_line, definition_hash, parse_line
from app.services.market_calendar_service import MarketCalendarService
from app.services.preset_screens import PRESET_SCREENS, resolve_preset_screens_for_defaults
from app.services.scoreboard_replay_service import preset_matches, replay_days
from tests.unit.test_backtest_replay_service import (  # noqa: F401 - session_factory is a fixture
    D1,
    D2,
    SESSIONS,
    _add_prices,
    _add_run,
    _uptrend,
    session_factory,
)

MINERVINI_PRESETS = [
    "blue_dot_leaders", "club_97", "episodic_pivot", "gainers_4pct", "minervini", "momentum", "movers_20_weekly",
    "movers_9m", "new_highs", "pocket_pivot", "power_trend", "rs_power", "tight", "vcp",
]
SETUP_ENGINE_PRESETS = [
    "accumulation", "se_cup_handle", "se_double_bottom", "se_first_pullback", "se_high_tight_flag",
    "se_nr7_inside_day", "se_three_weeks_tight",
]


def _leader(symbol: str, **fields) -> dict:
    return {"symbol": symbol, "minervini_score": 80.0, "stage": 2, "ma_alignment": True,
            "rs_rating": 90, **fields}


def test_presets_match_todays_definitions_on_the_static_scan_row():
    cup = {"pattern_primary": "cup_with_handle"}
    results = [
        _leader("AAA", setup_engine=cup),
        _leader("BBB", minervini_score=60.0),
        _leader("CCC", rs_rating=50, setup_engine=cup),
    ]

    matches = preset_matches(results, "US", ("minervini", "setup_engine"))

    current = {
        preset["id"]: definition_hash(preset["filter_expression"])
        for preset in resolve_preset_screens_for_defaults(PRESET_SCREENS, {"minVolume": 100_000_000})
    }
    assert sorted(matches) == sorted(MINERVINI_PRESETS + SETUP_ENGINE_PRESETS)
    assert all(match.definition == current[preset] for preset, match in matches.items())
    assert (matches["minervini"].symbols, matches["se_cup_handle"].symbols) == (("AAA",), ("AAA",))


def test_a_preset_whose_screeners_did_not_all_run_is_left_out():
    matches = preset_matches([_leader("AAA", setup_engine={"pattern_primary": "cup_with_handle"})], "US", ("minervini",))

    assert sorted(matches) == MINERVINI_PRESETS


def test_a_replayed_day_rests_on_its_close_counts_funds_and_skips_done_dates(session_factory):
    db = session_factory()
    db.add(StockUniverse(symbol="ETFX", market="US", industry="Exchange Traded Fund", is_common_stock=False))
    db.commit()
    for as_of in (D1, D2):
        _add_run(db, as_of, {"AAA": 95, "ETFX": 90, "CCC": 75})
    _add_prices(db, "AAA", _uptrend(0.004))
    _add_prices(db, "ETFX", _uptrend(0.003))
    _add_prices(db, "CCC", list(reversed(_uptrend(0.003))))
    _add_prices(db, "SPY", _uptrend(0.001))
    db.close()

    sessions = list(replay_days(session_factory, "US", start=None, end=None, screeners=("minervini",), skip={D1}))

    assert [(session.as_of_date, session.scored, session.failure) for session in sessions] == [(D2, 3, None)]
    day = sessions[0].day
    assert (day.origin, day.published_at) == (Origin.REPLAY, MarketCalendarService().session_close("US", D2))
    assert day.presets["minervini"].symbols == ("AAA", "ETFX")
    assert parse_line(canonical_line(day)) == day


def test_a_session_where_a_requested_screener_never_ran_fails(session_factory, monkeypatch):
    db = session_factory()
    _add_run(db, D1, {"AAA": 95})
    _add_prices(db, "AAA", _uptrend(0.004))
    _add_prices(db, "SPY", _uptrend(0.001))
    db.close()
    monkeypatch.setattr(scan_orchestrator.settings, "setup_engine_enabled", False)

    (session,) = replay_days(session_factory, "US", start=D1, end=D1, screeners=("minervini", "setup_engine"))

    assert (session.day, session.failure) == (None, "setup_engine did not run")


def test_a_session_where_no_symbol_scored_fails(session_factory):
    db = session_factory()
    _add_run(db, D1, {"AAA": 95})
    _add_prices(db, "SPY", _uptrend(0.001))
    db.close()

    (session,) = replay_days(session_factory, "US", start=D1, end=D1, screeners=("minervini",))

    assert (session.day, session.failure) == (None, "no symbol scored")


def test_a_young_stock_the_run_only_placed_can_enter_a_price_screen(session_factory):
    db = session_factory()
    run_id = _add_run(db, D1, {"AAA": 95})
    db.add(StockRsPlacementSnapshot(run_id=run_id, symbol="YNG", rs_1d=99, excess_return_1d=0.05))
    db.commit()
    _add_prices(db, "AAA", _uptrend(0.004))
    young = SESSIONS[290:301]
    _add_prices(db, "YNG", [10.0] * (len(young) - 1) + [10.6], sessions=young)
    _add_prices(db, "SPY", _uptrend(0.001))
    db.close()

    (session,) = replay_days(session_factory, "US", start=D1, end=D1, screeners=("minervini",))

    assert session.failure is None
    assert "YNG" in session.day.presets["gainers_4pct"].symbols

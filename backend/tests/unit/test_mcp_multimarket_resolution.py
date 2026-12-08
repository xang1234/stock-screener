"""Every copilot tool answers from the published run of the market it is asked about.

The fixture is a two-market install as it runs live: per-market pointers, no
global ``latest_published`` pointer, and the German run finishing after the US
run on the same day. Before the shared resolver, tools that took the newest
published run read Germany's run for US questions, and the run comparisons
diffed a US run against a German one.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.models.stock_universe import StockUniverse
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from tests.helpers.mcp_fixture import (
    _details,
    create_mcp_test_session_factory,
    seed_market_copilot_data,
)

US = {"market": "US", "universe_type": "market", "universe": {"type": "market", "market": "US"}}
DE = {"market": "DE", "universe_type": "market", "universe": {"type": "market", "market": "DE"}}
HK = {"market": "HK", "universe_type": "market", "universe": {"type": "market", "market": "HK"}}


def _run(run_id: int, as_of: date, config: dict | None, **overrides) -> FeatureRun:
    stamp = datetime(as_of.year, as_of.month, as_of.day, 20, run_id, tzinfo=UTC)
    fields = {
        "id": run_id,
        "as_of_date": as_of,
        "run_type": "daily_snapshot",
        "status": "published",
        "created_at": stamp,
        "completed_at": stamp,
        "published_at": stamp,
        "config_json": config,
    }
    return FeatureRun(**{**fields, **overrides})


def _row(run_id: int, as_of: date, symbol: str, score: float) -> StockFeatureDaily:
    return StockFeatureDaily(
        run_id=run_id,
        symbol=symbol,
        as_of_date=as_of,
        composite_score=score,
        overall_rating=4,
        passes_count=2,
        details_json=_details(
            symbol, score, "Buy", 2, 90, "Industrials", 180.0, 5_000_000, 100_000_000_000, 15.0, 10.0
        ),
    )


@pytest.fixture()
def install():
    """US runs 1 (03-28) and 2 (03-29); DE runs 4 (03-28) and 3 (03-29, published last)."""
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    with factory() as db:
        for run in db.query(FeatureRun).all():
            run.config_json = US
        db.add_all([_run(3, date(2026, 3, 29), DE), _run(4, date(2026, 3, 28), DE)])
        db.add(
            StockUniverse(
                symbol="SIE.DE", name="Siemens", market="DE", currency="EUR",
                timezone="Europe/Berlin", exchange="XETRA", is_active=True,
                status="active", source="fixture",
            )
        )
        db.add_all([_row(3, date(2026, 3, 29), "SIE.DE", 90.0), _row(4, date(2026, 3, 28), "SIE.DE", 85.0)])
        db.query(FeatureRunPointer).delete()
        db.add_all(
            [
                FeatureRunPointer(key="latest_published_market:US", run_id=2),
                FeatureRunPointer(key="latest_published_market:DE", run_id=3),
            ]
        )
        db.commit()
    yield factory
    engine.dispose()


@pytest.fixture()
def service(install):
    return MarketCopilotService(
        install,
        SimpleNamespace(mcp_watchlist_writes_enabled=False, mcp_server_name="multimarket"),
    )


def _payload(service, tool: str, arguments: dict) -> dict:
    result = service.call_tool(tool, arguments)
    assert result.get("isError") is not True, result["structuredContent"]
    return result["structuredContent"]


def _error_code(service, tool: str, arguments: dict) -> str:
    result = service.call_tool(tool, arguments)
    assert result.get("isError") is True
    return result["structuredContent"]["error"]["code"]


def _edit(factory, edit) -> None:
    with factory() as db:
        edit(db)
        db.commit()


def _point(key: str, run_id: int | None):
    def edit(db):
        db.query(FeatureRunPointer).filter(FeatureRunPointer.key == key).delete()
        if run_id is not None:
            db.add(FeatureRunPointer(key=key, run_id=run_id))

    return edit


def _corrupt_run_type(run_id: int):
    def edit(db):
        db.query(FeatureRun).filter(FeatureRun.id == run_id).update({"run_type": "snapshot_typo"})

    return edit


# -- single-symbol tools ----------------------------------------------------


@pytest.mark.parametrize("symbol,run_id,score", [("NVDA", 2, 92.0), ("SIE.DE", 3, 90.0)])
def test_stock_snapshot_rates_each_symbol_in_its_own_markets_run(service, symbol, run_id, score):
    technicals = _payload(service, "stock_snapshot", {"symbol": symbol})["technicals"]

    assert technicals["run_id"] == run_id
    assert technicals["composite_score"] == score
    assert technicals["run_source"] == "market_pointer"


@pytest.mark.parametrize("symbol,run_id", [("NVDA", 2), ("SIE.DE", 3)])
def test_stock_lookup_technicals_come_from_the_symbols_market(service, symbol, run_id):
    payload = _payload(service, "stock_lookup", {"symbol": symbol, "include_technicals": True})

    assert payload["technicals"]["run_id"] == run_id
    assert payload["technicals"]["run_source"] == "market_pointer"


def test_non_us_snapshot_dates_us_breadth_by_the_us_run(install, service):
    """Breadth is US data: a German run's date must not pick the breadth day."""
    _edit(install, _point("latest_published_market:US", 1))

    payload = _payload(service, "stock_snapshot", {"symbol": "SIE.DE"})

    assert payload["technicals"]["run_id"] == 3
    assert payload["breadth"]["date"] == "2026-03-28"


# -- watchlist ----------------------------------------------------------------


def test_us_watchlist_is_rated_in_the_us_run_not_the_newest_run(service):
    payload = _payload(service, "watchlist_snapshot", {"watchlist": "Leaders"})

    assert payload["run"]["id"] == 2
    assert [row["symbol"] for row in payload["items"]] == ["NVDA"]
    assert payload["missing_symbols"] == ["AAPL"]
    assert "runs_by_market" not in payload
    assert [c["reference"] for c in payload["citations"]] == ["user_watchlists:1", "feature_runs:2"]


def test_mixed_watchlist_rates_each_symbol_in_its_markets_run(install, service):
    def add_watchlist(db):
        db.add(UserWatchlist(id=3, name="Global", position=2))
        db.add_all(
            [
                WatchlistItem(watchlist_id=3, symbol=symbol, position=position)
                for position, symbol in enumerate(["SIE.DE", "NVDA", "MSFT"])
            ]
        )

    _edit(install, add_watchlist)

    payload = _payload(service, "watchlist_snapshot", {"watchlist": "Global"})

    assert {row["symbol"] for row in payload["items"]} == {"SIE.DE", "NVDA", "MSFT"}
    assert payload["missing_symbols"] == []
    # Two of three symbols are US, so the US run leads.
    assert payload["run"]["id"] == 2
    assert {market: run["id"] for market, run in payload["runs_by_market"].items()} == {"DE": 3, "US": 2}
    assert [c["reference"] for c in payload["citations"]] == [
        "user_watchlists:3",
        "feature_runs:2",
        "feature_runs:3",
    ]


# -- market and comparison tools ---------------------------------------------


@pytest.mark.parametrize(
    "market,selected,previous,leader", [("US", 2, 1, "NVDA"), ("de", 3, 4, "SIE.DE")]
)
def test_market_overview_for_a_market_reads_and_compares_within_it(service, market, selected, previous, leader):
    payload = _payload(service, "market_overview", {"market": market})

    assert payload["runs"]["selected"]["id"] == selected
    assert payload["runs"]["previous"]["id"] == previous
    assert payload["runs"]["comparison"]["run_a"]["id"] == previous
    assert payload["top_candidates"][0]["symbol"] == leader


def test_market_overview_without_a_market_reads_the_us_run(service):
    """DE finished last, but an omitted market means US: run 2 against run 1."""
    payload = _payload(service, "market_overview", {})

    assert payload["runs"]["selected"]["id"] == 2
    assert payload["runs"]["previous"]["id"] == 1


def test_an_omitted_market_reads_the_us_run_when_another_market_is_newer(install, service):
    """HK publishing day D must not answer a market-less question while US has D-1."""

    def add_newer_hk_run(db):
        db.add(_run(5, date(2026, 3, 30), HK))
        db.add(FeatureRunPointer(key="latest_published_market:HK", run_id=5))

    _edit(install, add_newer_hk_run)

    assert _payload(service, "market_overview", {})["runs"]["selected"]["id"] == 2
    assert _payload(service, "find_candidates", {})["run"]["id"] == 2
    assert _payload(service, "find_setups", {})["run"]["id"] == 2
    compared = _payload(service, "compare_feature_runs", {})["runs"]
    assert (compared["run_a"]["id"], compared["run_b"]["id"]) == (1, 2)
    # A day only HK published has no US run, and HK's run is no answer for it.
    assert _payload(service, "market_overview", {"as_of_date": "2026-03-30"})["runs"]["selected"] is None


def test_an_install_without_us_runs_answers_an_omitted_market_from_its_own_runs():
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)

    def make_de_only(db):
        db.query(FeatureRun).update({"config_json": DE})
        db.query(FeatureRunPointer).delete()
        db.add(FeatureRunPointer(key="latest_published_market:DE", run_id=2))

    _edit(factory, make_de_only)
    de_only = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    overview = _payload(de_only, "market_overview", {})
    candidates = _payload(de_only, "find_candidates", {})
    setups = _payload(de_only, "find_setups", {})
    compared = _payload(de_only, "compare_feature_runs", {})["runs"]
    engine.dispose()

    assert (overview["runs"]["selected"]["id"], overview["runs"]["previous"]["id"]) == (2, 1)
    assert candidates["run"]["id"] == 2
    assert setups["run"]["id"] == 2
    assert (compared["run_a"]["id"], compared["run_b"]["id"]) == (1, 2)


def test_market_overview_for_a_date_reads_that_markets_run(service):
    payload = _payload(service, "market_overview", {"market": "US", "as_of_date": "2026-03-28"})

    assert payload["runs"]["selected"]["id"] == 1
    assert payload["runs"]["previous"] is None


def test_a_legacy_all_universe_install_answers_every_tool_and_keeps_comparison():
    """Runs from before per-market publication (universe_type='all') stay readable everywhere."""
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    _edit(factory, lambda db: db.query(FeatureRun).update({"config_json": {"universe_type": "all"}}))
    legacy = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    overview = _payload(legacy, "market_overview", {})
    overview_us = _payload(legacy, "market_overview", {"market": "US"})
    lookup = _payload(legacy, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})
    snapshot = _payload(legacy, "stock_snapshot", {"symbol": "NVDA"})
    explain = _payload(legacy, "explain_symbol", {"symbol": "NVDA"})
    watchlist = _payload(legacy, "watchlist_snapshot", {"watchlist": "Leaders"})
    engine.dispose()

    assert (overview["runs"]["selected"]["id"], overview["runs"]["previous"]["id"]) == (2, 1)
    assert (overview_us["runs"]["selected"]["id"], overview_us["runs"]["previous"]["id"]) == (2, 1)
    assert lookup["technicals"]["run_id"] == 2
    assert snapshot["technicals"]["run_id"] == 2
    assert explain["run"]["id"] == 2
    assert watchlist["run"]["id"] == 2


@pytest.mark.parametrize(
    "arguments,run_a,run_b",
    [
        ({"market": "US"}, 1, 2),
        ({"market": "DE"}, 4, 3),
        ({}, 1, 2),
        ({"run_a": 1}, 1, 2),
        ({"run_b": 2}, 1, 2),
    ],
)
def test_compare_feature_runs_diffs_two_runs_of_one_market(service, arguments, run_a, run_b):
    payload = _payload(service, "compare_feature_runs", arguments)

    assert (payload["runs"]["run_a"]["id"], payload["runs"]["run_b"]["id"]) == (run_a, run_b)


def test_market_overview_ignores_newer_same_day_run_as_previous(install, service):
    """After a pointer rollback, a newer same-day run must not become 'previous'."""
    _edit(install, lambda db: db.add(_run(6, date(2026, 3, 29), US)))

    payload = _payload(service, "market_overview", {"market": "US"})

    assert (payload["runs"]["selected"]["id"], payload["runs"]["previous"]["id"]) == (2, 1)


@pytest.mark.parametrize(
    "arguments",
    [
        {"run_a": 3, "market": "US"},
        {"run_b": 3, "market": "US"},
        {"run_a": 3, "run_b": 2, "market": "US"},
    ],
)
def test_compare_feature_runs_rejects_explicit_run_conflicting_with_market(service, arguments):
    """Explicit DE run 3 must never be diffed under market='US'."""
    payload = _payload(service, "compare_feature_runs", arguments)

    assert payload["summary"] == "Two published feature runs are required for comparison."


def test_legacy_undeclared_global_pointer_does_not_answer_for_non_us_markets(install, service):
    """A stale market-less legacy run on latest_published must not answer for JP."""
    def add_legacy_global(db):
        db.add(_run(9, date(2025, 1, 2), None))
        db.add(FeatureRunPointer(key="latest_published", run_id=9))

    _edit(install, add_legacy_global)

    payload = _payload(service, "market_overview", {"market": "JP"})

    assert payload["runs"]["selected"] is None
    assert "No published feature run" in payload["summary"]


def test_published_scan_continues_past_a_full_batch_of_rejected_runs(install, service, monkeypatch):
    """Keyset batching finds an older eligible run even when >limit newer rows belong to other markets."""
    from app.interfaces.mcp import run_resolver

    monkeypatch.setattr(run_resolver, "PUBLISHED_RUN_SCAN_LIMIT", 2)

    def add_extra_de_runs(db):
        db.add_all(
            [
                _run(10, date(2026, 3, 30), DE),
                _run(11, date(2026, 3, 31), DE),
                _run(12, date(2026, 4, 1), DE),
            ]
        )

    _edit(install, add_extra_de_runs)
    _edit(install, _point("latest_published_market:US", None))

    technicals = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})["technicals"]

    assert (technicals["run_id"], technicals["run_source"]) == (2, "published_run")


@pytest.mark.parametrize("tool", ["market_overview", "compare_feature_runs"])
@pytest.mark.parametrize("market", ["", "XX", "all", 7])
def test_an_unsupported_market_is_an_argument_error(service, tool, market):
    assert _error_code(service, tool, {"market": market}) == "invalid_arguments"


# -- guards ------------------------------------------------------------------


@pytest.mark.parametrize(
    "breakage,run_id",
    [
        pytest.param(_point("latest_published_market:US", None), 2, id="missing"),
        pytest.param(_point("latest_published_market:US", 99999), 2, id="dangling"),
        pytest.param(_point("latest_published_market:US", 3), 2, id="other-market"),
        pytest.param(
            lambda db: db.query(FeatureRun).filter(FeatureRun.id == 2).update({"status": "completed"}),
            1,
            id="unpublished",
        ),
    ],
)
def test_a_broken_market_pointer_falls_back_to_that_markets_newest_run(install, service, breakage, run_id):
    _edit(install, breakage)

    technicals = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})["technicals"]

    assert technicals["run_id"] == run_id
    assert technicals["run_source"] == "published_run"


def test_explain_symbol_never_reads_another_markets_run(install, service):
    """explain_symbol trusts pointers only; a US pointer at the DE run is no US run."""
    _edit(install, _point("latest_published_market:US", 3))

    payload = _payload(service, "explain_symbol", {"symbol": "NVDA"})

    assert payload["summary"] == "No published feature run is available for symbol explanation."


def test_a_global_pointer_at_another_markets_run_is_ignored(install, service):
    _edit(install, _point("latest_published_market:US", None))
    _edit(install, _point("latest_published", 3))

    technicals = _payload(service, "stock_snapshot", {"symbol": "NVDA"})["technicals"]

    assert (technicals["run_id"], technicals["run_source"]) == (2, "published_run")


@pytest.mark.parametrize("stamp_config", [True, False], ids=["config-key", "pre-config-pointer-only"])
def test_a_staged_rollout_run_answers_only_once_released(install, service, stamp_config):
    """A balanced-RS rollout publishes under rollout_rs:*; older runs never recorded the key."""
    config = {**US, "publish_pointer_key": "rollout_rs:v2:US"} if stamp_config else US

    def stage(db):
        db.add(_run(5, date(2026, 3, 30), config))
        db.add(_row(5, date(2026, 3, 30), "NVDA", 70.0))
        db.add(FeatureRunPointer(key="rollout_rs:v2:US", run_id=5))

    _edit(install, stage)
    _edit(install, _point("latest_published_market:US", None))

    staged = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})
    assert staged["technicals"]["run_id"] == 2
    assert _payload(service, "market_overview", {})["runs"]["selected"]["id"] == 2
    assert _payload(service, "compare_feature_runs", {})["runs"]["run_b"]["id"] == 2

    # A foreign market pointer does not release a US rollout run.
    _edit(install, _point("latest_published_market:DE", 5))
    foreign_pointed = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})
    assert foreign_pointed["technicals"]["run_id"] == 2

    _edit(install, _point("latest_published_market:US", 5))
    released = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})
    assert released["technicals"]["run_id"] == 5


def test_a_custom_universe_run_never_answers_for_a_market(install, service):
    custom = {"universe_type": "custom", "universe": {"type": "custom", "market": "US", "symbols": ["NVDA"]}}

    def add_custom(db):
        db.add(_run(5, date(2026, 3, 30), custom))
        db.add(_row(5, date(2026, 3, 30), "NVDA", 70.0))

    _edit(install, add_custom)
    _edit(install, _point("latest_published_market:US", None))
    _edit(install, _point("latest_published", 5))

    technicals = _payload(service, "stock_snapshot", {"symbol": "NVDA"})["technicals"]
    assert technicals["run_id"] == 2
    assert _payload(service, "market_overview", {})["runs"]["selected"]["id"] == 2
    assert _payload(service, "compare_feature_runs", {})["runs"]["run_b"]["id"] == 2


def test_a_damaged_run_of_another_market_does_not_fail_this_market(install, service):
    """Both pointers and pointerless scans filter on raw config before parsing."""

    def add_damaged_de_run(db):
        db.add(_run(6, date(2026, 3, 31), DE, run_type="snapshot_typo"))

    _edit(install, add_damaged_de_run)
    _edit(install, _point("latest_published_market:US", None))
    _edit(install, _point("latest_published", 6))

    technicals = _payload(service, "stock_lookup", {"symbol": "NVDA", "include_technicals": True})["technicals"]

    assert technicals["run_id"] == 2


def test_a_damaged_us_run_does_not_fail_a_german_snapshot(install, service):
    _edit(install, _corrupt_run_type(2))

    payload = _payload(service, "stock_snapshot", {"symbol": "SIE.DE"})

    assert payload["technicals"]["run_id"] == 3
    assert payload["breadth"]["date"] == "2026-03-29"
    # The US symbol itself needs that run, so its damage is reported there.
    assert _error_code(service, "stock_snapshot", {"symbol": "NVDA"}) == "invalid_stored_data"


@pytest.mark.parametrize(
    "tool,arguments",
    [("stock_snapshot", {"symbol": "ZZZZ"}), ("stock_lookup", {"symbol": "ZZZZ", "include_technicals": True})],
)
def test_an_unknown_symbol_stays_not_found_with_a_damaged_run(install, service, tool, arguments):
    _edit(install, _corrupt_run_type(2))

    payload = _payload(service, tool, arguments)

    assert payload["stock"] is None
    assert "not found" in payload["summary"]

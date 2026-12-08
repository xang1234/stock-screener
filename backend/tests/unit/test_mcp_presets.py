"""list_presets and the preset/profile arguments of find_candidates."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import get_args

import pytest

from app.infra.db.models.feature_store import (
    FeatureRun,
    FeatureRunPointer,
    StockFeatureDaily,
)
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.interfaces.mcp.models import StrategyProfileName
from app.models.filter_preset import FilterPreset
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.services.strategy_profile_service import StrategyProfileService
from tests.helpers.mcp_fixture import (
    create_mcp_test_session_factory,
    seed_market_copilot_data,
)
from tests.helpers.query_counter import count_queries

# Run 2 rows after the extras below (composite, rs, eps, sales come from the fixture):
#   NVDA 92 rs95 eps36 sales30 vcp  minervini 88 ma  perf_6m 40 ipo 1999-01-22
#   MSFT 82 rs90 eps19 sales16 vcp  minervini 95 ma  perf_6m 55 ipo 1986-03-13
#   PANW 84 rs91 eps23 sales20 -    minervini 72 ma  perf_6m -- ipo 2012-07-20
#   AVGO 83 rs90 eps24 sales18 -    minervini 91 -   perf_6m 20 ipo 2025-06-01
#   SNOW 55 rs67 eps7  sales9  -    minervini 40 -   perf_6m -10 (stage 1)
_EXTRAS = {
    "NVDA": {"minervini_score": 88.0, "ma_alignment": True, "perf_6m": 40.0, "ipo_date": "1999-01-22"},
    "MSFT": {"minervini_score": 95.0, "ma_alignment": True, "perf_6m": 55.0, "ipo_date": "1986-03-13"},
    "PANW": {"minervini_score": 72.0, "ma_alignment": True, "ipo_date": "2012-07-20"},
    "AVGO": {"minervini_score": 91.0, "ma_alignment": False, "perf_6m": 20.0, "ipo_date": "2025-06-01"},
    "SNOW": {"minervini_score": 40.0, "ma_alignment": False, "perf_6m": -10.0},
}

# What the scan page saves: every filter it knows, most of them unset.
_UNSET_UI_FILTERS = {
    "symbolSearch": "",
    "stage": None,
    "ratings": [],
    "ibdIndustries": {"values": [], "mode": "include"},
    "gicsSectors": {"values": [], "mode": "include"},
    "minVolume": None,
    "compositeScore": {"min": None, "max": None},
    "minerviniScore": {"min": None, "max": None},
    "rsRating": {"min": None, "max": None},
    "vcpDetected": None,
    "maAlignment": None,
    "ipoAfter": None,
}


def _ui_filters(**overrides):
    return json.dumps({**_UNSET_UI_FILTERS, **overrides})


@pytest.fixture()
def factory_and_engine():
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    with factory() as db:
        for row in db.query(StockFeatureDaily).filter_by(run_id=2):
            row.details_json = {**row.details_json, **_EXTRAS[row.symbol]}
        db.add(UserWatchlist(id=3, name="Setups", position=2))
        db.add_all(
            WatchlistItem(watchlist_id=3, symbol=symbol, position=position)
            for position, symbol in enumerate(("PANW", "AVGO", "NVDA", "MSFT", "SNOW"))
        )
        db.add_all(
            [
                FilterPreset(
                    id=1,
                    name="Minervini Leaders",
                    filters=_ui_filters(minerviniScore={"min": 85, "max": None}, maAlignment=True),
                    sort_by="minervini_score",
                    sort_order="desc",
                    position=0,
                ),
                FilterPreset(
                    id=2,
                    name="VCP Setups",
                    filters=_ui_filters(vcpDetected=True),
                    sort_by="vcp_score",
                    sort_order="asc",
                    position=1,
                ),
                FilterPreset(
                    id=3,
                    name="Stage 2 by 6m",
                    filters=_ui_filters(stage=2),
                    sort_by="perf_6m",
                    sort_order="asc",
                    position=1,
                ),
                FilterPreset(
                    id=4,
                    name="Recent IPOs",
                    filters=_ui_filters(ipoAfter="1y"),
                    sort_by="not_a_field",
                    sort_order="desc",
                    position=2,
                ),
            ]
        )
        db.commit()
    yield factory, engine
    engine.dispose()


@pytest.fixture()
def service(factory_and_engine):
    factory, _engine = factory_and_engine
    return MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))


def _payload(result: dict) -> dict:
    assert result.get("isError") is not True, result
    return result["structuredContent"]


def _symbols(service, **arguments) -> list[str]:
    payload = _payload(service.call_tool("find_candidates", {"limit": 100, **arguments}))
    return [row["symbol"] for row in payload["symbols"]]


def _add_preset(factory, **columns) -> None:
    defaults = {"sort_by": "composite_score", "sort_order": "desc", "position": 9}
    with factory() as db:
        db.add(FilterPreset(**{**defaults, **columns}))
        db.commit()


# --- list_presets ----------------------------------------------------------


def test_list_presets_orders_by_position_then_name_and_keeps_only_set_filters(service):
    payload = _payload(service.call_tool("list_presets", {}))

    presets = payload["filter_presets"]
    assert [preset["name"] for preset in presets] == [
        "Minervini Leaders",
        "Stage 2 by 6m",
        "VCP Setups",
        "Recent IPOs",
    ]
    assert presets[0]["active_filters"] == {"minerviniScore": {"min": 85}, "maAlignment": True}
    assert presets[2]["active_filters"] == {"vcpDetected": True}
    assert presets[0]["sort_by"] == "minervini_score"
    assert not any(preset["filters_invalid"] for preset in presets)
    assert payload["citations"][0]["reference"] == "filter_presets:1"


def test_list_presets_keeps_false_flags_and_non_empty_selectors(factory_and_engine, service):
    factory, _engine = factory_and_engine
    _add_preset(
        factory,
        name="No VCP in software",
        filters=_ui_filters(vcpDetected=False, ibdIndustries={"values": ["Software"], "mode": "exclude"}),
    )

    presets = _payload(service.call_tool("list_presets", {}))["filter_presets"]

    assert presets[-1]["active_filters"] == {
        "ibdIndustries": {"values": ["Software"], "mode": "exclude"},
        "vcpDetected": False,
    }


@pytest.mark.parametrize("stored", ["{not json", "[1, 2]", json.dumps({"vcpDetected": "yes"})])
def test_list_presets_flags_an_unreadable_row_and_lists_the_rest(factory_and_engine, service, stored):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="Broken", filters=stored)

    payload = _payload(service.call_tool("list_presets", {}))

    broken = payload["filter_presets"][-1]
    assert broken["name"] == "Broken"
    assert broken["filters_invalid"] is True
    assert broken["active_filters"] == {}
    assert len(payload["filter_presets"]) == 5
    assert any("Broken" in action for action in payload["next_actions"])


def test_list_presets_reports_each_strategy_profile_and_its_minimums(service):
    profiles = {
        profile["profile"]: profile
        for profile in _payload(service.call_tool("list_presets", {}))["strategy_profiles"]
    }

    assert set(profiles) == {"default", "growth", "momentum", "risk_off"}
    # The growth overlay in StrategyProfileService.
    assert profiles["growth"]["filter_defaults"] == {
        "min_score": 75,
        "min_rs_rating": 80,
        "min_eps_growth_qq": 30,
        "min_sales_growth_qq": 25,
    }
    assert profiles["growth"]["label"] == "Growth"


def test_list_presets_reads_the_presets_in_one_query(factory_and_engine, service):
    _factory, engine = factory_and_engine

    with count_queries(engine) as counter:
        _payload(service.call_tool("list_presets", {}))

    assert counter["count"] == 1


def test_list_presets_without_presets_says_how_to_start(factory_and_engine, service):
    factory, _engine = factory_and_engine
    with factory() as db:
        db.query(FilterPreset).delete()
        db.commit()

    payload = _payload(service.call_tool("list_presets", {}))

    assert payload["filter_presets"] == []
    assert len(payload["strategy_profiles"]) == 4
    assert payload["next_actions"] == [
        "Save a filter preset on the scan page, or pass a profile to find_candidates."
    ]


def test_profile_argument_accepts_exactly_the_registered_profiles():
    registered = {profile.profile for profile in StrategyProfileService().list_profiles().profiles}

    assert set(get_args(StrategyProfileName)) == registered


# --- find_candidates with a preset -----------------------------------------


@pytest.mark.parametrize("universe", ["all", "Setups"])
@pytest.mark.parametrize(
    "preset,expected",
    [
        # minerviniScore >= 85 and maAlignment, by minervini_score desc (composite would give NVDA first).
        ("Minervini Leaders", ["MSFT", "NVDA"]),
        # vcpDetected, by vcp_score asc (MSFT 55, NVDA 65).
        ("VCP Setups", ["MSFT", "NVDA"]),
        # stage 2 by perf_6m asc; PANW has no perf_6m and sorts last in both scopes.
        ("Stage 2 by 6m", ["AVGO", "NVDA", "MSFT", "PANW"]),
    ],
)
def test_preset_filters_and_sort_match_in_run_and_watchlist_scope(service, universe, preset, expected):
    assert _symbols(service, preset=preset, universe=universe) == expected


def test_preset_resolves_by_id_any_case_name_and_substring(service):
    by_id = _payload(service.call_tool("find_candidates", {"preset": "1"}))
    by_name = _payload(service.call_tool("find_candidates", {"preset": "  minervini LEADERS "}))
    by_substring = _payload(service.call_tool("find_candidates", {"preset": "vcp"}))

    assert by_id["preset"]["name"] == by_name["preset"]["name"] == "Minervini Leaders"
    assert by_substring["preset"]["name"] == "VCP Setups"


def test_preset_response_names_the_preset_and_cites_it(service):
    payload = _payload(service.call_tool("find_candidates", {"preset": "Minervini Leaders"}))

    assert payload["preset"] == {
        "id": 1,
        "name": "Minervini Leaders",
        "sort_by": "minervini_score",
        "sort_order": "desc",
        "sort_applied": True,
    }
    assert [citation["reference"] for citation in payload["citations"]] == [
        "feature_runs:2",
        "filter_presets:1",
    ]
    assert "profile" not in payload


def test_ipo_cutoff_is_measured_from_the_run_date(service):
    """1y before the 2026-03-29 run keeps AVGO's 2025-06-01 IPO; 1y before today would not."""
    payload = _payload(service.call_tool("find_candidates", {"preset": "Recent IPOs"}))

    assert [row["symbol"] for row in payload["symbols"]] == ["AVGO"]
    # The stored sort names no sortable field, so the default sort stands.
    assert payload["preset"]["sort_applied"] is False


def test_unknown_preset_returns_the_not_found_envelope(service):
    payload = _payload(service.call_tool("find_candidates", {"preset": "No Such Preset"}))

    assert payload["symbols"] == []
    assert payload["next_actions"] == ["Use list_presets to see available saved filter presets."]
    assert "run" not in payload and "preset" not in payload


@pytest.mark.parametrize("stored", ["{oops", "[1]", json.dumps({"maAlignment": "yes"})])
def test_unreadable_preset_fails_closed_as_stored_data(factory_and_engine, service, stored):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="Damaged", filters=stored)

    result = service.call_tool("find_candidates", {"preset": "Damaged"})

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "invalid_stored_data"


@pytest.mark.parametrize("preset", ["   ", "x" * 101])
def test_blank_or_oversized_preset_is_an_argument_error(service, preset):
    result = service.call_tool("find_candidates", {"preset": preset})

    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


def test_preset_combines_with_an_explicit_market(factory_and_engine, service):
    factory, _engine = factory_and_engine
    with factory() as db:
        db.get(FeatureRun, 2).config_json = {"market": "US", "universe_type": "market", "universe": {"market": "US"}}
        db.add(FeatureRunPointer(key="latest_published_market:US", run_id=2))
        db.commit()

    payload = _payload(service.call_tool("find_candidates", {"preset": "Minervini Leaders", "market": "us"}))

    assert [row["symbol"] for row in payload["symbols"]] == ["MSFT", "NVDA"]
    assert payload["run"]["pointer_key"] == "latest_published_market:US"
    assert payload["preset"]["id"] == 1


# --- find_candidates with a profile ----------------------------------------


@pytest.mark.parametrize(
    "profile,expected",
    [
        # score >= 75, rs >= 80, eps >= 30, sales >= 25
        ("growth", ["NVDA"]),
        # score >= 78, rs >= 90, eps >= 20, sales >= 15
        ("momentum", ["NVDA", "PANW", "AVGO"]),
        # score >= 80, rs >= 80, eps >= 20, sales >= 15
        (" Risk_Off ", ["NVDA", "PANW", "AVGO"]),
    ],
)
def test_profile_applies_its_minimums(service, profile, expected):
    payload = _payload(service.call_tool("find_candidates", {"profile": profile, "limit": 100}))

    assert [row["symbol"] for row in payload["symbols"]] == expected
    assert payload["profile"]["profile"] == profile.strip().lower()
    assert "preset" not in payload


def test_unknown_profile_is_an_argument_error(service):
    result = service.call_tool("find_candidates", {"profile": "aggressive"})

    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


def test_profile_replaces_the_presets_bound_on_the_same_field(factory_and_engine, service):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="RS 95", filters=_ui_filters(rsRating={"min": 95, "max": None}))

    # Momentum sets rs >= 90, so PANW and AVGO come back although the preset asked for 95.
    assert _symbols(service, preset="RS 95", profile="momentum") == ["NVDA", "PANW", "AVGO"]


# --- explicit filters win ---------------------------------------------------


def test_explicit_filters_replace_profile_minimums_on_the_fields_they_set(service):
    symbols = _symbols(
        service,
        profile="growth",
        filters={"min_eps_growth_qq": 0, "min_sales_growth_qq": 0},
    )

    # Growth's score >= 75 and rs >= 80 still hold; its eps and sales minimums do not.
    assert symbols == ["NVDA", "PANW", "AVGO", "MSFT"]


def test_explicit_filters_replace_preset_bounds_and_add_conditions(factory_and_engine, service):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="RS 95", filters=_ui_filters(rsRating={"min": 95, "max": None}))

    assert _symbols(service, preset="RS 95") == ["NVDA"]
    assert _symbols(service, preset="RS 95", filters={"min_rs_rating": 90}) == ["NVDA", "PANW", "AVGO", "MSFT"]
    assert _symbols(service, preset="RS 95", filters={"min_rs_rating": 90, "max_price": 500}) == [
        "NVDA",
        "PANW",
        "MSFT",
    ]


@pytest.mark.parametrize("universe", ["all", "Setups"])
def test_explicit_sort_replaces_the_preset_sort(service, universe):
    by_score = _payload(
        service.call_tool(
            "find_candidates",
            {"preset": "Minervini Leaders", "universe": universe, "filters": {"sort_field": "composite_score"}},
        )
    )
    ascending = _symbols(
        service, preset="Minervini Leaders", universe=universe, filters={"sort_order": "asc"}
    )

    assert [row["symbol"] for row in by_score["symbols"]] == ["NVDA", "MSFT"]
    assert by_score["preset"]["sort_applied"] is False
    # A caller who sets only sort_order sorts by the default field, composite_score.
    assert ascending == ["MSFT", "NVDA"]


def test_default_response_shape_is_unchanged_without_preset_or_profile(service):
    payload = _payload(service.call_tool("find_candidates", {"filters": {"min_score": 83}}))

    assert "preset" not in payload and "profile" not in payload
    assert [citation["reference"] for citation in payload["citations"]] == ["feature_runs:2"]
    assert [row["symbol"] for row in payload["symbols"]] == ["NVDA", "PANW", "AVGO"]


# --- schema_version 2 grouped presets and edge cases ------------------------


@pytest.mark.parametrize("universe", ["all", "Setups"])
def test_v2_expression_preset_applies_required_and_grouped_conditions(factory_and_engine, service, universe):
    factory, _engine = factory_and_engine
    v2_required = {
        "schema_version": 2,
        "expression": {
            "expression_version": 1,
            "required": {
                "id": "required",
                "name": "Always require",
                "match": "all",
                "conditions": [{"kind": "range", "field": "rs_rating", "min": 95}],
                "enabled": True,
            },
            "group_join": "any",
            "groups": [],
        },
    }
    v2_grouped = {
        "schema_version": 2,
        "expression": {
            "expression_version": 1,
            "required": {
                "id": "required",
                "name": "Always require",
                "match": "all",
                "conditions": [],
                "enabled": True,
            },
            "group_join": "any",
            "groups": [
                {
                    "id": "leaders",
                    "name": "Elite RS",
                    "match": "all",
                    "conditions": [{"kind": "range", "field": "rs_rating", "min": 95}],
                    "enabled": True,
                },
                {
                    "id": "laggards",
                    "name": "Low score",
                    "match": "all",
                    "conditions": [{"kind": "range", "field": "composite_score", "max": 70}],
                    "enabled": True,
                },
            ],
        },
    }
    _add_preset(factory, name="RS95 v2", filters=json.dumps(v2_required), sort_by="rs_rating", sort_order="DESC")
    _add_preset(factory, name="Barbell v2", filters=json.dumps(v2_grouped), sort_by="composite_score", sort_order="DESC")

    listed = {p["name"]: p for p in _payload(service.call_tool("list_presets", {}))["filter_presets"]}
    assert listed["RS95 v2"]["filters_invalid"] is False
    assert listed["RS95 v2"]["active_filters"]["schema_version"] == 2
    assert listed["Barbell v2"]["active_filters"]["group_join"] == "any"

    rs95 = _payload(service.call_tool("find_candidates", {"preset": "RS95 v2", "universe": universe}))
    assert [row["symbol"] for row in rs95["symbols"]] == ["NVDA"]
    assert rs95["preset"]["sort_applied"] is True

    barbell = _symbols(service, preset="Barbell v2", universe=universe)
    assert barbell == ["NVDA", "SNOW"]


@pytest.mark.parametrize(
    "bad_v2",
    [
        {"schema_version": 99, "expression": {}},
        {"schema_version": 2, "expression": "not-an-object"},
        {"compositeScore": "bad"},
    ],
)
def test_bad_v2_preset_fails_closed_as_invalid_stored_data(factory_and_engine, service, bad_v2):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="Broken v2", filters=json.dumps(bad_v2))

    listed = {p["name"]: p for p in _payload(service.call_tool("list_presets", {}))["filter_presets"]}
    assert listed["Broken v2"]["filters_invalid"] is True

    result = service.call_tool("find_candidates", {"preset": "Broken v2"})
    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "invalid_stored_data"


@pytest.mark.parametrize("universe", ["all", "Setups"])
def test_v2_preset_filters_on_setup_engine_rs_vs_spy_65d_in_both_scopes(factory_and_engine, service, universe):
    factory, _engine = factory_and_engine
    with factory() as db:
        row = (
            db.query(StockFeatureDaily)
            .filter(StockFeatureDaily.run_id == 2, StockFeatureDaily.symbol == "NVDA")
            .one()
        )
        details = dict(row.details_json)
        details["setup_engine"] = {**(details.get("setup_engine") or {}), "rs_vs_spy_65d": 12.5}
        row.details_json = details
        db.commit()

    v2_se = {
        "schema_version": 2,
        "expression": {
            "expression_version": 1,
            "required": {
                "id": "required",
                "name": "Always require",
                "match": "all",
                "conditions": [{"kind": "range", "field": "se_rs_vs_spy_65d", "min": 5}],
                "enabled": True,
            },
            "group_join": "any",
            "groups": [],
        },
    }
    _add_preset(factory, name="SE RS65", filters=json.dumps(v2_se))

    assert _symbols(service, preset="SE RS65", universe=universe) == ["NVDA"]


def test_explicit_text_query_replaces_preset_symbol_search(factory_and_engine, service):
    factory, _engine = factory_and_engine
    _add_preset(factory, name="NVDA Search", filters=_ui_filters(symbolSearch="NV"))

    assert _symbols(service, preset="NVDA Search") == ["NVDA"]
    assert _symbols(service, preset="NVDA Search", filters={"text_query": "MS"}) == ["MSFT"]

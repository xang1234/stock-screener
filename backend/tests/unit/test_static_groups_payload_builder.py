from __future__ import annotations

import re
from importlib import import_module

import pytest


def test_build_static_groups_payload_emits_the_response_envelope_once():
    try:
        module = import_module("app.services.static_groups_payload_builder")
    except ModuleNotFoundError as exc:
        pytest.fail(f"missing static groups payload builder: {exc}")

    StaticGroupsSnapshot = module.StaticGroupsSnapshot
    build_static_groups_payload = module.build_static_groups_payload

    snapshot = StaticGroupsSnapshot(
        date="2026-04-04",
        rankings=[
            {
                "industry_group": "Semiconductors",
                "date": "2026-04-04",
                "rank": 1,
                "avg_rs_rating": 91.0,
                "avg_rs_rating_1m": 72.5,
                "avg_rs_rating_3m": 84.25,
                "median_rs_rating": 90.0,
                "weighted_avg_rs_rating": 92.0,
                "rs_std_dev": 2.0,
                "num_stocks": 4,
                "num_stocks_rs_above_80": 3,
                "pct_rs_above_80": 75.0,
                "top_symbol": "AAA",
                "top_symbol_name": "AAA Corp",
                "top_rs_rating": 98,
                "rs_formula_version": "balanced-horizon-percentile-v2",
                "market_rs_run_id": 42,
                "rank_change_1w": 2,
                "rank_change_1m": None,
                "rank_change_3m": None,
                "rank_change_6m": None,
            }
        ],
        movers={
            "period": "1m",
            "gainers": [],
            "losers": [],
        },
        group_details={"Semiconductors": {"industry_group": "Semiconductors"}},
        market="HK",
        rs_formula_version="balanced-horizon-percentile-v2",
        market_rs_run_id=42,
        rs_as_of_date="2026-04-04",
        rs_universe_size=5000,
    )

    payload = build_static_groups_payload(
        snapshot,
        generated_at="2026-04-04T22:00:00Z",
        schema_version="static-site-v3",
    )

    assert payload["schema_version"] == "static-site-v3"
    assert payload["generated_at"] == "2026-04-04T22:00:00Z"
    assert payload["market"] == "HK"
    assert payload["rs_formula_version"] == "balanced-horizon-percentile-v2"
    assert payload["market_rs_run_id"] == 42
    assert payload["rs_as_of_date"] == "2026-04-04"
    assert payload["rs_universe_size"] == 5000
    assert payload["payload"]["rankings"]["date"] == "2026-04-04"
    assert (
        payload["payload"]["rankings"]["rs_formula_version"]
        == "balanced-horizon-percentile-v2"
    )
    assert payload["payload"]["rankings"]["rs_as_of_date"] == "2026-04-04"
    assert payload["payload"]["rankings"]["rs_universe_size"] == 5000
    assert payload["payload"]["rankings"]["total_groups"] == 1
    assert payload["payload"]["movers_period"] == "1m"
    assert payload["payload"]["movers"]["period"] == "1m"
    assert payload["payload"]["group_details"] == {
        "Semiconductors": {"industry_group": "Semiconductors"}
    }


def test_static_groups_snapshot_requires_market():
    module = import_module("app.services.static_groups_payload_builder")
    StaticGroupsSnapshot = module.StaticGroupsSnapshot

    with pytest.raises(TypeError):
        StaticGroupsSnapshot(
            date="2026-04-04",
            rankings=[],
            movers={"period": "1w", "gainers": [], "losers": []},
            group_details={},
        )


@pytest.mark.parametrize(
    "missing_field",
    (
        "rs_formula_version",
        "market_rs_run_id",
        "rs_as_of_date",
        "rs_universe_size",
    ),
)
def test_static_groups_snapshot_requires_canonical_source_metadata(missing_field):
    module = import_module("app.services.static_groups_payload_builder")
    StaticGroupsSnapshot = module.StaticGroupsSnapshot
    values = {
        "date": "2026-04-04",
        "rankings": [],
        "movers": {"period": "1w", "gainers": [], "losers": []},
        "group_details": {},
        "market": "HK",
        "rs_formula_version": "balanced-horizon-percentile-v2",
        "market_rs_run_id": 42,
        "rs_as_of_date": "2026-04-04",
        "rs_universe_size": 5000,
    }
    values.pop(missing_field)

    with pytest.raises(TypeError):
        StaticGroupsSnapshot(**values)


def test_split_group_details_gives_each_group_its_own_url_safe_file():
    from app.services.static_groups_payload_builder import split_group_details

    details = {"A&B": {"rank": 1}, "A-B": {"rank": 2}, "半導体": {"rank": 3}}
    payload = {"available": True, "payload": {"rankings": {}, "group_details": details}}

    index, files = split_group_details(payload, path_prefix="markets/jp")

    paths = index["payload"]["group_detail_paths"]
    assert "group_details" not in index["payload"]
    assert "group_details" in payload["payload"]  # the in-memory payload is untouched
    assert len(set(paths.values())) == 3  # "A&B" and "A-B" share a slug, not a file
    assert {files[paths[group]]["rank"] for group in details} == {1, 2, 3}
    for path in paths.values():
        assert re.fullmatch(r"markets/jp/groups/details/[a-z0-9-]+\.json", path)


def test_split_group_details_leaves_an_unavailable_payload_alone():
    from app.services.static_groups_payload_builder import split_group_details

    payload = {"available": False, "payload": {}}

    assert split_group_details(payload, path_prefix="markets/us") == (payload, {})

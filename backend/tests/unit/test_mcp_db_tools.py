"""Behavior of the database-backed Market Copilot tools added for Hermes.

Each test drives a tool through ``call_tool`` against the shared MCP fixture
database and asserts what a client reads back.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest

from app.infra.db.models.feature_store import StockFeatureDaily
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.models.industry import IBDGroupRank
from app.models.stock_universe import StockUniverse
from tests.helpers.mcp_fixture import (
    create_mcp_test_session_factory,
    seed_market_copilot_data,
)

_SETTINGS = SimpleNamespace(mcp_watchlist_writes_enabled=False, mcp_server_name="db-tools-fixture")


@pytest.fixture()
def session_factory():
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    yield factory
    engine.dispose()


@pytest.fixture()
def service(session_factory):
    return MarketCopilotService(session_factory, _SETTINGS)


def _ok(result: dict) -> dict:
    assert result.get("isError") is not True, result
    return result["structuredContent"]


def _error_code(result: dict) -> str:
    assert result["isError"] is True
    return result["structuredContent"]["error"]["code"]


# ---------------------------------------------------------------------------
# group_rankings
# ---------------------------------------------------------------------------


@pytest.fixture()
def hk_rankings(session_factory):
    with session_factory() as db:
        db.add_all(
            [
                IBDGroupRank(industry_group="HK Internet", market="HK", date=date(2026, 3, 29), rank=1,
                             avg_rs_rating=88.0, num_stocks=12, top_symbol="0700.HK", top_rs_rating=93.0),
                IBDGroupRank(industry_group="HK Banks", market="HK", date=date(2026, 3, 29), rank=2,
                             avg_rs_rating=70.0, num_stocks=9, top_symbol="0005.HK", top_rs_rating=75.0),
                IBDGroupRank(industry_group="HK Internet", market="HK", date=date(2026, 3, 22), rank=2,
                             avg_rs_rating=80.0, num_stocks=12, top_symbol="0700.HK", top_rs_rating=90.0),
                IBDGroupRank(industry_group="HK Banks", market="HK", date=date(2026, 3, 22), rank=1,
                             avg_rs_rating=78.0, num_stocks=9, top_symbol="0005.HK", top_rs_rating=80.0),
            ]
        )
        db.commit()


def _mover_groups(payload: dict) -> set[str]:
    return {row["industry_group"] for side in ("gainers", "losers") for row in payload["movers"][side]}


def test_group_rankings_defaults_to_us(service, hk_rankings):
    payload = _ok(service.call_tool("group_rankings", {}))

    assert payload["market"] == "US"
    assert [row["industry_group"] for row in payload["rankings"]] == ["Semiconductors", "Cybersecurity"]
    assert _mover_groups(payload) <= {"Semiconductors", "Cybersecurity"}
    assert payload["citations"][0]["reference"] == "ibd_group_ranks:US:2026-03-29"


@pytest.mark.parametrize("market", ["HK", " hk "])
def test_group_rankings_reads_only_the_requested_market(service, hk_rankings, market):
    payload = _ok(service.call_tool("group_rankings", {"market": market, "period": "1w"}))

    assert payload["market"] == "HK"
    assert [row["industry_group"] for row in payload["rankings"]] == ["HK Internet", "HK Banks"]
    assert [row["rank_change"] for row in payload["rankings"]] == [1, -1]
    # Movers come from the HK partition too, never from the US groups.
    assert _mover_groups(payload) == {"HK Internet", "HK Banks"}
    assert {"key": "market", "value": "HK", "source": "ibd_group_ranks", "as_of": "2026-03-29"} in payload["facts"]
    assert payload["citations"][0]["reference"] == "ibd_group_ranks:HK:2026-03-29"
    assert "HK" in payload["summary"]


def test_group_rankings_for_a_market_without_rankings_says_so(service):
    payload = _ok(service.call_tool("group_rankings", {"market": "JP"}))

    assert payload["market"] == "JP"
    assert payload["rankings"] == []
    assert payload["summary"] == "No JP IBD group ranking data is available."


def test_group_rankings_rejects_an_unknown_market(service):
    assert _error_code(service.call_tool("group_rankings", {"market": "XX"})) == "invalid_arguments"


# ---------------------------------------------------------------------------
# daily_digest
# ---------------------------------------------------------------------------


def _leaders(payload: dict) -> list[str]:
    return [leader["symbol"] for leader in payload["digest"]["leaders"]]


def test_daily_digest_without_profile_keeps_its_shape(service):
    payload = _ok(service.call_tool("daily_digest", {}))

    assert "profile" not in payload
    # default profile: composite >= 70, at most 5 leaders, ranked by score.
    assert _leaders(payload) == ["NVDA", "PANW", "AVGO", "MSFT"]


def test_daily_digest_risk_off_profile_applies_its_thresholds(service):
    payload = _ok(service.call_tool("daily_digest", {"profile": "RISK_OFF"}))

    assert payload["profile"] == "risk_off"
    # risk_off: composite >= 82 and at most 3 leaders.
    assert _leaders(payload) == ["NVDA", "PANW", "AVGO"]


def test_daily_digest_growth_profile_ranks_leaders_by_growth(service, session_factory):
    with session_factory() as db:
        row = db.query(StockFeatureDaily).filter_by(run_id=2, symbol="MSFT").one()
        row.details_json = {**row.details_json, "eps_growth_qq": 90.0}
        db.commit()

    growth = _ok(service.call_tool("daily_digest", {"profile": "growth"}))
    default = _ok(service.call_tool("daily_digest", {}))

    assert growth["profile"] == "growth"
    assert _leaders(growth)[0] == "MSFT"  # fastest EPS + sales growth
    assert _leaders(default)[0] == "NVDA"  # highest composite score


def test_daily_digest_rejects_an_unknown_profile(service):
    assert _error_code(service.call_tool("daily_digest", {"profile": "yolo"})) == "invalid_arguments"


# ---------------------------------------------------------------------------
# search_stocks
# ---------------------------------------------------------------------------


@pytest.fixture()
def search_universe(session_factory):
    rows = [
        ("AMD", "Advanced Micro Devices", "US", True),
        ("AMDL", "Leveraged Shares", "US", True),
        ("XAMD", "Example Holdings", "US", True),
        ("ZZZ", "Amdocs Limited", "US", True),
        ("YYY", "Bamd Corp", "US", True),
        ("AMDX", "Delisted Amd", "US", False),
        ("PCT", "100% Corp", "US", True),
        ("UNDS", "Under_score Inc", "US", True),
        ("TCEHY", "Tencent Holdings ADR", "US", True),
        ("0700.HK", "Tencent Holdings", "HK", True),
    ]
    with session_factory() as db:
        for symbol, name, market, active in rows:
            db.add(
                StockUniverse(
                    symbol=symbol, name=name, market=market, exchange="XHKG" if market == "HK" else "NASDAQ",
                    currency="HKD" if market == "HK" else "USD", is_active=active,
                    status="active" if active else "inactive_manual", source="fixture",
                )
            )
        db.commit()


def _symbols(payload: dict) -> list[str]:
    return [row["symbol"] for row in payload["matches"]]


def test_search_stocks_ranks_by_match_tier(service, search_universe):
    payload = _ok(service.call_tool("search_stocks", {"query": "amd"}))

    # exact symbol, symbol prefix, symbol substring, name prefix, name substring;
    # the inactive AMDX never appears.
    assert _symbols(payload) == ["AMD", "AMDL", "XAMD", "ZZZ", "YYY"]
    assert payload["query"] == "amd"
    assert payload["market"] is None
    assert payload["facts"][0] == {"key": "match_count", "value": 5, "source": "stock_universe", "as_of": None}
    assert payload["citations"][0]["reference"] == "stock_universe:AMD"


def test_search_stocks_matches_company_names_and_returns_listing_facts(service, search_universe):
    payload = _ok(service.call_tool("search_stocks", {"query": "  MICRO  "}))

    assert payload["query"] == "MICRO"
    # "Microsoft" is a name-prefix match, "Advanced Micro" only a name-substring match.
    assert payload["matches"] == [
        {"symbol": "MSFT", "name": "Microsoft Corporation", "market": "US", "exchange": "NASDAQ",
         "sector": "Information Technology", "industry": "Software", "market_cap": 3_200_000_000_000.0,
         "currency": "USD"},
        {"symbol": "AMD", "name": "Advanced Micro Devices", "market": "US", "exchange": "NASDAQ",
         "sector": None, "industry": None, "market_cap": None, "currency": "USD"},
    ]


@pytest.mark.parametrize("query,expected", [("%", ["PCT"]), ("_", ["UNDS"]), ("0%", ["PCT"])])
def test_search_stocks_matches_like_wildcards_literally(service, search_universe, query, expected):
    assert _symbols(_ok(service.call_tool("search_stocks", {"query": query}))) == expected


def test_search_stocks_searches_every_market_without_ranking_by_rs(service, search_universe):
    payload = _ok(service.call_tool("search_stocks", {"query": "tencent"}))

    # Both are name-prefix matches; the shorter symbol wins the tie, whatever the market.
    assert _symbols(payload) == ["TCEHY", "0700.HK"]
    assert [row["market"] for row in payload["matches"]] == ["US", "HK"]


def test_search_stocks_filters_by_market(service, search_universe):
    payload = _ok(service.call_tool("search_stocks", {"query": "tencent", "market": "hk"}))

    assert payload["market"] == "HK"
    assert payload["matches"][0]["currency"] == "HKD"
    assert _symbols(payload) == ["0700.HK"]
    assert "in HK" in payload["summary"]


def test_search_stocks_honours_limit(service, search_universe):
    assert _symbols(_ok(service.call_tool("search_stocks", {"query": "amd", "limit": 2}))) == ["AMD", "AMDL"]


def test_search_stocks_with_no_match_suggests_a_wider_search(service, search_universe):
    payload = _ok(service.call_tool("search_stocks", {"query": "qqqzzz"}))

    assert payload["matches"] == []
    assert payload["next_actions"] == ["Try a shorter ticker or company-name fragment, or omit market."]


@pytest.mark.parametrize(
    "arguments",
    [{}, {"query": ""}, {"query": "   "}, {"query": "x" * 51}, {"query": "amd", "market": "XX"},
     {"query": "amd", "limit": 0}, {"query": "amd", "limit": 51}],
)
def test_search_stocks_rejects_invalid_arguments(service, arguments):
    assert _error_code(service.call_tool("search_stocks", arguments)) == "invalid_arguments"

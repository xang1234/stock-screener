"""Behavior of the database-backed Market Copilot tools added for Hermes.

Each test drives a tool through ``call_tool`` against the shared MCP fixture
database and asserts what a client reads back.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import get_args

import pandas as pd
import pytest

from app.analysis.patterns.detectors import default_pattern_detectors
from app.domain.scanning.filter_capabilities import SORT_FIELDS
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer, StockFeatureDaily
from app.infra.db.models.options_analytics import (
    OptionsAnalyticsPointer,
    OptionsAnalyticsRun,
    OptionsAnalyticsRunItem,
    OptionsAnalyticsStrikePoint,
)
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.interfaces.mcp.models import SetupPattern, SetupSortField
from app.models.industry import IBDGroupRank
from app.models.stock import StockPrice
from app.models.stock_universe import StockUniverse
from app.services.benchmark_cache_service import BenchmarkCacheService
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


# ---------------------------------------------------------------------------
# find_setups
# ---------------------------------------------------------------------------

# Run 2's rows get distinct Setup Engine facts. SNOW stores no extension or
# leadership flags at all, the case canonical boolean filters treat as unknown.
_SETUPS = {
    "NVDA": dict(setup_ready=True, pattern_primary="vcp", in_early_zone=True, extended_from_pivot=False,
                 setup_score=90, readiness_score=85, distance_to_pivot_pct=1.5,
                 rs_line_new_high=True, rs_line_blue_dot=False, bb_squeeze=False),
    "MSFT": dict(setup_ready=True, pattern_primary="cup_with_handle", in_early_zone=False, extended_from_pivot=False,
                 setup_score=80, readiness_score=70, distance_to_pivot_pct=3.0,
                 rs_line_new_high=False, rs_line_blue_dot=True, bb_squeeze=True),
    "AVGO": dict(setup_ready=True, pattern_primary="vcp", in_early_zone=False, extended_from_pivot=True,
                 setup_score=75, readiness_score=90, distance_to_pivot_pct=9.0,
                 rs_line_new_high=True, rs_line_blue_dot=True, bb_squeeze=False),
    "PANW": dict(setup_ready=False, pattern_primary="three_weeks_tight", in_early_zone=True, extended_from_pivot=False,
                 setup_score=85, readiness_score=60, distance_to_pivot_pct=-2.0,
                 rs_line_new_high=False, rs_line_blue_dot=False, bb_squeeze=True),
    "SNOW": dict(setup_ready=False, pattern_primary="vcp", in_early_zone=False,
                 setup_score=50, readiness_score=40, distance_to_pivot_pct=12.0),
}


@pytest.fixture()
def setups(session_factory):
    with session_factory() as db:
        for row in db.query(StockFeatureDaily).filter_by(run_id=2):
            details = dict(row.details_json)
            setup_engine = {
                key: value for key, value in details["setup_engine"].items()
                if key not in {"extended_from_pivot", "rs_line_new_high", "rs_line_blue_dot", "bb_squeeze"}
            }
            details["setup_engine"] = {**setup_engine, **_SETUPS[row.symbol]}
            row.details_json = details
        for run in db.query(FeatureRun).all():
            run.config_json = {"market": "US", "universe_type": "market", "universe": {"market": "US"}}
        db.add(FeatureRunPointer(key="latest_published_market:US", run_id=2))
        db.commit()


def _setup_symbols(service, **arguments) -> list[str]:
    return [row["symbol"] for row in _ok(service.call_tool("find_setups", arguments))["setups"]]


def test_find_setups_defaults_to_ready_setups_by_setup_score(service, setups):
    payload = _ok(service.call_tool("find_setups", {}))

    assert [row["symbol"] for row in payload["setups"]] == ["NVDA", "MSFT", "AVGO"]
    assert payload["run"]["id"] == 2
    assert "market" not in payload["run"]
    assert payload["scope"] == {"type": "published_run", "value": "latest published run"}
    assert payload["facts"][0]["value"] == 3
    nvda = payload["setups"][0]
    assert nvda["se_pattern_primary"] == "vcp"
    assert nvda["se_setup_score"] == 90
    assert (nvda["se_rs_line_new_high"], nvda["se_rs_line_blue_dot"], nvda["se_bb_squeeze"]) == (True, False, False)


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ({"ready_only": False}, ["NVDA", "PANW", "MSFT", "AVGO", "SNOW"]),
        ({"ready_only": False, "pattern": " VCP "}, ["NVDA", "AVGO", "SNOW"]),
        ({"pattern": "cup_with_handle"}, ["MSFT"]),
        ({"ready_only": False, "in_early_zone": True}, ["NVDA", "PANW"]),
        ({"ready_only": False, "in_early_zone": False}, ["MSFT", "AVGO", "SNOW"]),
        # Unknown extension (SNOW) is not "not extended", as in the scan page's filter.
        ({"ready_only": False, "exclude_extended": True}, ["NVDA", "PANW", "MSFT"]),
        ({"ready_only": False, "min_setup_score": 80}, ["NVDA", "PANW", "MSFT"]),
        ({"min_readiness_score": 85}, ["NVDA", "AVGO"]),
        ({"ready_only": False, "max_distance_to_pivot_pct": 3.0}, ["NVDA", "PANW", "MSFT"]),
        ({"rs_line_new_high": True}, ["NVDA", "AVGO"]),
        ({"rs_line_blue_dot": True}, ["MSFT", "AVGO"]),
        ({"ready_only": False, "rs_line_blue_dot": False}, ["NVDA", "PANW"]),
        ({"ready_only": False, "bb_squeeze": True}, ["PANW", "MSFT"]),
        ({"ready_only": False, "sort_field": "se_distance_to_pivot_pct", "sort_order": "asc"},
         ["PANW", "NVDA", "MSFT", "AVGO", "SNOW"]),
        ({"ready_only": False, "limit": 2}, ["NVDA", "PANW"]),
    ],
)
def test_find_setups_filters_and_sorts_in_the_published_run(service, setups, arguments, expected):
    assert _setup_symbols(service, **arguments) == expected


def test_find_setups_with_no_match_suggests_relaxing(service, setups):
    payload = _ok(service.call_tool("find_setups", {"pattern": "high_tight_flag"}))

    assert payload["setups"] == []
    assert payload["next_actions"] == ["Relax ready_only, the pattern or the score and pivot bounds."]


def test_find_setups_with_market_reads_that_market_publication(service, setups):
    payload = _ok(service.call_tool("find_setups", {"market": "us"}))

    assert payload["run"]["id"] == 2
    assert payload["run"]["market"] == "US"
    assert payload["run"]["pointer_key"] == "latest_published_market:US"
    assert payload["scope"] == {"type": "published_run", "value": "published US market run", "market": "US"}
    assert [row["symbol"] for row in payload["setups"]] == ["NVDA", "MSFT", "AVGO"]


def test_find_setups_with_an_unpublished_market_fails_closed(service, setups):
    assert _error_code(service.call_tool("find_setups", {"market": "HK"})) == "market_run_unavailable"


@pytest.mark.parametrize(
    "arguments",
    [{"sort_field": "se_readiness_score"}, {"sort_field": "se_quality_score"}, {"pattern": "   "},
     {"pattern": "flag"}, {"pattern": "x" * 61}, {"min_setup_score": 101}, {"limit": 0}, {"limit": 101}, {"market": "XX"}],
)
def test_find_setups_rejects_invalid_arguments(service, arguments):
    assert _error_code(service.call_tool("find_setups", arguments)) == "invalid_arguments"


def test_find_setups_accepts_double_bottom_and_matches_detector_registry(service, setups):
    assert set(get_args(SetupPattern)) == {detector.name for detector in default_pattern_detectors()}
    assert _ok(service.call_tool("find_setups", {"pattern": "DOUBLE_BOTTOM"}))["setups"] == []


def test_every_setup_sort_field_sorts_in_sql():
    assert set(get_args(SetupSortField)) <= SORT_FIELDS


# ---------------------------------------------------------------------------
# rs_line_summary
# ---------------------------------------------------------------------------


class _Prices:
    """Price cache double serving fixed frames through the cache-only read."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self._frames = frames
        self.reads: list[tuple[str, str]] = []

    def get_cached_only(self, symbol: str, period: str = "2y"):
        self.reads.append((symbol, period))
        return self._frames.get(symbol)


class _Benchmarks:
    """Benchmark cache double exposing only the service's cache readers."""

    def __init__(self, frames: dict[str, pd.DataFrame], candidates: dict[str, list[str]]):
        self._frames = frames
        self._candidates = candidates
        self.reads: list[tuple[str, str, str]] = []

    def get_benchmark_candidates(self, market: str) -> list[str]:
        return self._candidates[market]

    def load_benchmark_from_redis(self, symbol: str, period: str, market: str):
        return None

    def load_benchmark_from_database(self, symbol: str, period: str, market: str):
        self.reads.append((symbol, period, market))
        return self._frames.get(symbol)


def _closes(values: list[float]) -> pd.DataFrame:
    index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(values))
    return pd.DataFrame({"Close": values}, index=index)


# 300 sessions ending today. Price makes its high (110) at session 290, then
# holds 105; the benchmark dips at sessions 291 and 293. The RS line therefore
# makes new highs at 291 and 293 while price stays below 110: two blue dots in
# the window. A spike at 5 and a dip at 20 add a third blue dot long before it.
_STOCK = _closes([100.0] * 5 + [120.0] + [100.0] * 284 + [110.0] + [105.0] * 9)
_BENCHMARK = _closes([100.0] * 20 + [80.0] + [100.0] * 270 + [95.0, 100.0, 90.0] + [100.0] * 6)
_DAY = [ts.strftime("%Y-%m-%d") for ts in _STOCK.index]
_CANDIDATES = {"US": ["SPY", "IVV"], "HK": ["^HSI", "2800.HK"]}


def _rs_service(session_factory, prices: dict, benchmarks: dict) -> tuple[MarketCopilotService, _Prices, _Benchmarks]:
    price_cache, benchmark_cache = _Prices(prices), _Benchmarks(benchmarks, _CANDIDATES)
    return (
        MarketCopilotService(session_factory, _SETTINGS, price_cache=price_cache, benchmark_cache=benchmark_cache),
        price_cache,
        benchmark_cache,
    )


def test_rs_line_summary_reports_price_rs_line_and_blue_dots(session_factory):
    service, prices, _ = _rs_service(session_factory, {"NVDA": _STOCK}, {"SPY": _BENCHMARK})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": " nvda ", "period": "3mo"}))

    assert payload["available"] is True
    assert (payload["symbol"], payload["market"], payload["benchmark_symbol"], payload["period"]) == (
        "NVDA", "US", "SPY", "3mo",
    )
    assert payload["as_of_date"] == _DAY[-1]
    assert 60 <= payload["bars"] <= 66  # business days in 90 calendar days
    assert payload["price"] == {
        "latest_close": 105.0, "period_return_pct": 5.0, "period_high": 110.0, "period_low": 100.0,
        "distance_from_period_high_pct": -4.55,
    }
    # RS = close / benchmark, scaled so the first cached session is 1.0.
    assert payload["rs_line"] == {
        "latest": 1.05, "period_change_pct": 5.0, "period_high": 1.1667, "period_low": 1.0,
        "at_period_high": False, "distance_from_high_pct": -10.0,
    }
    assert payload["blue_dots"] == {"count": 2, "latest_date": _DAY[293], "recent_dates": [_DAY[291], _DAY[293]]}
    assert len(payload["recent_points"]) == 10
    assert payload["recent_points"][0] == {"date": _DAY[290], "close": 110.0, "rs_line": 1.1}
    assert payload["recent_points"][-1] == {"date": _DAY[299], "close": 105.0, "rs_line": 1.05}
    assert payload["freshness"]["as_of_date"] == _DAY[-1]
    assert [c["reference"] for c in payload["citations"]] == ["stock_prices:NVDA", "stock_prices:SPY"]
    assert prices.reads == [("NVDA", "2y")]


def test_rs_line_summary_at_a_new_high_says_so(session_factory):
    rising = _closes([100.0 + day for day in range(300)])
    service, _, _ = _rs_service(session_factory, {"NVDA": rising}, {"SPY": _closes([100.0] * 300)})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "6mo"}))

    assert payload["rs_line"]["at_period_high"] is True
    assert payload["rs_line"]["distance_from_high_pct"] == 0.0
    assert payload["price"]["latest_close"] == 399.0
    assert "at its period high" in payload["summary"]


def test_rs_line_summary_names_start_date_in_summary(session_factory):
    service, prices, benchmarks = _rs_service(session_factory, {"NVDA": _STOCK}, {"SPY": _BENCHMARK})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "2y"}))

    assert payload["available"] is True
    assert f"since {payload['start_date']}" in payload["summary"]
    assert prices.reads == [("NVDA", "2y")]
    assert benchmarks.reads == [("SPY", "2y", "US")]


def test_rs_line_summary_ignores_non_positive_closes(session_factory):
    zero_first = _closes([0.0] + [100.0] * 298 + [110.0])
    service, _, _ = _rs_service(session_factory, {"NVDA": zero_first}, {"SPY": _closes([100.0] * 300)})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "2y"}))

    assert payload["available"] is True
    assert payload["price"]["period_return_pct"] == 10.0
    assert payload["rs_line"]["period_change_pct"] == 10.0

    all_zero = _closes([0.0] * 300)
    empty_service, _, _ = _rs_service(session_factory, {"NVDA": all_zero}, {"SPY": _closes([100.0] * 300)})
    assert _ok(empty_service.call_tool("rs_line_summary", {"symbol": "NVDA"}))["available"] is False


def test_rs_line_summary_uses_the_symbols_market_benchmark(session_factory):
    with session_factory() as db:
        db.add(StockUniverse(symbol="0700.HK", name="Tencent", market="HK", currency="HKD",
                             exchange="XHKG", is_active=True, status="active", source="fixture"))
        db.commit()
    # Only the HK fallback is cached, so the primary index is skipped.
    service, _, benchmarks = _rs_service(session_factory, {"0700.HK": _STOCK}, {"2800.HK": _BENCHMARK, "SPY": _BENCHMARK})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": "0700.hk"}))

    assert payload["available"] is True
    assert (payload["market"], payload["benchmark_symbol"]) == ("HK", "2800.HK")
    assert benchmarks.reads == [("^HSI", "2y", "HK"), ("2800.HK", "2y", "HK")]


def test_rs_line_summary_keeps_inactive_symbols_market_and_rejects_unknown_market(session_factory):
    with session_factory() as db:
        db.add(StockUniverse(symbol="0700.HK", name="Tencent", market="HK", currency="HKD",
                             exchange="XHKG", is_active=False, status="inactive_manual", source="fixture"))
        db.commit()
    service, _, benchmarks = _rs_service(
        session_factory, {"0700.HK": _STOCK, "UNLISTED": _STOCK}, {"2800.HK": _BENCHMARK, "SPY": _BENCHMARK}
    )

    inactive = _ok(service.call_tool("rs_line_summary", {"symbol": "0700.HK", "period": "3mo"}))
    assert inactive["available"] is True
    assert (inactive["market"], inactive["benchmark_symbol"]) == ("HK", "2800.HK")

    unknown = _ok(service.call_tool("rs_line_summary", {"symbol": "UNLISTED", "period": "3mo"}))
    assert unknown["available"] is False
    assert (unknown["market"], unknown["benchmark_symbol"]) == (None, None)
    assert all(symbol != "SPY" for symbol, _, _ in benchmarks.reads)


@pytest.mark.parametrize(
    "symbol,market,tz,bench_symbol",
    [
        ("NVDA", "US", "America/New_York", "SPY"),
        ("0700.HK", "HK", "Asia/Hong_Kong", "^HSI"),
    ],
)
def test_rs_line_summary_aligns_tz_aware_benchmark_with_naive_stock_dates(
    session_factory, symbol, market, tz, bench_symbol
):
    if market != "US":
        with session_factory() as db:
            db.add(StockUniverse(symbol=symbol, name="Tencent", market=market, currency="HKD",
                                 exchange="XHKG", is_active=True, status="active", source="fixture"))
            db.commit()
    tz_benchmark = _BENCHMARK.copy()
    tz_benchmark.index = tz_benchmark.index.tz_localize(tz)
    service, _, _ = _rs_service(session_factory, {symbol: _STOCK}, {bench_symbol: tz_benchmark})

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": symbol, "period": "3mo"}))

    assert payload["available"] is True
    assert payload["as_of_date"] == _DAY[-1]
    assert payload["rs_line"]["period_high"] == 1.1667
    assert payload["blue_dots"] == {"count": 2, "latest_date": _DAY[293], "recent_dates": [_DAY[291], _DAY[293]]}


@pytest.mark.parametrize(
    "prices,benchmarks",
    [({}, {"SPY": _BENCHMARK}), ({"NVDA": _STOCK}, {}), ({}, {})],
    ids=["no-stock-history", "no-benchmark-history", "cold-cache"],
)
def test_rs_line_summary_without_cached_history_is_unavailable(session_factory, prices, benchmarks):
    service, _, _ = _rs_service(session_factory, prices, benchmarks)

    payload = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA"}))

    assert payload["available"] is False
    assert (payload["symbol"], payload["market"], payload["benchmark_symbol"], payload["period"]) == (
        "NVDA", "US", "SPY", "6mo",
    )
    assert payload["price"] is None and payload["rs_line"] is None
    assert payload["blue_dots"] == {"count": 0, "latest_date": None, "recent_dates": []}
    assert payload["recent_points"] == []
    assert payload["next_actions"]


def test_rs_line_summary_with_history_outside_the_window_is_unavailable(session_factory):
    stale = _STOCK.copy()
    stale.index = stale.index - pd.Timedelta(days=400)
    service, _, _ = _rs_service(session_factory, {"NVDA": stale}, {"SPY": _BENCHMARK})

    assert _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "3mo"}))["available"] is False


def test_rs_line_summary_never_fetches_a_cold_benchmark(session_factory, monkeypatch):
    """The real benchmark cache, cold, must answer unavailable without a provider call."""
    fetches: list[str] = []
    monkeypatch.setattr(
        BenchmarkCacheService, "fetch_and_cache_benchmark", lambda self, *a, **k: fetches.append("fetch")
    )
    engine = session_factory.kw["bind"]
    StockPrice.__table__.create(bind=engine)
    benchmarks = BenchmarkCacheService(redis_client=_NoRedis(), session_factory=session_factory)
    service = MarketCopilotService(
        session_factory, _SETTINGS, price_cache=_Prices({"NVDA": _STOCK}), benchmark_cache=benchmarks
    )

    cold = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "3mo"}))

    assert cold["available"] is False
    assert cold["benchmark_symbol"] == "SPY"

    with session_factory() as db:
        db.add_all(
            StockPrice(symbol="SPY", date=ts.date(), open=close, high=close, low=close, close=close, volume=1)
            for ts, close in _BENCHMARK["Close"].items()
        )
        db.commit()
    warm = _ok(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": "3mo"}))

    assert warm["available"] is True
    assert warm["rs_line"]["period_high"] == 1.1667
    assert fetches == []


class _NoRedis:
    def get(self, key):
        return None

    def set(self, *args, **kwargs):
        return True

    def setex(self, *args, **kwargs):
        return True


@pytest.mark.parametrize("symbol", ["", "   ", "NV DA", "x" * 21])
def test_rs_line_summary_rejects_a_malformed_symbol(service, symbol):
    assert _error_code(service.call_tool("rs_line_summary", {"symbol": symbol})) == "invalid_arguments"


@pytest.mark.parametrize("period", ["1mo", "5y"])
def test_rs_line_summary_rejects_an_unsupported_period(service, period):
    assert _error_code(service.call_tool("rs_line_summary", {"symbol": "NVDA", "period": period})) == "invalid_arguments"


# ---------------------------------------------------------------------------
# options_analytics
# ---------------------------------------------------------------------------

_QUALITY = {
    "source_spot_price": 100.0, "provider_spot_price": 100.5, "spot_disagreement_ratio": 0.005,
    "latest_contract_trade_at": "2026-03-29T19:55:00+00:00", "days_to_expiration": 14,
    "normalized_call_count": 5, "normalized_put_count": 5, "distinct_strike_count": 5,
    "open_interest_coverage": 1.0, "iv_coverage": 1.0, "volume_coverage": 1.0, "two_sided_quote_coverage": 1.0,
}
_METRICS = (
    "max_pain", "net_gex", "gamma_flip", "call_wall", "put_wall", "atm_iv", "skew_25_delta", "realized_volatility",
    "vrp", "activity_intensity", "call_put_volume_ratio", "volume_oi_ratio", "near_spot_volume_concentration",
    "near_spot_open_interest_concentration", "highest_contract_activity_ratio", "iv_percentile", "iv_rank",
    "max_pain_change_5", "net_gex_change_5", "gamma_flip_change_5", "atm_iv_change_5", "skew_25_delta_change_5",
    "realized_volatility_change_5", "vrp_change_5", "activity_intensity_change_5",
)


def _option_item(symbol: str, rank: int | None, *, kind: str = "current", strikes: tuple[float, ...] = ()):
    return SimpleNamespace(
        security_symbol=symbol, candidate_kind=kind, candidate_rank=rank, leader_rank=None,
        observation_state="available", core_valid=True, spot_price=100.0, expiration=date(2026, 4, 17),
        observation_at=datetime(2026, 3, 29, 20, tzinfo=UTC), activity_rank=rank,
        call_open_interest=1000, put_open_interest=900, call_volume=300, put_volume=250,
        short_history_observation_count=3, iv_history_observation_count=3, lifetime_observation_count=3,
        retry_count=0, evidence_json={"quality": _QUALITY}, assumptions_json={}, warnings_json=[], reasons_json=[],
        strike_points=[
            SimpleNamespace(strike=strike, call_open_interest=10, put_open_interest=5, call_volume=1, put_volume=1,
                            call_iv=0.3, put_iv=0.3, estimated_call_gex=1.0, estimated_put_gex=-1.0)
            for strike in strikes
        ],
        **{name: (1.5 if name == "max_pain" else None) for name in _METRICS},
    )


def _option_run(items: list) -> SimpleNamespace:
    return SimpleNamespace(
        id=17, market="US", source_feature_run_id=2, calculation_version="options-analytics-v1",
        schema_version="options-analytics-v1", provider="yahoo", as_of_date=date(2026, 3, 29),
        created_at=datetime(2026, 3, 29, 20, tzinfo=UTC), published_at=datetime(2026, 3, 29, 22, tzinfo=UTC),
        expected_count=4, current_count=3, continuity_count=1, completed_count=4, core_valid_current_count=3,
        failed_count=0, retried_count=0, coverage=0.75, warnings_json=[], assumptions_json={}, items=items,
    )


class _OptionQueries:
    """OptionsAnalyticsQueries double recording what each read asked for."""

    def __init__(self, run=None, detail=None, stale=False):
        self._run, self._detail, self._stale = run, detail, stale
        self.requests: list[tuple] = []

    def get_published_command_center(self, market):
        self.requests.append(("command_center", market))
        return self._run

    def get_published_symbol_detail(self, symbol, market):
        self.requests.append(("symbol", symbol, market))
        return self._detail

    def is_stale(self, run, market):
        return self._stale


def _options_service(session_factory, queries) -> MarketCopilotService:
    return MarketCopilotService(session_factory, _SETTINGS, options_queries_factory=lambda db: queries)


_COMMAND_CENTER = _option_run(
    [_option_item("MSFT", 2), _option_item("AAPL", 1), _option_item("NVDA", 3), _option_item("OLD", 4, kind="continuity")]
)


def test_options_command_center_truncates_to_limit(session_factory):
    queries = _OptionQueries(run=_COMMAND_CENTER)

    payload = _ok(_options_service(session_factory, queries).call_tool("options_analytics", {"limit": 2}))

    assert (payload["available"], payload["mode"], payload["market"]) == (True, "command_center", "US")
    # Continuity rows are not current; the rest rank by candidate rank.
    assert [row["symbol"] for row in payload["command_center"]["items"]] == ["AAPL", "MSFT"]
    assert (payload["total_items"], payload["truncated"]) == (3, True)
    assert payload["command_center"]["run_id"] == 17
    assert payload["command_center"]["stale"] is False
    assert payload["citations"][0]["reference"] == "options_analytics_runs:17"
    assert payload["freshness"]["as_of_date"] == "2026-03-29"
    assert queries.requests == [("command_center", "US")]


def test_options_command_center_reports_staleness(session_factory):
    service = _options_service(session_factory, _OptionQueries(run=_COMMAND_CENTER, stale=True))

    payload = _ok(service.call_tool("options_analytics", {}))

    assert payload["truncated"] is False
    assert payload["command_center"]["stale"] is True
    assert {"key": "stale", "value": True, "source": "options_analytics_runs", "as_of": "2026-03-29"} in payload["facts"]
    assert "stale" in payload["summary"]


def test_options_command_center_without_a_published_run_is_unavailable(session_factory):
    payload = _ok(_options_service(session_factory, _OptionQueries()).call_tool("options_analytics", {}))

    assert (payload["available"], payload["mode"], payload["market"]) == (False, "command_center", "US")
    assert payload["command_center"] is None
    assert payload["next_actions"]


def test_options_symbol_detail_returns_the_symbols_strikes(session_factory):
    detail = SimpleNamespace(
        run=_COMMAND_CENTER, item=_option_item("AAPL", 1, strikes=(105.0, 95.0, 100.0)), history=[]
    )
    queries = _OptionQueries(detail=detail)

    payload = _ok(_options_service(session_factory, queries).call_tool("options_analytics", {"symbol": " aapl "}))

    assert (payload["available"], payload["mode"], payload["symbol"]) == (True, "symbol", "AAPL")
    assert payload["detail"]["item"]["symbol"] == "AAPL"
    assert [point["strike"] for point in payload["detail"]["strike_points"]] == [95.0, 100.0, 105.0]
    assert queries.requests == [("symbol", "AAPL", "US")]


def test_options_symbol_detail_for_an_untracked_symbol_is_unavailable(session_factory):
    payload = _ok(_options_service(session_factory, _OptionQueries()).call_tool("options_analytics", {"symbol": "zzzz"}))

    assert (payload["available"], payload["mode"], payload["symbol"]) == (False, "symbol", "ZZZZ")
    assert payload["detail"] is None


@pytest.mark.parametrize("arguments", [{}, {"symbol": "AAPL"}])
def test_options_analytics_fails_closed_when_its_store_is_unreadable(service, arguments):
    # The MCP fixture database has no options tables, so the real reader raises.
    result = service.call_tool("options_analytics", arguments)

    assert _error_code(result) == "options_analytics_unavailable"
    assert "options_analytics_run" not in result["structuredContent"]["error"]["message"]


def test_options_analytics_with_empty_tables_is_unavailable(session_factory, service):
    engine = session_factory.kw["bind"]
    for model in (OptionsAnalyticsRun, OptionsAnalyticsRunItem, OptionsAnalyticsStrikePoint, OptionsAnalyticsPointer):
        model.__table__.create(bind=engine)

    payload = _ok(service.call_tool("options_analytics", {}))

    assert payload["available"] is False


@pytest.mark.parametrize(
    "arguments",
    [{"symbol": ""}, {"symbol": "   "}, {"symbol": "NV DA"}, {"symbol": "x" * 21}, {"limit": 0}, {"limit": 81}],
)
def test_options_analytics_rejects_invalid_arguments(service, arguments):
    assert _error_code(service.call_tool("options_analytics", arguments)) == "invalid_arguments"

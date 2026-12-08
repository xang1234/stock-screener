"""Unit tests for the Hermes Market Copilot service."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest
from sqlalchemy import delete

import app.interfaces.mcp.market_copilot as market_copilot_module
from app.interfaces.mcp.market_copilot import MarketCopilotService
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.models.stock import StockFundamental
from app.models.theme import ThemeMetrics
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from tests.helpers.mcp_fixture import (
    _details,
    create_mcp_test_session_factory,
    seed_market_copilot_data,
)
from tests.helpers.query_counter import count_queries
from tests.helpers.taxonomy_authority import set_economic_authority


@pytest.fixture()
def session_factory():
    factory, _engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    return factory


@pytest.fixture()
def read_only_service(session_factory):
    return MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )


def _tool_payload(result: dict) -> dict:
    assert result.get("isError") is not True
    return result["structuredContent"]


def test_lists_expected_tools(read_only_service):
    tool_names = {tool["name"] for tool in read_only_service.list_tools()}
    assert tool_names == {
        "market_overview",
        "compare_feature_runs",
        "find_candidates",
        "find_setups",
        "list_presets",
        "explain_symbol",
        "list_watchlists",
        "watchlist_snapshot",
        "theme_state",
        "task_status",
        "watchlist_add",
        "group_rankings",
        "search_stocks",
        "stock_lookup",
        "stock_snapshot",
        "breadth_snapshot",
        "daily_digest",
        # Read-only facts that used to come from the temporary gateway.
        "market_calendar_status",
        "earnings_lookup",
        "rs_line_summary",
        "options_analytics",
    }


def test_every_tool_publishes_its_mcp_annotations(read_only_service):
    """Clients gate confirmation prompts on these hints: only watchlist_add may write."""
    read_only = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
    write = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

    annotations = {tool["name"]: tool["annotations"] for tool in read_only_service.list_tools()}

    assert annotations.pop("watchlist_add") == write
    assert annotations and all(value == read_only for value in annotations.values())


def test_market_overview_returns_expected_sections(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("market_overview", {}))

    assert "Published feature run 2" in payload["summary"]
    assert payload["runs"]["selected"]["id"] == 2
    assert payload["breadth"]["date"] == "2026-03-29"
    assert payload["alerts"][0]["title"] == "AI Infrastructure velocity spike"
    task_names = {task["name"] for task in payload["tasks"]}
    assert "daily-market-pipeline-hk" in task_names
    assert "daily-market-pipeline-cn" in task_names
    assert payload["top_candidates"][0]["symbol"] == "NVDA"
    assert payload["citations"][2]["as_of"] == "2026-03-29"


def test_market_overview_serves_no_legacy_theme_alerts_in_economic_mode(session_factory, read_only_service):
    with session_factory() as db:
        set_economic_authority(db)

    payload = _tool_payload(read_only_service.call_tool("market_overview", {}))

    assert payload["alerts"] == []
    assert payload["unavailable"] == {"theme_alerts": "not_defined_for_economic_taxonomy"}
    assert "unread_theme_alerts" not in {fact["key"] for fact in payload["facts"]}
    assert "Theme alerts are unavailable" in payload["summary"]


def test_find_candidates_applies_filters(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "find_candidates",
            {
                "filters": {
                    "min_score": 83,
                    "stage": 2,
                    "sort_field": "composite_score",
                    "sort_order": "desc",
                },
                "limit": 10,
            },
        )
    )

    symbols = [row["symbol"] for row in payload["symbols"]]
    assert symbols == ["NVDA", "PANW", "AVGO"]


def test_find_candidates_preserves_sector_substring_filter(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "find_candidates",
            {
                "filters": {
                    "sector": "technology",
                    "sort_field": "composite_score",
                    "sort_order": "desc",
                },
                "limit": 10,
            },
        )
    )

    assert [row["symbol"] for row in payload["symbols"]] == [
        "NVDA",
        "PANW",
        "AVGO",
        "MSFT",
        "SNOW",
    ]


def test_explain_symbol_full_returns_explanation_and_peers(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "explain_symbol",
            {"symbol": "nvda", "depth": "full"},
        )
    )

    assert payload["symbol"] == "NVDA"
    assert payload["result"]["rating"] == "Strong Buy"
    assert payload["explanation"]["symbol"] == "NVDA"
    assert payload["peers"][0]["symbol"] == "AVGO"
    assert payload["setup_payload"]["se_explain"]["thesis"].startswith("NVDA")


def test_theme_state_for_named_theme_returns_constituents(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "theme_state",
            {"theme_name": "AI", "limit": 5},
        )
    )

    assert payload["theme"]["display_name"] == "AI Infrastructure"
    assert [row["symbol"] for row in payload["constituents"]] == ["NVDA", "AVGO"]
    assert payload["alerts"][0]["alert_type"] == "velocity_spike"


def test_economic_theme_state_lists_each_exposure_kind_once_and_counts_stocks(
    session_factory, read_only_service, monkeypatch
):
    from app.services.economic_theme_read_service import EconomicThemeReader

    with session_factory() as db:
        set_economic_authority(db)

    def row(exposure_id, security_id, symbol, kind, strength):
        return {
            "exposure_id": exposure_id,
            "security_id": security_id,
            "canonical_symbol": symbol,
            "exposure_kind": kind,
            "exposure_strength": strength,
        }

    catalog = {
        "generation_id": "generation-1",
        "generation": {"published_at": None},
        "themes": [
            {
                "economic_theme_id": "00000000-0000-0000-0000-000000000007",
                "display_name": "AI Accelerators",
                "constituents": [
                    row("e1", 1, "NVDA", "direct", 0.4),
                    row("e2", 2, "AMD", "direct", 0.7),
                    row("e3", 1, "NVDA", "direct", 0.9),
                    row("e4", 1, "NVDA", "supplier", 0.5),
                ],
            }
        ],
    }
    monkeypatch.setattr(EconomicThemeReader, "read_current_catalog", lambda self: catalog)

    payload = _tool_payload(
        read_only_service.call_tool("theme_state", {"theme_name": "AI Accelerators"})
    )

    assert [row["exposure_id"] for row in payload["constituents"]] == ["e3", "e2", "e4"]
    facts = {fact["key"]: fact["value"] for fact in payload["facts"]}
    assert facts["published_constituents"] == 2
    assert "has 2 published constituents" in payload["summary"]


def test_economic_theme_state_counts_stocks_before_the_detail_limit(
    session_factory, read_only_service, monkeypatch
):
    from app.services.economic_theme_read_service import EconomicThemeReader

    with session_factory() as db:
        set_economic_authority(db)

    def row(exposure_id, security_id, symbol, kind):
        return {
            "exposure_id": exposure_id,
            "security_id": security_id,
            "canonical_symbol": symbol,
            "exposure_kind": kind,
            "exposure_strength": 0.5,
        }

    catalog = {
        "generation_id": "generation-1",
        "generation": {"published_at": None},
        "themes": [
            {
                "economic_theme_id": "00000000-0000-0000-0000-000000000008",
                "display_name": "Copper",
                "constituents": [
                    row("e1", 1, "FCX", "direct"),
                    row("e2", 1, "FCX", "supplier"),
                    row("e3", 2, "SCCO", "direct"),
                ],
            }
        ],
    }
    monkeypatch.setattr(EconomicThemeReader, "read_current_catalog", lambda self: catalog)

    payload = _tool_payload(
        read_only_service.call_tool("theme_state", {"theme_name": "Copper", "limit": 2})
    )

    assert len(payload["constituents"]) == 2
    facts = {fact["key"]: fact["value"] for fact in payload["facts"]}
    assert facts["published_constituents"] == 2
    assert "has 2 published constituents" in payload["summary"]


def test_list_watchlists_returns_each_watchlist_with_its_item_count(session_factory, read_only_service):
    with session_factory() as db:
        db.add(UserWatchlist(id=3, name="Archive", position=1, include_in_daily_scan=True))
        db.commit()

    payload = _tool_payload(read_only_service.call_tool("list_watchlists", {}))

    assert [(row["name"], row["position"], row["item_count"]) for row in payload["watchlists"]] == [
        ("Leaders", 0, 2),
        ("Archive", 1, 0),
        ("Breakouts", 1, 2),
    ]
    assert payload["watchlists"][0]["description"] == "Leadership names"
    assert payload["watchlists"][0]["color"] == "#00838f"
    assert payload["watchlists"][1]["include_in_daily_scan"] is True
    assert payload["watchlists"][0]["updated_at"] is not None
    facts = {fact["key"]: fact["value"] for fact in payload["facts"]}
    assert facts == {"watchlist_count": 3, "total_watchlist_items": 4}
    assert [c["reference"] for c in payload["citations"]] == [
        "user_watchlists:1",
        "user_watchlists:3",
        "user_watchlists:2",
    ]
    assert payload["next_actions"] == [
        "Use watchlist_snapshot with a watchlist name to inspect its current ratings and missing symbols."
    ]


def test_list_watchlists_reads_any_number_of_watchlists_in_constant_queries():
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    service = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    with count_queries(engine) as small:
        small_payload = _tool_payload(service.call_tool("list_watchlists", {}))
    with factory() as db:
        db.add_all(UserWatchlist(id=10 + n, name=f"List {n}", position=5) for n in range(8))
        db.commit()
    with count_queries(engine) as large:
        large_payload = _tool_payload(service.call_tool("list_watchlists", {}))
    engine.dispose()

    assert len(small_payload["watchlists"]) == 2
    assert len(large_payload["watchlists"]) == 10
    assert large["count"] == small["count"] <= 2


def test_list_watchlists_without_watchlists_says_how_to_start(session_factory, read_only_service):
    with session_factory() as db:
        db.query(WatchlistItem).delete()
        db.query(UserWatchlist).delete()
        db.commit()

    payload = _tool_payload(read_only_service.call_tool("list_watchlists", {}))

    assert payload["watchlists"] == []
    assert payload["citations"] == []
    assert payload["next_actions"] == ["Create a watchlist in StockScreenClaude before using watchlist_snapshot."]


def test_watchlist_snapshot_does_not_treat_like_wildcards_as_fuzzy_matches(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("watchlist_snapshot", {"watchlist": "%"}))

    assert "was not found" in payload["summary"]
    assert payload["watchlist"] is None


def _add_ipo_above_a_fully_scored_leader(session_factory) -> None:
    """NVDA gains a Minervini score; IPO, on Leaders, outscores it on its uplift alone."""
    with session_factory() as db:
        nvda = db.query(StockFeatureDaily).filter_by(run_id=2, symbol="NVDA").one()
        nvda.details_json = {**nvda.details_json, "minervini_score": 92.0}
        details = _details(
            "IPO", 99.0, "Strong Buy", 2, 95, "Software", 40.0, 9_000_000,
            5_000_000_000, 40.0, 50.0,
        )
        db.add(
            StockFeatureDaily(
                run_id=2,
                symbol="IPO",
                as_of_date=date(2026, 3, 29),
                composite_score=99.0,
                overall_rating=5,
                passes_count=1,
                details_json={**details, "scan_mode": "ipo_weighted", "ipo_score": 70.0},
            )
        )
        db.add(WatchlistItem(watchlist_id=1, symbol="IPO", display_name="Young IPO", position=2))
        db.commit()


def test_watchlist_snapshot_strongest_puts_fully_scored_rows_first(session_factory, read_only_service):
    _add_ipo_above_a_fully_scored_leader(session_factory)

    payload = _tool_payload(read_only_service.call_tool("watchlist_snapshot", {"watchlist": "Leaders"}))

    assert [row["symbol"] for row in payload["strongest"]] == ["NVDA", "IPO"]


def test_watchlist_scoped_candidates_put_fully_scored_rows_first(session_factory, read_only_service):
    _add_ipo_above_a_fully_scored_leader(session_factory)

    payload = _tool_payload(read_only_service.call_tool("find_candidates", {"universe": "Leaders"}))

    assert [row["symbol"] for row in payload["symbols"]] == ["NVDA", "IPO"]


def test_theme_state_does_not_treat_like_wildcards_as_fuzzy_matches(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("theme_state", {"theme_name": "%", "limit": 5}))

    assert "No active theme matched" in payload["summary"]
    assert payload["themes"] == []


def test_task_status_unknown_task_returns_guidance(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "task_status",
            {"task_name": "not-a-real-task"},
        )
    )

    assert "not registered" in payload["summary"]
    assert payload["tasks"] == []
    assert payload["next_actions"]


def test_task_status_handles_tasks_without_history(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("task_status", {}))

    assert payload["tasks"]
    assert any(task["last_run"] is None for task in payload["tasks"])
    assert "scheduled tasks tracked" in payload["summary"]


def test_watchlist_add_respects_write_gate(read_only_service):
    result = read_only_service.call_tool(
        "watchlist_add",
        {"watchlist": "Leaders", "symbols": ["MSFT"], "reason": "Fixture add"},
    )
    payload = _tool_payload(result)

    assert payload["writes_enabled"] is False
    assert payload["added"] == []
    assert payload["skipped"] == ["MSFT"]


def test_watchlist_add_writes_when_enabled(session_factory):
    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=True,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )
    payload = _tool_payload(
        service.call_tool(
            "watchlist_add",
            {"watchlist": "Leaders", "symbols": ["MSFT", "NVDA"], "reason": "Promote"},
        )
    )

    assert payload["writes_enabled"] is True
    assert payload["added"] == [{"symbol": "MSFT", "display_name": "Microsoft Corporation", "reason": "Promote"}]
    assert payload["skipped"] == ["NVDA"]

    snapshot = _tool_payload(service.call_tool("watchlist_snapshot", {"watchlist": "Leaders"}))
    symbols = [row["symbol"] for row in snapshot["items"]]
    assert symbols == ["NVDA", "MSFT"]


def _writable_service(session_factory):
    return MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=True,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )


def test_watchlist_add_reports_symbols_outside_the_active_universe(session_factory):
    from app.models.stock_universe import StockUniverse

    with session_factory() as db:
        db.query(StockUniverse).filter(StockUniverse.symbol == "SNOW").update(
            {"is_active": False, "status": "delisted"}
        )
        db.commit()

    payload = _tool_payload(
        _writable_service(session_factory).call_tool(
            "watchlist_add", {"watchlist": "Leaders", "symbols": ["MSFT", "SNOW", "ZZZZ"]}
        )
    )

    assert [row["symbol"] for row in payload["added"]] == ["MSFT"]
    assert payload["invalid"] == ["SNOW", "ZZZZ"]
    with session_factory() as db:
        assert {item.symbol for item in db.query(WatchlistItem).filter(WatchlistItem.watchlist_id == 1)} == {
            "NVDA", "AAPL", "MSFT",
        }


def test_watchlist_add_refuses_to_pass_the_watchlist_cap(session_factory, monkeypatch):
    import app.services.watchlist_capacity as capacity

    monkeypatch.setattr(capacity, "MAX_CUSTOM_UNIVERSE_SYMBOLS", 3)

    result = _writable_service(session_factory).call_tool(
        "watchlist_add", {"watchlist": "Leaders", "symbols": ["MSFT", "SNOW"]}
    )

    error = result["structuredContent"]["error"]
    assert error["code"] == "invalid_arguments"
    assert "at most 3 symbols" in error["details"]["message"]
    with session_factory() as db:
        assert db.query(WatchlistItem).filter(WatchlistItem.watchlist_id == 1).count() == 2


def test_stock_snapshot_only_marks_theme_metrics_fresh_when_metrics_exist(session_factory, read_only_service):
    with session_factory() as db:
        run = db.query(FeatureRun).filter(FeatureRun.status == "published").order_by(FeatureRun.id.desc()).first()
        assert run is not None
        db.execute(delete(ThemeMetrics).where(ThemeMetrics.date == run.as_of_date))
        db.commit()

    payload = _tool_payload(read_only_service.call_tool("stock_snapshot", {"symbol": "NVDA"}))

    assert payload["themes"]
    assert all(theme["momentum_score"] is None for theme in payload["themes"])
    assert "theme_metrics" not in payload["freshness"]["sources"]


def test_stock_lookup_returns_universe_info(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("stock_lookup", {"symbol": "nvda"}))

    assert payload["stock"]["symbol"] == "NVDA"
    assert payload["stock"]["name"] == "NVIDIA Corporation"
    assert payload["stock"]["sector"] == "Information Technology"
    assert payload["technicals"] is None


def test_stock_lookup_with_technicals(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "stock_lookup",
            {"symbol": "NVDA", "include_technicals": True},
        )
    )

    assert payload["stock"]["symbol"] == "NVDA"
    assert payload["technicals"] is not None
    assert payload["technicals"]["composite_score"] == 92.0
    assert payload["technicals"]["rs_rating"] == 95


def test_stock_lookup_unknown_symbol(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("stock_lookup", {"symbol": "ZZZZ"}))

    assert payload["stock"] is None
    assert "not found" in payload["summary"]


def test_stock_snapshot_returns_combined_context(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("stock_snapshot", {"symbol": "NVDA"}))

    assert payload["stock"]["symbol"] == "NVDA"
    assert payload["technicals"]["composite_score"] == 92.0
    assert payload["themes"][0]["display_name"] == "AI Infrastructure"
    assert payload["watchlists"][0]["name"] == "Leaders"
    assert payload["breadth"]["date"] == "2026-03-29"
    assert "earnings" not in payload
    assert "explanation" not in payload


def test_stock_snapshot_include_earnings_and_explanation(session_factory):
    with session_factory() as db:
        db.add(
            StockFundamental(
                symbol="NVDA",
                event_calendar_as_of_date=date(2026, 3, 27),
                next_earnings_date=date(2026, 5, 20),
            )
        )
        db.commit()

    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
        now_provider=lambda: datetime(2026, 3, 29, 16, 0, tzinfo=UTC),
    )

    payload = _tool_payload(
        service.call_tool(
            "stock_snapshot",
            {"symbol": "NVDA", "include_earnings": True, "include_explanation": True},
        )
    )

    assert payload["earnings"]["available"] is True
    assert payload["earnings"]["freshness_status"] == "ok"
    assert payload["earnings"]["next_earnings_date"] == "2026-05-20"
    assert payload["earnings"]["date_confirmation"] == "unknown"
    assert payload["explanation"]["symbol"] == "NVDA"
    assert payload["explanation"]["rating"] == "Strong Buy"
    assert payload["explanation"]["screener_explanations"]
    assert payload["freshness"]["sources"]["earnings_calendar"] == "xang_yahoo_calendar"
    assert payload["freshness"]["sources"]["fundamentals"] == "stock_fundamentals"
    citation_sources = {c["source"] for c in payload["citations"]}
    assert {"stock_fundamentals", "feature_run"}.issubset(citation_sources)


def test_stock_snapshot_include_explanation_without_run_returns_none(session_factory):
    with session_factory() as db:
        db.query(FeatureRun).update({FeatureRun.status: "failed"})
        db.commit()

    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )

    payload = _tool_payload(
        service.call_tool("stock_snapshot", {"symbol": "NVDA", "include_explanation": True})
    )

    assert payload["technicals"] is None
    assert payload["explanation"] is None


def test_stock_snapshot_unknown_symbol_with_optional_flags(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool(
            "stock_snapshot",
            {"symbol": "ZZZZ", "include_earnings": True, "include_explanation": True},
        )
    )

    assert payload["stock"] is None
    assert payload["earnings"] is None
    assert payload["explanation"] is None


def test_find_candidates_schema_exposes_sort_field_enum(read_only_service):
    tools = {tool["name"]: tool for tool in read_only_service.list_tools()}
    filters_schema = tools["find_candidates"]["inputSchema"]["$defs"]["CandidateFilters"]
    sort_enum = set(filters_schema["properties"]["sort_field"]["enum"])

    assert sort_enum == {
        "composite_score",
        "rs_rating",
        "price",
        "market_cap",
        "volume",
        "eps_growth_qq",
        "sales_growth_qq",
        "stage",
    }


def test_call_tool_and_errors_emit_compact_json_text(read_only_service):
    ok = read_only_service.call_tool("list_watchlists", {})
    err = read_only_service.call_tool("no_such_tool", {})

    for result in (ok, err):
        text = result["content"][0]["text"]
        assert "\n" not in text
        assert json.loads(text) == result["structuredContent"]


def test_stock_snapshot_without_published_run_does_not_duplicate_theme_rows(session_factory):
    with session_factory() as db:
        db.query(FeatureRun).update({FeatureRun.status: "failed"})
        db.commit()

    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
    )

    payload = _tool_payload(service.call_tool("stock_snapshot", {"symbol": "NVDA"}))

    assert payload["technicals"] is None
    assert [theme["display_name"] for theme in payload["themes"]] == ["AI Infrastructure"]


def test_breadth_snapshot_returns_multiple_days(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("breadth_snapshot", {"days": 5}))

    assert len(payload["snapshots"]) == 3  # only 3 seeded
    assert payload["snapshots"][0]["date"] == "2026-03-29"
    assert payload["snapshots"][1]["date"] == "2026-03-28"


def test_breadth_snapshot_default_days(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("breadth_snapshot", {}))

    assert len(payload["snapshots"]) >= 1
    assert payload["facts"][0]["key"] == "latest_date"


def test_group_rankings_returns_rankings(read_only_service):
    payload = _tool_payload(
        read_only_service.call_tool("group_rankings", {"limit": 10, "period": "1w"})
    )

    assert len(payload["rankings"]) == 2
    assert payload["rankings"][0]["industry_group"] == "Semiconductors"
    assert payload["rankings"][0]["rank"] == 1


def test_daily_digest_returns_envelope(read_only_service):
    payload = _tool_payload(read_only_service.call_tool("daily_digest", {}))

    assert "digest" in payload
    assert payload["digest"]["as_of_date"] is not None
    assert payload["digest"]["market"]["stance"] is not None
    assert "Daily digest" in payload["summary"]


def test_invalid_sort_field_returns_tool_error(read_only_service):
    result = read_only_service.call_tool(
        "find_candidates",
        {"filters": {"sort_field": "not_supported"}},
    )

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


def test_invalid_sort_field_returns_tool_error_for_watchlist_scope(read_only_service):
    result = read_only_service.call_tool(
        "find_candidates",
        {"universe": "Leaders", "filters": {"sort_field": "not_supported"}},
    )

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


_SYMBOL_TOOLS = (
    "explain_symbol",
    "stock_lookup",
    "stock_snapshot",
    "earnings_lookup",
    "rs_line_summary",
    "options_analytics",
)


@pytest.mark.parametrize("tool", _SYMBOL_TOOLS)
@pytest.mark.parametrize("symbol", ["   ", "NV DA", "AAPL; DROP TABLE", "X" * 21])
def test_every_symbol_tool_rejects_a_malformed_ticker(read_only_service, tool, symbol):
    result = read_only_service.call_tool(tool, {"symbol": symbol})

    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("tool", _SYMBOL_TOOLS)
@pytest.mark.parametrize("symbol,expected", [("  brk.b ", "BRK.B"), ("0700.hk", "0700.HK"), ("rds-a", "RDS-A")])
def test_every_symbol_tool_normalizes_a_ticker_the_same_way(read_only_service, tool, symbol, expected):
    args = read_only_service._tool_specs[tool].args_model.model_validate({"symbol": symbol})

    assert args.symbol == expected


def _feature_row_reads(counter: dict) -> list[str]:
    """Statements that read feature rows (a run's readiness probe selects none)."""
    return [s for s in counter["statements"] if "stock_feature_daily.symbol as" in s.lower()]


def test_compare_feature_runs_caps_added_and_removed_at_the_limit(session_factory, read_only_service):
    stamp = datetime(2026, 3, 31, 21, tzinfo=UTC)
    with session_factory() as db:
        for run_id, prefix in ((3, "OLD"), (4, "NEW")):
            db.add(
                FeatureRun(
                    id=run_id, as_of_date=date(2026, 3, 27 + run_id), run_type="daily_snapshot",
                    status="published", created_at=stamp, completed_at=stamp, published_at=stamp,
                )
            )
            db.add_all(
                StockFeatureDaily(
                    run_id=run_id, symbol=f"{prefix}{n}", as_of_date=date(2026, 3, 27 + run_id),
                    composite_score=50.0 + n, overall_rating=3, passes_count=1, details_json={},
                )
                for n in range(5)
            )
        db.commit()

    payload = _tool_payload(
        read_only_service.call_tool("compare_feature_runs", {"run_a": 3, "run_b": 4, "limit": 2})
    )

    assert [row["symbol"] for row in payload["added"]] == ["NEW4", "NEW3"]
    assert [row["symbol"] for row in payload["removed"]] == ["OLD4", "OLD3"]
    assert (payload["summary_stats"]["added_count"], payload["summary_stats"]["removed_count"]) == (5, 5)
    assert "5 added, 5 removed" in payload["summary"]


@pytest.mark.parametrize(
    "tool,arguments,rows_key",
    [
        ("watchlist_snapshot", {"watchlist": "Leaders"}, "items"),
        ("find_candidates", {"universe": "Leaders", "limit": 100}, "symbols"),
    ],
)
def test_a_watchlist_of_any_size_takes_one_feature_store_query(tool, arguments, rows_key):
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    service = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    with count_queries(engine) as small:
        _tool_payload(service.call_tool(tool, arguments))
    with factory() as db:
        for n in range(18):  # Leaders grows from 2 to 20 symbols.
            symbol = f"T{n:02d}"
            db.add(WatchlistItem(watchlist_id=1, symbol=symbol, position=10 + n))
            db.add(
                StockFeatureDaily(
                    run_id=2, symbol=symbol, as_of_date=date(2026, 3, 29), composite_score=70.0,
                    overall_rating=4, passes_count=2,
                    details_json=_details(symbol, 70.0, "Buy", 2, 80, "Software", 50.0, 1_000_000, 1_000_000_000, 10.0, 10.0),
                )
            )
        db.commit()
    with count_queries(engine) as large:
        payload = _tool_payload(service.call_tool(tool, arguments))
    engine.dispose()

    # NVDA and the 18 new symbols; AAPL has no row in run 2.
    assert len(payload[rows_key]) == 19
    assert len(_feature_row_reads(large)) == len(_feature_row_reads(small)) == 1


@pytest.mark.parametrize("tool", ["find_candidates", "find_setups", "market_overview"])
def test_run_queries_skip_the_total_count_nobody_reads(tool):
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    service = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    with count_queries(engine) as counter:
        _tool_payload(service.call_tool(tool, {}))
    engine.dispose()

    statements = [s.lower() for s in counter["statements"]]
    assert _feature_row_reads(counter)
    assert not [s for s in statements if "count(" in s and "stock_feature_daily" in s]


@pytest.mark.parametrize(
    "tool,arguments,reads",
    [
        ("explain_symbol", {"symbol": "NVDA"}, 1),
        ("explain_symbol", {"symbol": "NVDA", "depth": "full"}, 2),  # the row, then at most 5 peers
        ("stock_snapshot", {"symbol": "NVDA", "include_explanation": True}, 1),
    ],
)
def test_symbol_tools_read_the_feature_row_once(tool, arguments, reads):
    factory, engine = create_mcp_test_session_factory()
    seed_market_copilot_data(factory)
    service = MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))

    with count_queries(engine) as counter:
        payload = _tool_payload(service.call_tool(tool, arguments))
    engine.dispose()

    assert payload.get("explanation") is not None
    assert len(_feature_row_reads(counter)) == reads


class _StubGroupRanks:
    """A group-rank service whose stored rows are damaged or whose driver fails."""

    def __init__(self, *, rankings=None, error=None):
        self._rankings = rankings
        self._error = error

    def get_current_rankings(self, db, **kwargs):
        if self._error is not None:
            raise self._error
        return self._rankings

    def get_rank_movers(self, db, **kwargs):
        return {"gainers": [], "losers": []}


def test_an_internal_value_error_is_not_blamed_on_the_arguments(read_only_service, monkeypatch):
    """A stored date that will not parse is a ValueError; the request was still valid."""
    stub = _StubGroupRanks(rankings=[{"date": "2026-13-45", "industry_group": "Software", "rank": 1}])
    monkeypatch.setattr(market_copilot_module, "get_group_rank_service", lambda: stub)

    result = read_only_service.call_tool("group_rankings", {})

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "tool_execution_failed"
    assert "2026-13-45" not in result["content"][0]["text"]


def test_an_unhandled_failure_never_reaches_the_client(read_only_service, monkeypatch):
    secret = "connection refused for postgresql://user:hunter2@db/app"
    stub = _StubGroupRanks(error=RuntimeError(secret))
    monkeypatch.setattr(market_copilot_module, "get_group_rank_service", lambda: stub)

    result = read_only_service.call_tool("group_rankings", {})

    error = result["structuredContent"]["error"]
    assert error["code"] == "tool_execution_failed"
    assert error["message"] == "group_rankings failed due to an internal error."
    assert "hunter2" not in result["content"][0]["text"]


def test_comparing_a_run_with_itself_is_an_argument_error(read_only_service):
    result = read_only_service.call_tool("compare_feature_runs", {"run_a": 2, "run_b": 2})

    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize(
    "tool,arguments",
    [
        ("find_candidates", {"filters": {"min_price": 100, "max_price": 10}}),
        ("find_candidates", {"filters": {"text_query": "   "}}),
        ("find_candidates", {"filters": {"rating": ""}}),
        ("find_candidates", {"filters": {"min_eps_growth_qq": float("nan")}}),
        ("find_setups", {"max_distance_to_pivot_pct": float("inf")}),
    ],
    ids=["min-gt-max", "blank-text-query", "empty-rating", "nan-bound", "inf-pivot-bound"],
)
def test_invalid_domain_filter_arguments_return_invalid_arguments(read_only_service, tool, arguments):
    result = read_only_service.call_tool(tool, arguments)

    assert result["isError"] is True
    assert result["structuredContent"]["error"]["code"] == "invalid_arguments"


@pytest.mark.parametrize("tool", ["stock_lookup", "stock_snapshot", "explain_symbol"])
def test_symbol_validation_accepts_nse_ampersand_tickers(read_only_service, tool):
    result = read_only_service.call_tool(tool, {"symbol": "M&M.NS"})

    assert result.get("isError") is not True


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("market_overview", {}),
        ("find_candidates", {}),
        ("list_watchlists", {}),
        ("theme_state", {}),
    ],
)
def test_freshness_generated_at_follows_the_injected_clock(session_factory, tool, arguments):
    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(mcp_watchlist_writes_enabled=False),
        now_provider=lambda: datetime(2026, 3, 29, 16, 0),
    )

    payload = _tool_payload(service.call_tool(tool, arguments))

    # A naive clock reading is UTC, as every other timestamp the service stamps.
    assert payload["freshness"]["generated_at"] == "2026-03-29T16:00:00+00:00"

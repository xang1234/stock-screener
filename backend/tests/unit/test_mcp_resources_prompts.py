"""MCP resources and prompts, served the same way over NDJSON stdio and Streamable HTTP."""

from __future__ import annotations

import asyncio
import json
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from app.interfaces.mcp.http_transport import mcp_router
from app.interfaces.mcp.market_copilot import CANDIDATE_FIELDS, MarketCopilotService
from app.interfaces.mcp.server import MarketCopilotMcpServer, StdioTransport
from tests.helpers.mcp_fixture import create_mcp_test_session_factory

_URIS = {
    "stockscreen://copilot/guide": "text/markdown",
    "stockscreen://copilot/fields": "application/json",
    "stockscreen://copilot/strategy-profiles": "application/json",
}


def _service() -> MarketCopilotService:
    factory, _engine = create_mcp_test_session_factory()
    return MarketCopilotService(factory, SimpleNamespace(mcp_watchlist_writes_enabled=False))


def _over_stdio(service, request: dict) -> dict:
    out = BytesIO()
    transport = StdioTransport(instream=BytesIO(json.dumps(request).encode() + b"\n"), outstream=out)
    MarketCopilotMcpServer(service, transport=transport).serve_forever()
    (line,) = out.getvalue().decode().splitlines()
    return json.loads(line)


def _over_http(service, request: dict) -> dict:
    app = FastAPI()
    app.state.mcp_server = MarketCopilotMcpServer(service, transport=None)
    app.include_router(mcp_router, prefix="/mcp")

    async def post() -> dict:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/mcp", json=request)
            assert response.status_code == 200
            return response.json()

    return asyncio.run(post())


@pytest.fixture(params=["stdio", "http"])
def rpc(request):
    service = _service()
    send = _over_stdio if request.param == "stdio" else _over_http

    def call(method: str, params=None) -> dict:
        message = {"jsonrpc": "2.0", "id": 7, "method": method}
        if params is not None:
            message["params"] = params
        reply = send(service, message)
        assert reply["id"] == 7
        return reply

    return call


def _result(reply: dict) -> dict:
    assert "error" not in reply, reply
    return reply["result"]


def _error_code(reply: dict) -> int:
    return reply["error"]["code"]


def _read(rpc, uri: str) -> dict:
    (contents,) = _result(rpc("resources/read", {"uri": uri}))["contents"]
    assert contents["uri"] == uri
    assert contents["mimeType"] == _URIS[uri]
    return contents


def _prompt_text(rpc, name: str, arguments=None) -> str:
    params = {"name": name} if arguments is None else {"name": name, "arguments": arguments}
    result = _result(rpc("prompts/get", params))
    (message,) = result["messages"]
    assert message["role"] == "user"
    assert message["content"]["type"] == "text"
    assert result["description"]
    return message["content"]["text"]


# --- initialize -------------------------------------------------------------


def test_initialize_advertises_tools_resources_and_prompts(rpc):
    result = _result(rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}}))

    assert result["capabilities"] == {
        "tools": {"listChanged": False},
        "resources": {"subscribe": False, "listChanged": False},
        "prompts": {"listChanged": False},
    }
    for name in ("stockscreen://copilot/guide", "stockscreen://copilot/fields", "list_presets", "preset", "profile"):
        assert name in result["instructions"]


# --- resources --------------------------------------------------------------


def test_resources_list_names_each_resource_with_its_mime_type(rpc):
    resources = _result(rpc("resources/list"))["resources"]

    assert {resource["uri"]: resource["mimeType"] for resource in resources} == _URIS
    assert all(resource["name"] and resource["description"] for resource in resources)


def test_resource_templates_list_is_empty(rpc):
    assert _result(rpc("resources/templates/list")) == {"resourceTemplates": []}


def test_guide_is_markdown_that_names_every_tool(rpc):
    text = _read(rpc, "stockscreen://copilot/guide")["text"]

    assert text.startswith("# StockScreenClaude Market Copilot")
    for tool in _service().list_tools():
        assert f"`{tool['name']}`" in text, tool["name"]
    for topic in ("last_completed_trading_day", "date_confirmation", "MCP_WATCHLIST_WRITES_ENABLED", "not investment advice"):
        assert topic in text


def test_fields_resource_is_generated_from_the_field_contract(rpc):
    fields = json.loads(_read(rpc, "stockscreen://copilot/fields")["text"])

    assert set(fields["candidate_fields"]) == CANDIDATE_FIELDS
    assert fields["candidate_fields"]["composite_score"] == {
        "value_type": "number",
        "sortable": True,
        "filter_kinds": ["range"],
        "preset_key": "compositeScore",
    }
    assert fields["candidate_fields"]["company_name"] is None
    assert fields["scan_fields"]["minervini_score"]["preset_key"] == "minerviniScore"
    assert fields["scan_fields"]["vcp_detected"]["filter_kinds"] == ["boolean"]
    assert "composite_score" in fields["find_candidates_sort_fields"]
    assert fields["find_setups_sort_fields"][0] == "se_setup_score"
    assert fields["rating_scale"][:4] == ["Strong Buy", "Buy", "Watch", "Pass"]
    assert fields["stages"] == {"1": "Basing", "2": "Advancing", "3": "Topping", "4": "Declining"}
    assert set(fields["envelope"]) == {"summary", "facts", "citations", "freshness", "next_actions"}
    assert all(fields["envelope"].values())


def test_strategy_profiles_resource_lists_each_profile_and_its_guidance(rpc):
    document = json.loads(_read(rpc, "stockscreen://copilot/strategy-profiles")["text"])
    profiles = {profile["profile"]: profile for profile in document["profiles"]}

    assert set(profiles) == {"default", "growth", "momentum", "risk_off"}
    assert document["applied_by_find_candidates"] == [
        "min_score",
        "min_rs_rating",
        "min_eps_growth_qq",
        "min_sales_growth_qq",
    ]
    assert profiles["momentum"]["filter_defaults"]["min_rs_rating"] == 90
    assert profiles["risk_off"]["stock_action"]["defense_sizing_guidance"] == "avoid"
    assert {"digest", "stewardship", "scan_custom_filters"} <= set(profiles["growth"])


def test_unknown_resource_is_not_found(rpc):
    reply = rpc("resources/read", {"uri": "stockscreen://copilot/nope"})

    assert _error_code(reply) == -32002
    assert reply["error"]["message"] == "Resource not found: stockscreen://copilot/nope"


@pytest.mark.parametrize("params", [{}, {"uri": ""}, {"uri": 5}])
def test_resource_read_without_a_uri_string_is_invalid_params(rpc, params):
    assert _error_code(rpc("resources/read", params)) == -32602


# --- prompts ----------------------------------------------------------------


def test_prompts_list_describes_each_prompt_and_its_arguments(rpc):
    prompts = {prompt["name"]: prompt for prompt in _result(rpc("prompts/list"))["prompts"]}

    assert set(prompts) == {"daily_market_brief", "watchlist_audit", "stock_deep_dive", "candidate_hunt"}
    arguments = {
        name: {arg["name"]: arg["required"] for arg in prompt["arguments"]} for name, prompt in prompts.items()
    }
    assert arguments == {
        "daily_market_brief": {"market": False},
        "watchlist_audit": {"watchlist": True, "include_earnings": False},
        "stock_deep_dive": {"symbol": True},
        "candidate_hunt": {"market": False, "preset": False, "profile": False},
    }
    assert all(arg["description"] for prompt in prompts.values() for arg in prompt["arguments"])


def test_daily_market_brief_defaults_to_us_and_skips_us_only_tools_elsewhere(rpc):
    us = _prompt_text(rpc, "daily_market_brief")
    hk = _prompt_text(rpc, "daily_market_brief", {"market": " hk "})

    assert "the US market" in us and "Call breadth_snapshot" in us
    assert "the HK market" in hk and "Skip breadth_snapshot" in hk
    assert "market_calendar_status with market HK" in hk
    assert "group_rankings with market HK" in hk


def test_watchlist_audit_checks_earnings_only_when_asked(rpc):
    plain = _prompt_text(rpc, "watchlist_audit", {"watchlist": "Leaders"})
    with_earnings = _prompt_text(rpc, "watchlist_audit", {"watchlist": "Leaders", "include_earnings": "true"})

    assert '"Leaders"' in plain
    assert "earnings_lookup" not in plain
    assert "earnings_lookup" in with_earnings
    assert "Do not call watchlist_add" in plain


def test_stock_deep_dive_normalizes_the_symbol(rpc):
    text = _prompt_text(rpc, "stock_deep_dive", {"symbol": " nvda "})

    assert text.startswith("Research NVDA")
    assert "explain_symbol with depth full" in text


def test_candidate_hunt_passes_its_arguments_to_find_candidates(rpc):
    default = _prompt_text(rpc, "candidate_hunt")
    explicit = _prompt_text(
        rpc, "candidate_hunt", {"market": "de", "preset": "VCP Setups", "profile": " Momentum "}
    )

    assert 'find_candidates with {"limit": 25}' in default
    assert "market_calendar_status for the returned run's market" in default
    assert (
        'find_candidates with {"limit": 25, "market": "DE", "preset": "VCP Setups", "profile": "momentum"}'
        in explicit
    )
    assert "market_calendar_status with market DE" in explicit


def test_daily_market_brief_null_market_defaults_to_us_and_non_us_notes_theme_scope(rpc):
    defaulted = _prompt_text(rpc, "daily_market_brief", {"market": None})
    hk = _prompt_text(rpc, "daily_market_brief", {"market": "hk"})

    assert "after-close brief for the US market" in defaulted
    assert "None" not in defaulted
    assert "not scoped to one market" in hk


@pytest.mark.parametrize(
    "params",
    [
        {"name": "watchlist_audit"},
        {"name": "watchlist_audit", "arguments": {"watchlist": "   "}},
        {"name": "stock_deep_dive", "arguments": {"symbol": "not a ticker!"}},
        {"name": "daily_market_brief", "arguments": {"market": "XX"}},
        {"name": "candidate_hunt", "arguments": {"profile": "aggressive"}},
        {"name": "watchlist_audit", "arguments": {"watchlist": "Leaders", "include_earnings": "maybe"}},
        {"name": "daily_market_brief", "arguments": {"markets": "US"}},
        {"name": "daily_market_brief", "arguments": ["US"]},
        {"name": "daily_market_brief", "arguments": "US"},
        {"name": "no_such_prompt"},
        {"name": 5},
        {},
    ],
)
def test_bad_prompt_requests_are_invalid_params(rpc, params):
    reply = rpc("prompts/get", params)

    assert _error_code(reply) == -32602
    assert reply["error"]["message"].startswith("Invalid params")

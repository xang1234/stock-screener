"""Integration tests for the stdio and HTTP MCP server transports."""

from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from tests.helpers.mcp_fixture import create_mcp_test_session_factory, seed_market_copilot_data
from tests.helpers.mcp_stdio import read_mcp_message, write_mcp_message

_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "pytest", "version": "1.0"},
    },
}


def _seeded_service(tmp_path, name: str):
    from app.interfaces.mcp.market_copilot import MarketCopilotService

    session_factory, _engine = create_mcp_test_session_factory(f"sqlite:///{tmp_path / name}")
    seed_market_copilot_data(session_factory)
    return MarketCopilotService(
        session_factory,
        SimpleNamespace(mcp_server_name="test-stdio", mcp_watchlist_writes_enabled=False),
    )


def _serve_stdio(service, raw_input: bytes) -> bytes:
    """Run the stdio server over *raw_input* until EOF and return everything it wrote."""
    from app.interfaces.mcp.server import MarketCopilotMcpServer, StdioTransport

    outstream = BytesIO()
    transport = StdioTransport(instream=BytesIO(raw_input), outstream=outstream)
    MarketCopilotMcpServer(service, transport=transport).serve_forever()
    return outstream.getvalue()


def test_ndjson_stdio_session_handshakes_lists_and_calls_tools(tmp_path):
    """A standard MCP client: one JSON message per line, blank lines tolerated."""
    lines = [
        json.dumps(_INITIALIZE),
        "",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        "   ",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "market_overview", "arguments": {}},
            }
        ),
    ]
    output = _serve_stdio(_seeded_service(tmp_path, "ndjson.sqlite3"), "\n".join(lines).encode() + b"\n")

    assert b"Content-Length" not in output
    replies = [json.loads(line) for line in output.decode().splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3]
    assert replies[0]["result"]["protocolVersion"] == "2025-06-18"
    tools = {tool["name"]: tool for tool in replies[1]["result"]["tools"]}
    assert tools["watchlist_add"]["annotations"]["readOnlyHint"] is False
    assert replies[2]["result"]["structuredContent"]["runs"]["selected"]["id"] == 2


def test_ndjson_stdio_reports_bad_lines_and_keeps_serving(tmp_path):
    """Malformed, non-UTF-8, or non-object opening lines stay in NDJSON mode without wedging."""
    raw = (
        b"not json\n"
        + b"\xff\xfe\n"
        + b"[1, 2]\n"
        + b"\xef\xbb\xbf"
        + json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode()
        + b"\n"
    )

    output = _serve_stdio(_seeded_service(tmp_path, "ndjson-bad.sqlite3"), raw)

    assert b"Content-Length" not in output
    replies = [json.loads(line) for line in output.decode().splitlines()]
    assert [reply.get("error", {}).get("code") for reply in replies] == [-32700, -32700, -32600, None]
    assert replies[3] == {"jsonrpc": "2.0", "id": 9, "result": {}}


def test_content_length_stdio_rejects_negative_length_and_keeps_serving(tmp_path):
    """A negative Content-Length header returns a parse error instead of consuming to EOF."""
    instream = BytesIO(b"Content-Length: -1\r\n\r\n")
    instream.seek(0, 2)
    write_mcp_message(instream, {"jsonrpc": "2.0", "id": 10, "method": "ping"})

    output = BytesIO(_serve_stdio(_seeded_service(tmp_path, "framed-neg.sqlite3"), instream.getvalue()))

    error_reply = read_mcp_message(output)
    assert error_reply["error"]["code"] == -32700
    assert read_mcp_message(output) == {"jsonrpc": "2.0", "id": 10, "result": {}}


def test_content_length_stdio_handles_bom_and_rejects_oversized_length(tmp_path):
    """BOM before Content-Length keeps framed mode, and huge lengths return -32700 instead of MemoryError."""
    raw = BytesIO()
    write_mcp_message(raw, {"jsonrpc": "2.0", "id": 11, "method": "ping"})
    bom_payload = b"\xef\xbb\xbf" + raw.getvalue() + b"Content-Length: 99999999999999999\r\n\r\n"

    output = BytesIO(_serve_stdio(_seeded_service(tmp_path, "framed-bom.sqlite3"), bom_payload))

    assert read_mcp_message(output) == {"jsonrpc": "2.0", "id": 11, "result": {}}
    assert read_mcp_message(output)["error"]["code"] == -32700


def test_ndjson_stdio_returns_invalid_params_for_non_object_params(tmp_path):
    raw = (
        json.dumps({"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": [1]}).encode()
        + b"\n"
        + json.dumps({"jsonrpc": "2.0", "id": 13, "method": "initialize", "params": "bad"}).encode()
        + b"\n"
    )

    output = _serve_stdio(_seeded_service(tmp_path, "bad-params.sqlite3"), raw)
    replies = [json.loads(line) for line in output.decode().splitlines()]

    assert [(r["id"], r["error"]["code"]) for r in replies] == [(12, -32602), (13, -32602)]


def test_content_length_stdio_replies_in_content_length_framing(tmp_path):
    """Legacy callers keep their framing: the reply is a Content-Length frame, not a line."""
    instream = BytesIO()
    write_mcp_message(instream, _INITIALIZE)
    write_mcp_message(instream, {"jsonrpc": "2.0", "id": 2, "method": "ping"})

    output = BytesIO(_serve_stdio(_seeded_service(tmp_path, "framed.sqlite3"), instream.getvalue()))

    assert read_mcp_message(output)["id"] == 1
    assert read_mcp_message(output) == {"jsonrpc": "2.0", "id": 2, "result": {}}


def test_mcp_server_lists_tools_and_serves_market_overview(tmp_path):
    database_path = tmp_path / "mcp-server.sqlite3"
    database_url = f"sqlite:///{database_path}"

    session_factory, _engine = create_mcp_test_session_factory(database_url)
    seed_market_copilot_data(session_factory)

    from app.interfaces.mcp.market_copilot import MarketCopilotService
    from app.interfaces.mcp.server import MarketCopilotMcpServer, StdioTransport

    instream = BytesIO()
    outstream = BytesIO()
    transport = StdioTransport(instream=instream, outstream=outstream)
    service = MarketCopilotService(
        session_factory,
        SimpleNamespace(
            mcp_server_name="test-stdio",
            mcp_watchlist_writes_enabled=False,
        ),
    )

    write_mcp_message(
        instream,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "1.0"},
            },
        },
    )
    write_mcp_message(
        instream,
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        },
    )
    write_mcp_message(
        instream,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {},
        },
    )
    write_mcp_message(
        instream,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "market_overview", "arguments": {}},
        },
    )
    instream.seek(0)

    MarketCopilotMcpServer(service, transport=transport).serve_forever()
    outstream.seek(0)

    initialize = read_mcp_message(outstream)
    assert initialize["result"]["capabilities"]["tools"]["listChanged"] is False

    tools_list = read_mcp_message(outstream)
    tool_names = {tool["name"] for tool in tools_list["result"]["tools"]}
    assert "market_overview" in tool_names
    assert "watchlist_add" in tool_names

    tool_call = read_mcp_message(outstream)
    structured = tool_call["result"]["structuredContent"]
    assert "Published feature run 2" in structured["summary"]
    assert structured["runs"]["selected"]["id"] == 2


def _mcp_app(tmp_path, dependencies=()):
    """An isolated app with only the MCP router.

    It avoids app.main's import-time MCP_HTTP_ENABLED gate; ``dependencies``
    mounts the router the way app.main does.
    """
    from fastapi import FastAPI

    from app.interfaces.mcp.http_transport import mcp_router
    from app.interfaces.mcp.server import MarketCopilotMcpServer

    test_app = FastAPI()
    test_app.state.mcp_server = MarketCopilotMcpServer(
        _seeded_service(tmp_path, "mcp-http.sqlite3"), transport=None
    )
    test_app.include_router(mcp_router, prefix="/mcp", dependencies=list(dependencies))
    return test_app


@pytest.mark.asyncio
class TestMcpHttpTransport:
    """Integration tests for the Streamable HTTP MCP transport."""

    @pytest_asyncio.fixture()
    async def client(self, tmp_path):
        """Create an httpx client with an isolated FastAPI app and seeded test data."""
        transport = httpx.ASGITransport(app=_mcp_app(tmp_path))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client

    @pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
    async def test_both_paths_answer_without_a_redirect(self, client, path):
        """Standard MCP clients post to /mcp; Hermes posts to /mcp/."""
        resp = await client.post(path, json={"jsonrpc": "2.0", "id": 4, "method": "ping"})

        assert resp.status_code == 200
        assert "location" not in resp.headers
        assert resp.json() == {"jsonrpc": "2.0", "id": 4, "result": {}}
        assert (await client.get(path)).status_code == 405
        assert (await client.delete(path)).status_code == 200

    async def test_initialize_returns_capabilities(self, client):
        resp = await client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-http", "version": "1.0"},
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["result"]["protocolVersion"] == "2025-03-26"
        assert body["result"]["capabilities"]["tools"]["listChanged"] is False
        assert "name" in body["result"]["serverInfo"]

    async def test_initialize_defaults_to_2025_03_26_for_unknown_protocol(self, client):
        resp = await client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2026-01-01",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-http", "version": "1.0"},
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["result"]["protocolVersion"] == "2025-03-26"

    async def test_tools_list_returns_every_tool(self, client):
        resp = await client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {},
            },
        )
        body = resp.json()
        tool_names = {t["name"] for t in body["result"]["tools"]}
        assert len(tool_names) == 21
        assert "list_presets" in tool_names
        assert "list_watchlists" in tool_names
        assert "group_rankings" in tool_names
        assert "search_stocks" in tool_names
        assert "stock_lookup" in tool_names
        assert "stock_snapshot" in tool_names
        assert "breadth_snapshot" in tool_names
        assert "daily_digest" in tool_names
        assert "market_calendar_status" in tool_names
        assert "earnings_lookup" in tool_names
        assert "find_setups" in tool_names
        assert "rs_line_summary" in tool_names
        assert "options_analytics" in tool_names

    async def test_tool_call_market_overview(self, client):
        resp = await client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "market_overview", "arguments": {}},
            },
        )
        body = resp.json()
        structured = body["result"]["structuredContent"]
        assert "Published feature run 2" in structured["summary"]

    async def test_notification_returns_202(self, client):
        resp = await client.post(
            "/mcp/",
            json={
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
                "params": {},
            },
            headers={"MCP-Protocol-Version": "2025-06-18"},
        )
        assert resp.status_code == 202
        assert resp.headers["mcp-protocol-version"] == "2025-06-18"

    async def test_invalid_json_returns_parse_error(self, client):
        resp = await client.post(
            "/mcp/",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 400
        assert resp.headers["mcp-protocol-version"] == "2025-03-26"
        body = resp.json()
        assert body["error"]["code"] == -32700

    async def test_non_dict_body_returns_invalid_request(self, client):
        resp = await client.post("/mcp/", json=[1, 2, 3])
        assert resp.status_code == 400
        assert resp.headers["mcp-protocol-version"] == "2025-03-26"
        body = resp.json()
        assert body["error"]["code"] == -32600
        assert "not array" in body["error"]["message"]

    async def test_protocol_version_header_is_echoed_and_validated(self, client):
        init_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 14,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-http", "version": "1.0"},
                },
            },
            # Unknown header on initialize must not block body-based negotiation.
            headers={"MCP-Protocol-Version": "2099-01-01"},
        )
        assert init_resp.status_code == 200
        assert init_resp.headers["mcp-protocol-version"] == "2025-11-25"

        ping_resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 15, "method": "ping"},
            headers={"MCP-Protocol-Version": "2025-11-25"},
        )
        assert ping_resp.status_code == 200
        assert ping_resp.headers["mcp-protocol-version"] == "2025-11-25"

        for method in ("post", "get", "delete"):
            kwargs = {"json": {"jsonrpc": "2.0", "id": 16, "method": "ping"}} if method == "post" else {}
            bad_resp = await getattr(client, method)(
                "/mcp",
                headers={"MCP-Protocol-Version": "1999-01-01"},
                **kwargs,
            )
            assert bad_resp.status_code == 400
            assert bad_resp.json()["error"]["code"] == -32600

    async def test_delete_returns_200(self, client):
        resp = await client.delete("/mcp/")
        assert resp.status_code == 200
        assert resp.headers["mcp-protocol-version"] == "2025-03-26"

    async def test_get_returns_405(self, client):
        resp = await client.get("/mcp/")
        assert resp.status_code == 405
        assert resp.headers["mcp-protocol-version"] == "2025-03-26"


_PING = {"jsonrpc": "2.0", "id": 5, "method": "ping"}


@pytest.mark.asyncio
class TestMcpHttpAuth:
    """The router mounted behind require_mcp_auth, as app.main mounts it."""

    @pytest_asyncio.fixture()
    async def client(self, tmp_path, monkeypatch):
        from fastapi import Depends

        from app.services import server_auth

        monkeypatch.setattr(server_auth.settings, "server_auth_enabled", True)
        monkeypatch.setattr(server_auth.settings, "server_auth_password", "mcp-secret")
        monkeypatch.setattr(server_auth.settings, "server_auth_session_secret", "signing-key")
        monkeypatch.setattr(server_auth.settings, "mcp_api_key", None)
        app = _mcp_app(tmp_path, dependencies=[Depends(server_auth.require_mcp_auth)])

        @app.get("/api/v1/protected", dependencies=[Depends(server_auth.require_server_session)])
        def protected():
            return {"ok": True}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            yield client

    @pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
    @pytest.mark.parametrize(
        "headers",
        [{"Authorization": "Bearer mcp-secret"}, {"x-server-auth": "mcp-secret"}],
        ids=["bearer", "x-server-auth"],
    )
    async def test_shared_secret_headers_are_accepted(self, client, path, headers):
        resp = await client.post(path, json=_PING, headers=headers)

        assert resp.status_code == 200
        assert resp.json()["result"] == {}

    @pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": "Bearer wrong-secret"}],
        ids=["missing", "wrong-bearer"],
    )
    async def test_missing_or_wrong_secret_is_rejected(self, client, path, headers):
        resp = await client.post(path, json=_PING, headers=headers)

        assert resp.status_code == 401
        assert "result" not in resp.json()

    @pytest.mark.parametrize("path", ["/mcp", "/mcp/"])
    @pytest.mark.parametrize(
        "headers",
        [{"Authorization": "Bearer scoped-mcp-key"}, {"x-mcp-api-key": "scoped-mcp-key"}],
        ids=["bearer-mcp-key", "x-mcp-api-key"],
    )
    async def test_mcp_api_key_authenticates_mcp_but_not_rest_api(self, client, monkeypatch, path, headers):
        from app.services import server_auth

        monkeypatch.setattr(server_auth.settings, "mcp_api_key", "scoped-mcp-key")

        mcp_resp = await client.post(path, json=_PING, headers=headers)
        api_resp = await client.get("/api/v1/protected", headers=headers)

        assert mcp_resp.status_code == 200
        assert mcp_resp.json()["result"] == {}
        assert api_resp.status_code == 401

    async def test_mcp_api_key_enforces_auth_even_when_server_auth_is_disabled(self, client, monkeypatch):
        from app.services import server_auth

        monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
        monkeypatch.setattr(server_auth.settings, "mcp_api_key", "scoped-mcp-key")

        assert (await client.post("/mcp", json=_PING)).status_code == 401
        assert (await client.post("/mcp", json=_PING, headers={"Authorization": "Bearer wrong"})).status_code == 401
        ok = await client.post("/mcp", json=_PING, headers={"Authorization": "Bearer scoped-mcp-key"})
        assert ok.status_code == 200
        assert ok.json()["result"] == {}

    async def test_mcp_api_key_works_without_server_auth_password_and_503_when_neither_set(self, client, monkeypatch):
        from app.services import server_auth

        monkeypatch.setattr(server_auth.settings, "server_auth_enabled", True)
        monkeypatch.setattr(server_auth.settings, "server_auth_password", "")
        monkeypatch.setattr(server_auth.settings, "mcp_api_key", "scoped-mcp-key")

        assert (await client.post("/mcp", json=_PING)).status_code == 401
        assert (await client.post("/mcp", json=_PING, headers={"x-mcp-api-key": "scoped-mcp-key"})).status_code == 200

        monkeypatch.setattr(server_auth.settings, "mcp_api_key", "")
        assert (await client.post("/mcp", json=_PING)).status_code == 503

    async def test_cross_header_and_non_ascii_secrets_return_401_not_500(self, client, monkeypatch):
        from app.services import server_auth

        monkeypatch.setattr(server_auth.settings, "mcp_api_key", "scoped-mcp-key")

        assert (await client.post("/mcp", json=_PING, headers={"x-server-auth": "scoped-mcp-key"})).status_code == 401
        assert (await client.post("/mcp", json=_PING, headers={"x-mcp-api-key": "mcp-secret"})).status_code == 401
        assert (
            await client.post("/mcp", json=_PING, headers=httpx.Headers([(b"x-mcp-api-key", b"caf\xe9")]))
        ).status_code == 401
        assert (
            await client.post("/mcp", json=_PING, headers=httpx.Headers([(b"x-server-auth", b"caf\xe9")]))
        ).status_code == 401

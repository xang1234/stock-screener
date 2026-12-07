"""The Streamable HTTP app: in process over ASGI, and served by uvicorn to the SDK's own HTTP client."""

import contextlib
import threading
import time

import httpx2
import pytest
import uvicorn
from mcp import Client

from stockscreen_mcp import __version__, cli, server

pytestmark = [pytest.mark.anyio, pytest.mark.usefixtures("use_fake_data")]

# Raw requests speak a protocol version deployed clients use; the newest one adds a per-request envelope,
# which the SDK client in the last test sends.
PROTOCOL = "2025-06-18"
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INITIALIZE = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}},
}


@contextlib.asynccontextmanager
async def asgi_client(app, host="127.0.0.1:8000"):
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url=f"http://{host}") as client:
            yield client


async def rpc(client, method, params=None, request_id=2, **headers):
    body = {"jsonrpc": "2.0", "id": request_id, "method": method, **({"params": params} if params else {})}
    response = await client.post("/mcp", json=body, headers={**HEADERS, "MCP-Protocol-Version": PROTOCOL, **headers})
    assert response.status_code == 200, response.text
    return response.json()


async def test_health_answers_without_reading_the_publish(fake_publish):
    async with asgi_client(server.create_http_app()) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "server": "stockscreen", "version": __version__}
    assert fake_publish.calls == []


async def test_each_post_is_answered_as_json_without_a_session():
    async with asgi_client(server.create_http_app()) as client:
        initialized = await client.post("/mcp", json=INITIALIZE, headers=HEADERS)
        # Stateless: a call needs no initialize or session id before it.
        tools = await rpc(client, "tools/list")
        called = await rpc(client, "tools/call", {"name": "run_screen", "arguments": {"screen": "minervini"}})

    assert initialized.headers["content-type"].startswith("application/json")
    assert "mcp-session-id" not in initialized.headers
    assert initialized.json()["result"]["serverInfo"]["title"] == "Stock Screener"
    assert len(tools["result"]["tools"]) == 12
    assert [row["symbol"] for row in called["result"]["structuredContent"]["rows"]] == ["AAA", "BBB"]


async def test_sse_responses_can_be_chosen():
    async with asgi_client(server.create_http_app(json_response=False)) as client:
        response = await client.post("/mcp", json=INITIALIZE, headers=HEADERS)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"serverInfo"' in response.text


@pytest.mark.parametrize(
    ("bind", "host", "status"),
    [
        ("127.0.0.1", "127.0.0.1:8000", 200),
        ("127.0.0.1", "localhost:8000", 200),
        ("127.0.0.1", "stocks.example.com", 421),  # DNS rebinding: a local server refuses other names
        ("0.0.0.0", "stocks.example.com", 200),  # behind a proxy the public name arrives as Host
    ],
)
async def test_a_loopback_bind_refuses_other_host_names(bind, host, status):
    async with asgi_client(server.create_http_app(host=bind), host=host) as client:
        response = await client.post("/mcp", json=INITIALIZE, headers=HEADERS)

    assert response.status_code == status


async def test_serve_passes_its_options_to_uvicorn_and_allowed_hosts_restrict_host_names(monkeypatch):
    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: served.update(app=app, **options))

    assert cli.main([
        "serve", "--host", "0.0.0.0", "--port", "9000", "--path", "/rpc",
        "--allowed-host", "stocks.example.com", "--allowed-host", "localhost:*",
    ]) == 0

    assert (served["host"], served["port"]) == ("0.0.0.0", 9000)
    async with asgi_client(served["app"]) as client:
        statuses = {
            host: (await client.post(f"http://{host}/rpc", json=INITIALIZE, headers=HEADERS)).status_code
            for host in ("stocks.example.com", "localhost:9000", "evil.example.com")
        }
        origins = {
            origin: (await client.post(
                "http://stocks.example.com/rpc", json=INITIALIZE, headers={**HEADERS, "Origin": origin},
            )).status_code
            for origin in ("https://stocks.example.com", "https://evil.example.com")
        }
    assert statuses == {"stocks.example.com": 200, "localhost:9000": 200, "evil.example.com": 421}
    assert origins == {"https://stocks.example.com": 200, "https://evil.example.com": 403}


async def test_health_stays_reachable_from_loopback_when_allowed_host_restricts_mcp(monkeypatch):
    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: served.update(app=app, **options))

    assert cli.main(["serve", "--host", "0.0.0.0", "--allowed-host", "stocks.example.com"]) == 0

    async with asgi_client(served["app"], host="127.0.0.1:8000") as client:
        health = await client.get("/health")
        mcp_local = await client.post("/mcp", json=INITIALIZE, headers=HEADERS)
    assert health.status_code == 200
    assert mcp_local.status_code == 421


async def test_serve_sse_response_flag_streams_events(monkeypatch):
    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: served.update(app=app, **options))

    assert cli.main(["serve", "--sse-response"]) == 0

    async with asgi_client(served["app"]) as client:
        response = await client.post("/mcp", json=INITIALIZE, headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"serverInfo"' in response.text


@pytest.fixture
def live_server():
    config = uvicorn.Config(server.create_http_app(), host="127.0.0.1", port=0, log_level="warning")
    running = uvicorn.Server(config)
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not running.started:
        assert thread.is_alive() and time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.02)
    port = running.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    running.should_exit = True
    thread.join(timeout=30)


async def test_the_sdk_client_works_against_a_running_server(live_server):
    async with Client(f"{live_server}/mcp") as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        result = await client.call_tool("search_stocks", {"query": "aaa", "market": "US"})

    assert {"run_screen", "search_stocks", "compare_stocks"} <= tools
    assert not result.is_error, result.content
    assert [m["symbol"] for m in result.structured_content["matches"]] == ["AAA"]

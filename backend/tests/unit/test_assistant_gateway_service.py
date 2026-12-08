from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio

from app.models.chatbot import Conversation, Message
from app.services.assistant_gateway_service import AssistantGatewayService
from tests.helpers.mcp_fixture import create_mcp_test_session_factory, seed_market_copilot_data


@pytest.fixture()
def session_factory():
    factory, engine = create_mcp_test_session_factory()
    Conversation.__table__.create(bind=engine)
    Message.__table__.create(bind=engine)
    seed_market_copilot_data(factory)
    return factory


@pytest.fixture()
def assistant_settings():
    return SimpleNamespace(
        hermes_api_base="http://hermes.test/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )


@pytest.mark.asyncio
async def test_health_reports_available(session_factory, assistant_settings):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    payload = await service.health()

    assert payload["available"] is True
    assert payload["status"] == "healthy"


@pytest.mark.asyncio
async def test_health_falls_back_to_localhost_for_local_runs(session_factory, monkeypatch):
    requested_hosts: list[str] = []
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requested_hosts.append(request.url.host or "")
        if request.url.host == "hermes":
            raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)
        return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(service, "_is_running_in_container", lambda: False)

    payload = await service.health()

    assert payload["available"] is True
    assert requested_hosts == ["hermes", "127.0.0.1"]


@pytest.mark.asyncio
async def test_health_returns_actionable_hint_for_docker_only_hostname(session_factory, monkeypatch):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(service, "_is_running_in_container", lambda: False)

    payload = await service.health()

    assert payload["available"] is False
    assert "only resolves inside Docker Compose" in payload["detail"]
    assert "HERMES_API_BASE=http://127.0.0.1:8642/v1" in payload["detail"]
    assert "bash scripts/run_local_hermes_gateway.sh" in payload["detail"]


@pytest.mark.asyncio
async def test_health_returns_docker_helper_hint_for_container_runs(session_factory, monkeypatch):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(service, "_is_running_in_container", lambda: True)

    payload = await service.health()

    assert payload["available"] is False
    assert "bash scripts/start_docker_assistant_stack.sh .env.docker" in payload["detail"]


@pytest.mark.asyncio
async def test_health_returns_actionable_hint_for_localhost_connection_refused(session_factory):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://127.0.0.1:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    payload = await service.health()

    assert payload["available"] is False
    assert "No Hermes API server is listening on 127.0.0.1:8642" in payload["detail"]
    assert "bash scripts/run_local_hermes_gateway.sh" in payload["detail"]


@pytest.mark.asyncio
async def test_health_prefers_timeout_over_earlier_network_error(session_factory, monkeypatch):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)
        raise httpx.TimeoutException("timed out")

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(service, "_is_running_in_container", lambda: False)

    payload = await service.health()

    assert payload["status"] == "timeout"
    assert payload["detail"] == "Hermes health check timed out."


@pytest.mark.asyncio
async def test_health_caps_probe_timeout_for_readiness_checks(session_factory, monkeypatch):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes.test/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=120,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )
    requested_timeouts: list[float | int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    def fake_open_client(*, timeout_seconds):
        requested_timeouts.append(timeout_seconds)
        return httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=timeout_seconds,
        )

    monkeypatch.setattr(service, "_open_client", fake_open_client)

    payload = await service.health()

    assert payload["status"] == "healthy"
    assert requested_timeouts == [5]


def test_hermes_list_watchlists_call_runs_the_copilot_tool(session_factory, assistant_settings):
    service = AssistantGatewayService(app_settings=assistant_settings, session_factory=session_factory)

    _, _, tool_messages, results, _ = service._execute_tool_calls(
        [{"id": "call_1", "name": "mcp_stockscreen_market_list_watchlists", "arguments": {}}]
    )

    assert results[0]["tool"] == "list_watchlists"
    assert [row["name"] for row in results[0]["result"]["watchlists"]] == ["Leaders", "Breakouts"]
    assert tool_messages[0]["tool_call_id"] == "call_1"


def test_hermes_list_presets_call_runs_the_copilot_tool(session_factory, assistant_settings):
    service = AssistantGatewayService(app_settings=assistant_settings, session_factory=session_factory)

    _, _, tool_messages, results, _ = service._execute_tool_calls(
        [{"id": "call_2", "name": "mcp_stockscreen_market_list_presets", "arguments": {}}]
    )

    assert results[0]["tool"] == "list_presets"
    assert results[0]["result"]["filter_presets"] == []
    assert {row["profile"] for row in results[0]["result"]["strategy_profiles"]} == {
        "default",
        "growth",
        "momentum",
        "risk_off",
    }
    assert tool_messages[0]["tool_call_id"] == "call_2"


@pytest.mark.parametrize(
    "tool,arguments,check",
    [
        ("search_stocks", {"query": "nvidia"}, lambda result: [row["symbol"] for row in result["matches"]] == ["NVDA"]),
        ("find_setups", {"limit": 2}, lambda result: [row["symbol"] for row in result["setups"]] == ["NVDA", "PANW"]),
        # The fixture caches no prices, so the summary is unavailable rather than fetched.
        ("rs_line_summary", {"symbol": "NVDA"}, lambda result: result["available"] is False),
        # The fixture has no options tables, so the read fails closed.
        ("options_analytics", {}, lambda result: result["error"]["code"] == "options_analytics_unavailable"),
    ],
)
def test_hermes_routes_each_db_tool_to_the_copilot(session_factory, assistant_settings, tool, arguments, check):
    service = AssistantGatewayService(app_settings=assistant_settings, session_factory=session_factory)

    _, _, tool_messages, results, _ = service._execute_tool_calls(
        [{"id": "call_db", "name": f"mcp_stockscreen_market_{tool}", "arguments": arguments}]
    )

    assert results[0]["tool"] == tool
    assert check(results[0]["result"])
    assert tool_messages[0]["tool_call_id"] == "call_db"


def test_preview_watchlist_add_classifies_symbols(session_factory, assistant_settings):
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
    )

    with session_factory() as db:
        preview = service.preview_watchlist_add(
            db,
            watchlist="Leaders",
            symbols=["MSFT", "NVDA", "ZZZZ"],
            reason="Promote leadership names",
        )

    assert preview["watchlist"]["name"] == "Leaders"
    assert preview["addable_symbols"] == ["MSFT"]
    assert preview["existing_symbols"] == ["NVDA"]
    assert preview["invalid_symbols"] == ["ZZZZ"]


def test_get_conversation_orders_tied_timestamps_by_id(session_factory, assistant_settings):
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
    )

    with session_factory() as db:
        conversation = service.create_conversation(db, "Ordering check")
        created_at = datetime(2026, 4, 9, tzinfo=UTC)
        db.add_all(
            [
                Message(
                    conversation_id=conversation.conversation_id,
                    role="assistant",
                    content="second",
                    created_at=created_at,
                ),
                Message(
                    conversation_id=conversation.conversation_id,
                    role="user",
                    content="first",
                    created_at=created_at,
                ),
            ]
        )
        db.commit()

        loaded = service.get_conversation(db, conversation.conversation_id)

    assert loaded is not None
    assert [message.id for message in loaded.messages] == sorted(message.id for message in loaded.messages)


def test_normalize_stream_chunk_keeps_explicit_custom_tool_index_zero(session_factory, assistant_settings):
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
    )
    tool_calls = {
        0: {
            "index": 0,
            "name": "stock_snapshot",
            "arguments_parts": [],
        }
    }

    service._normalize_stream_chunk(
        {
            "type": "tool_call",
            "index": 0,
            "tool": "stock_snapshot",
            "params": {"symbol": "NVDA"},
        },
        tool_calls,
    )

    assert set(tool_calls) == {0}
    assert tool_calls[0]["arguments"] == {"symbol": "NVDA"}


@pytest.mark.asyncio
async def test_stream_message_persists_transcript_and_tool_results(session_factory, assistant_settings):
    stream_responses = [
        b"""data: {\"choices\": [{\"delta\": {\"tool_calls\": [{\"index\": 0, \"id\": \"call_1\", \"function\": {\"name\": \"mcp_stockscreen_market_stock_snapshot\", \"arguments\": \"{\\\"symbol\\\":\\\"NVDA\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n""",
        b"""data: {\"choices\": [{\"delta\": {\"content\": \"Use [1] for the internal snapshot. See [Reuters](https://example.com) for broader context.\"}}]}\n\ndata: [DONE]\n\n""",
    ]
    request_payloads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        payload = request.content.decode("utf-8")
        request_payloads.append(payload)
        assert "StockScreenClaude Assistant" in payload
        assert "\"role\":\"user\"" in payload
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=stream_responses[len(request_payloads) - 1],
        )

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    with session_factory() as db:
        conversation = service.create_conversation(db, "NVDA review")
        chunks = [
            chunk
            async for chunk in service.stream_message(
                db,
                conversation_id=conversation.conversation_id,
                content="Review NVDA using internal data first.",
            )
        ]

    assert any(chunk["type"] == "tool_result" for chunk in chunks)
    assert any(chunk["type"] == "content" for chunk in chunks)
    done_chunk = next(chunk for chunk in chunks if chunk["type"] == "done")
    assert done_chunk["message"]["role"] == "assistant"
    assert done_chunk["message"]["content"] == "Use [1] for the internal snapshot. See [Reuters](https://example.com) for broader context."
    assert done_chunk["tool_calls"][0]["tool"] == "stock_snapshot"
    assert done_chunk["references"][0]["reference_number"] == 1
    assert done_chunk["references"][0]["url"] == "/stocks/NVDA"
    assert any(reference["url"] == "https://example.com" and reference["reference_number"] is None for reference in done_chunk["references"])
    assert len(request_payloads) == 2
    assert "\"role\":\"tool\"" in request_payloads[1]
    assert "\"tool_call_id\":\"call_1\"" in request_payloads[1]

    with session_factory() as db:
        persisted_messages = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.conversation_id)
            .order_by(Message.id.asc())
            .all()
        )
        assert [message.role for message in persisted_messages] == ["user", "assistant"]
        assert persisted_messages[1].agent_type == "hermes"
        assert persisted_messages[1].tool_calls[0]["tool"] == "stock_snapshot"
        assert persisted_messages[1].content.startswith("Use [1] for the internal snapshot.")


@pytest.mark.asyncio
async def test_stream_message_preserves_partial_content_when_tool_round_trips_hit_limit(session_factory, assistant_settings):
    stream_responses = [
        b"""data: {\"choices\": [{\"delta\": {\"content\": \"Round one. \", \"tool_calls\": [{\"index\": 0, \"id\": \"call_1\", \"function\": {\"name\": \"mcp_stockscreen_market_stock_snapshot\", \"arguments\": \"{\\\"symbol\\\":\\\"NVDA\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n""",
        b"""data: {\"choices\": [{\"delta\": {\"content\": \"Round two. \", \"tool_calls\": [{\"index\": 0, \"id\": \"call_2\", \"function\": {\"name\": \"mcp_stockscreen_market_stock_snapshot\", \"arguments\": \"{\\\"symbol\\\":\\\"MSFT\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n""",
        b"""data: {\"choices\": [{\"delta\": {\"content\": \"Round three partial. \", \"tool_calls\": [{\"index\": 0, \"id\": \"call_3\", \"function\": {\"name\": \"mcp_stockscreen_market_stock_snapshot\", \"arguments\": \"{\\\"symbol\\\":\\\"AVGO\\\"}\"}}]}}]}\n\ndata: [DONE]\n\n""",
    ]
    request_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        response = httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=stream_responses[request_count],
        )
        request_count += 1
        return response

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    with session_factory() as db:
        conversation = service.create_conversation(db, "Round trip limit")
        chunks = [
            chunk
            async for chunk in service.stream_message(
                db,
                conversation_id=conversation.conversation_id,
                content="Keep calling tools until the limit is hit.",
            )
        ]

    done_chunk = next(chunk for chunk in chunks if chunk["type"] == "done")
    assert done_chunk["message"]["content"] == "Round three partial."
    assert request_count == 3


@pytest.mark.asyncio
async def test_stream_message_uses_localhost_fallback_for_local_runs(session_factory, monkeypatch):
    assistant_settings = SimpleNamespace(
        hermes_api_base="http://hermes:8642/v1",
        hermes_api_key="test-key",
        hermes_model="hermes-agent",
        hermes_request_timeout_seconds=30,
        mcp_watchlist_writes_enabled=False,
        mcp_server_name="stockscreen-market-copilot",
    )
    request_hosts: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_hosts.append((request.method, request.url.host or ""))
        if request.url.host == "hermes":
            raise httpx.ConnectError("[Errno -2] Name or service not known", request=request)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"""data: {\"choices\": [{\"delta\": {\"content\": \"Fallback worked.\"}}]}\n\ndata: [DONE]\n\n""",
        )

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(service, "_is_running_in_container", lambda: False)

    with session_factory() as db:
        conversation = service.create_conversation(db, "Fallback")
        chunks = [
            chunk
            async for chunk in service.stream_message(
                db,
                conversation_id=conversation.conversation_id,
                content="Ping the assistant.",
            )
        ]

    done_chunk = next(chunk for chunk in chunks if chunk["type"] == "done")
    assert done_chunk["message"]["content"] == "Fallback worked."
    assert request_hosts == [
        ("GET", "hermes"),
        ("GET", "127.0.0.1"),
        ("POST", "127.0.0.1"),
    ]

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest

from app.models.chatbot import Conversation, Message
from app.services.assistant_gateway_service import (
    AssistantGatewayError,
    AssistantGatewayService,
    AssistantUpstreamUnavailableError,
)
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


_AUTH_ERROR = {
    "status": "auth_error",
    "available": False,
    "popup_enabled": False,
    "detail": "Hermes rejected the configured API key.",
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (200, {"status": "healthy", "available": True, "popup_enabled": True, "detail": None}),
        (401, _AUTH_ERROR),
        (403, _AUTH_ERROR),
        (502, {"status": "error", "available": False, "popup_enabled": False, "detail": "Hermes returned HTTP 502."}),
    ],
)
async def test_health_payload_for_upstream_status(session_factory, assistant_settings, status_code, expected):
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(status_code))
        ),
    )

    assert await service.health() == {**expected, "streaming": True, "model": "hermes-agent"}


@pytest.mark.asyncio
async def test_health_reports_misconfigured_without_api_base(session_factory, assistant_settings):
    assistant_settings.hermes_api_base = "  "
    service = AssistantGatewayService(app_settings=assistant_settings, session_factory=session_factory)

    assert await service.health() == {
        "status": "misconfigured",
        "available": False,
        "streaming": True,
        "popup_enabled": False,
        "model": "hermes-agent",
        "detail": "HERMES_API_BASE is not configured.",
    }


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


def _hermes_client(handler):
    return lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _sse(*frames: str) -> bytes:
    return "".join(f"{frame}\n\n" for frame in frames).encode()


def _content_frame(text: str) -> str:
    return "data: " + json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]})


def _persisted_messages(session_factory, conversation_id: str) -> list[Message]:
    with session_factory() as db:
        return (
            db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
            .all()
        )


@pytest.mark.asyncio
async def test_stream_message_yields_content_before_hermes_finishes(session_factory, assistant_settings):
    hermes_may_finish = asyncio.Event()

    async def hermes_body():
        yield _sse(_content_frame("Breadth "))
        await hermes_may_finish.wait()
        yield _sse(_content_frame("is improving."), "data: [DONE]")

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=_hermes_client(lambda request: httpx.Response(200, content=hermes_body())),
    )
    with session_factory() as db:
        conversation_id = service.create_conversation(db, "Breadth").conversation_id

    stream = service.stream_message(conversation_id=conversation_id, content="How is breadth?")
    first = await asyncio.wait_for(anext(stream), timeout=5)
    assert first == {"type": "content", "content": "Breadth "}

    hermes_may_finish.set()
    rest = [chunk async for chunk in stream]

    assert rest[0] == {"type": "content", "content": "is improving."}
    assert rest[-1]["type"] == "done"
    assert rest[-1]["message"]["content"] == "Breadth is improving."
    persisted = _persisted_messages(session_factory, conversation_id)
    assert [(row.role, row.content) for row in persisted] == [
        ("user", "How is breadth?"),
        ("assistant", "Breadth is improving."),
    ]


@pytest.mark.parametrize(
    "tool_frames,live_event,summary",
    [
        pytest.param(
            [
                "event: hermes.tool.progress\ndata: "
                + json.dumps({"tool": "mcp_stockscreen_market_stock_snapshot", "emoji": "\U0001f527",
                              "label": "NVDA", "toolCallId": "call_1", "status": "running"}),
                ": keepalive",
                "event: hermes.tool.progress\ndata: "
                + json.dumps({"tool": "mcp_stockscreen_market_stock_snapshot", "toolCallId": "call_1",
                              "status": "completed"}),
            ],
            {"type": "tool_call", "tool": "mcp_stockscreen_market_stock_snapshot", "status": "running",
             "params": {"detail": "NVDA"}},
            {"tool": "mcp_stockscreen_market_stock_snapshot", "status": "completed", "args": {"detail": "NVDA"}},
            id="hermes-tool-progress",
        ),
        pytest.param(
            [
                "data: " + json.dumps({"type": "tool_call", "tool": "stock_snapshot", "id": "c1",
                                       "params": {"symbol": "NVDA"}}),
                "data: " + json.dumps({"type": "tool_result", "tool": "stock_snapshot", "id": "c1",
                                       "status": "success"}),
            ],
            {"type": "tool_call", "tool": "stock_snapshot", "status": "running", "params": {"symbol": "NVDA"}},
            {"tool": "stock_snapshot", "status": "success", "args": {"symbol": "NVDA"}},
            id="direct-gateway-chunks",
        ),
    ],
)
@pytest.mark.asyncio
async def test_stream_message_reports_tool_activity_once_and_persists_it(
    session_factory, assistant_settings, tool_frames, live_event, summary
):
    body = _sse(
        "data: " + json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}),
        *tool_frames,
        _content_frame("NVDA holds its 50-day. See [Reuters](https://example.com)."),
        "data: [DONE]",
    )
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=_hermes_client(lambda request: httpx.Response(200, content=body)),
    )
    with session_factory() as db:
        conversation_id = service.create_conversation(db, "NVDA review").conversation_id

    chunks = [
        chunk
        async for chunk in service.stream_message(conversation_id=conversation_id, content="Review NVDA.")
    ]

    assert [chunk["type"] for chunk in chunks] == ["tool_call", "content", "done"]
    assert chunks[0] == live_event
    done = chunks[-1]
    assert done["tool_calls"] == [summary]
    assert done["message"]["content"] == "NVDA holds its 50-day. See [Reuters](https://example.com)."
    assert [ref["url"] for ref in done["references"]] == ["https://example.com"]

    assistant_row = _persisted_messages(session_factory, conversation_id)[-1]
    assert assistant_row.role == "assistant"
    assert assistant_row.agent_type == "hermes"
    assert assistant_row.tool_calls == [summary]
    assert assistant_row.content == "NVDA holds its 50-day. See [Reuters](https://example.com)."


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
        conversation_id = service.create_conversation(db, "Fallback").conversation_id
    chunks = [
        chunk
        async for chunk in service.stream_message(conversation_id=conversation_id, content="Ping the assistant.")
    ]

    done_chunk = next(chunk for chunk in chunks if chunk["type"] == "done")
    assert done_chunk["message"]["content"] == "Fallback worked."
    assert request_hosts == [
        ("GET", "hermes"),
        ("GET", "127.0.0.1"),
        ("POST", "127.0.0.1"),
    ]


@pytest.mark.parametrize(
    "error_frame,expected_message",
    [
        pytest.param(
            "data: " + json.dumps({"error": {"message": "Invalid provider key"}}),
            "Invalid provider key",
            id="error-object",
        ),
        pytest.param(
            "data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "error"}]}),
            "Hermes failed while generating a response.",
            id="finish-reason-error",
        ),
    ],
)
@pytest.mark.asyncio
async def test_stream_message_surfaces_upstream_stream_error_frames(
    session_factory, assistant_settings, error_frame, expected_message
):
    body = _sse(error_frame, "data: [DONE]")
    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=_hermes_client(lambda request: httpx.Response(200, content=body)),
    )
    with session_factory() as db:
        conversation_id = service.create_conversation(db, "Error frame").conversation_id

    with pytest.raises(AssistantGatewayError, match=expected_message):
        async for _ in service.stream_message(conversation_id=conversation_id, content="Hello"):
            pass

    persisted = _persisted_messages(session_factory, conversation_id)
    assert [row.role for row in persisted] == ["user"]


@pytest.mark.asyncio
async def test_stream_message_maps_mid_stream_disconnect_to_upstream_unavailable(
    session_factory, assistant_settings
):
    async def broken_body():
        yield _sse(_content_frame("Partial "))
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    service = AssistantGatewayService(
        app_settings=assistant_settings,
        session_factory=session_factory,
        client_factory=_hermes_client(lambda request: httpx.Response(200, content=broken_body())),
    )
    with session_factory() as db:
        conversation_id = service.create_conversation(db, "Disconnect").conversation_id

    received: list[dict] = []
    with pytest.raises(AssistantUpstreamUnavailableError):
        async for chunk in service.stream_message(conversation_id=conversation_id, content="Hello"):
            received.append(chunk)

    assert received == [{"type": "content", "content": "Partial "}]

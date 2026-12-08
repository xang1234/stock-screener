from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event

from app.api.v1 import assistant as assistant_api
from app.models.chatbot import Conversation, Message
from app.services.assistant_gateway_service import AssistantGatewayService
from tests.helpers.mcp_fixture import create_mcp_test_session_factory, seed_market_copilot_data


@pytest_asyncio.fixture()
async def client():
    session_factory, engine = create_mcp_test_session_factory()
    Conversation.__table__.create(bind=engine)
    Message.__table__.create(bind=engine)
    seed_market_copilot_data(session_factory)

    stream_bytes = b"""data: {\"choices\": [{\"delta\": {\"content\": \"Breadth still looks constructive.\"}}]}\n\ndata: [DONE]\n\n"""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "hermes-agent"}]})
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=stream_bytes,
        )

    gateway = AssistantGatewayService(
        app_settings=SimpleNamespace(
            hermes_api_base="http://hermes.test/v1",
            hermes_api_key="test-key",
            hermes_model="hermes-agent",
            hermes_request_timeout_seconds=30,
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    test_app = FastAPI()
    test_app.include_router(assistant_api.router, prefix="/api/v1/assistant")
    test_app.dependency_overrides[assistant_api.get_db] = override_get_db
    test_app.dependency_overrides[assistant_api._get_assistant_gateway_service] = lambda: gateway

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client

    engine.dispose()


@pytest.mark.asyncio
async def test_assistant_conversation_crud_and_stream(client):
    create_response = await client.post("/api/v1/assistant/conversations", json={"title": "Breadth review"})
    assert create_response.status_code == 200
    conversation = create_response.json()

    list_response = await client.get("/api/v1/assistant/conversations")
    assert list_response.status_code == 200
    assert list_response.json()["total"] == 1

    stream_response = await client.post(
        f"/api/v1/assistant/conversations/{conversation['conversation_id']}/messages",
        json={"content": "How does breadth look?"},
    )
    assert stream_response.status_code == 200
    assert '"type": "done"' in stream_response.text

    detail_response = await client.get(f"/api/v1/assistant/conversations/{conversation['conversation_id']}")
    assert detail_response.status_code == 200
    assert detail_response.json()["message_count"] == 2


@pytest.mark.asyncio
async def test_assistant_watchlist_preview_endpoint(client):
    response = await client.post(
        "/api/v1/assistant/watchlist-add-preview",
        json={"watchlist": "Leaders", "symbols": ["MSFT", "NVDA", "ZZZZ"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["addable_symbols"] == ["MSFT"]
    assert body["existing_symbols"] == ["NVDA"]
    assert body["invalid_symbols"] == ["ZZZZ"]


@pytest.mark.asyncio
async def test_send_message_returns_http_404_for_inactive_conversation():
    session_factory, engine = create_mcp_test_session_factory()
    Conversation.__table__.create(bind=engine)
    Message.__table__.create(bind=engine)
    seed_market_copilot_data(session_factory)

    gateway = AssistantGatewayService(
        app_settings=SimpleNamespace(
            hermes_api_base="http://hermes.test/v1",
            hermes_api_key="test-key",
            hermes_model="hermes-agent",
            hermes_request_timeout_seconds=30,
            mcp_watchlist_writes_enabled=False,
            mcp_server_name="stockscreen-market-copilot",
        ),
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200))),
    )

    with session_factory() as db:
        conversation = gateway.create_conversation(db, "Inactive")
        conversation.is_active = False
        db.commit()
        inactive_conversation_id = conversation.conversation_id

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    test_app = FastAPI()
    test_app.include_router(assistant_api.router, prefix="/api/v1/assistant")
    test_app.dependency_overrides[assistant_api.get_db] = override_get_db
    test_app.dependency_overrides[assistant_api._get_assistant_gateway_service] = lambda: gateway

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        response = await async_client.post(
            f"/api/v1/assistant/conversations/{inactive_conversation_id}/messages",
            json={"content": "Hello"},
        )

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversation not found"}
    engine.dispose()


@pytest_asyncio.fixture()
async def guarded_request_session():
    """App whose request-scoped session records its SQL and fails any query once get_db closed it."""
    session_factory, engine = create_mcp_test_session_factory()
    Conversation.__table__.create(bind=engine)
    Message.__table__.create(bind=engine)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"""data: {\"choices\": [{\"delta\": {\"content\": \"Breadth still looks constructive.\"}}]}\n\ndata: [DONE]\n\n""",
        )

    gateway = AssistantGatewayService(
        app_settings=SimpleNamespace(
            hermes_api_base="http://hermes.test/v1",
            hermes_api_key="test-key",
            hermes_model="hermes-agent",
            hermes_request_timeout_seconds=30,
        ),
        session_factory=session_factory,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with session_factory() as db:
        conversation = gateway.create_conversation(db, "Breadth review")
        conversation_id = conversation.conversation_id
        db.add_all(
            Message(conversation_id=conversation_id, role="user", content=f"earlier {index}") for index in range(3)
        )
        db.commit()

    request_sql: list[str] = []

    def override_get_db():
        db = session_factory()
        closed = False

        @event.listens_for(db, "do_orm_execute")
        def _record(state):
            assert not closed, "request-scoped session used after get_db closed it"
            request_sql.append(str(state.statement))

        try:
            yield db
        finally:
            db.close()
            closed = True

    test_app = FastAPI()
    test_app.include_router(assistant_api.router, prefix="/api/v1/assistant")
    test_app.dependency_overrides[assistant_api.get_db] = override_get_db
    test_app.dependency_overrides[assistant_api._get_assistant_gateway_service] = lambda: gateway

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield SimpleNamespace(
            client=async_client,
            conversation_id=conversation_id,
            request_sql=request_sql,
            session_factory=session_factory,
        )

    engine.dispose()


@pytest.mark.asyncio
async def test_send_message_streams_without_the_closed_request_session(guarded_request_session):
    ctx = guarded_request_session

    response = await ctx.client.post(
        f"/api/v1/assistant/conversations/{ctx.conversation_id}/messages",
        json={"content": "How does breadth look?"},
    )

    assert response.status_code == 200
    assert '"type": "done"' in response.text
    with ctx.session_factory() as db:
        conversation = db.query(Conversation).filter(Conversation.conversation_id == ctx.conversation_id).one()
        assistant_rows = db.query(Message).filter(Message.role == "assistant").all()
    assert conversation.message_count == 2
    assert [row.content for row in assistant_rows] == ["Breadth still looks constructive."]


@pytest.mark.asyncio
async def test_send_message_existence_check_does_not_load_the_transcript(guarded_request_session):
    ctx = guarded_request_session

    response = await ctx.client.post(
        f"/api/v1/assistant/conversations/{ctx.conversation_id}/messages",
        json={"content": "How does breadth look?"},
    )

    assert response.status_code == 200
    assert ctx.request_sql
    assert not any("chatbot_messages" in sql for sql in ctx.request_sql)

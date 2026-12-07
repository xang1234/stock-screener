"""Streamable HTTP transport for the MCP server (spec 2025-03-26).

Mounts as a FastAPI router at ``/mcp`` and delegates JSON-RPC dispatch to the
same ``MarketCopilotMcpServer`` that powers the stdio transport.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.config import settings
from app.database import SessionLocal
from app.wiring.bootstrap import SessionFactory

from .market_copilot import MarketCopilotService
from .server import (
    DEFAULT_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    MarketCopilotMcpServer,
)

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION_HEADER = "MCP-Protocol-Version"

mcp_router = APIRouter(tags=["mcp"])


def _validate_protocol_version(request: Request) -> tuple[str | None, JSONResponse | None]:
    raw = request.headers.get(MCP_PROTOCOL_VERSION_HEADER)
    if raw is None or not raw.strip():
        return None, None
    version = raw.strip()
    if version not in SUPPORTED_PROTOCOL_VERSIONS:
        return None, JSONResponse(
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": (
                        f"Unsupported {MCP_PROTOCOL_VERSION_HEADER}: {version}. "
                        f"Supported versions: {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}"
                    ),
                },
            },
            status_code=400,
            media_type="application/json",
            headers={MCP_PROTOCOL_VERSION_HEADER: DEFAULT_PROTOCOL_VERSION},
        )
    return version, None


def create_mcp_http_server(
    *,
    session_factory: SessionFactory = SessionLocal,
    runtime_settings: Any = settings,
) -> MarketCopilotMcpServer:
    """Build the process-scoped MCP HTTP server."""
    service = MarketCopilotService(session_factory, runtime_settings)
    return MarketCopilotMcpServer(service, transport=None)


def _get_server_from_app_state(request: Request) -> MarketCopilotMcpServer:
    server = getattr(request.app.state, "mcp_server", None)
    if server is None:
        raise RuntimeError("MCP HTTP server is not initialized on app.state.mcp_server")
    return server


# Each route is served at both ``/mcp`` and ``/mcp/``: standard MCP clients
# post to ``/mcp``, and without the bare path FastAPI answers it with a 307.
@mcp_router.post("")
@mcp_router.post("/", include_in_schema=False)
async def mcp_post(request: Request) -> Response:
    """Handle a JSON-RPC request over HTTP (Streamable HTTP transport).

    Accepts a single JSON-RPC message, dispatches via the shared server
    instance, and returns the JSON-RPC response.
    """
    try:
        body = await request.json()
    except Exception:
        header_version, version_error = _validate_protocol_version(request)
        if version_error is not None:
            return version_error
        return JSONResponse(
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": "Parse error: invalid JSON"},
            },
            status_code=400,
            media_type="application/json",
            headers={MCP_PROTOCOL_VERSION_HEADER: header_version or DEFAULT_PROTOCOL_VERSION},
        )

    if not isinstance(body, dict):
        header_version, version_error = _validate_protocol_version(request)
        if version_error is not None:
            return version_error
        return JSONResponse(
            content={
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected a JSON object, not array or scalar"},
            },
            status_code=400,
            media_type="application/json",
            headers={MCP_PROTOCOL_VERSION_HEADER: header_version or DEFAULT_PROTOCOL_VERSION},
        )

    header_version: str | None = None
    if body.get("method") != "initialize":
        header_version, version_error = _validate_protocol_version(request)
        if version_error is not None:
            return version_error
    response_version = header_version or DEFAULT_PROTOCOL_VERSION

    server = _get_server_from_app_state(request)
    response = await run_in_threadpool(server.dispatch, body)

    if response is None:
        return Response(
            status_code=202,
            headers={MCP_PROTOCOL_VERSION_HEADER: response_version},
        )

    result = response.get("result")
    if isinstance(result, dict) and isinstance(result.get("protocolVersion"), str):
        response_version = result["protocolVersion"]

    return JSONResponse(
        content=response,
        media_type="application/json",
        headers={MCP_PROTOCOL_VERSION_HEADER: response_version},
    )


@mcp_router.get("")
@mcp_router.get("/", include_in_schema=False)
def mcp_sse(request: Request) -> Response:
    """SSE keepalive endpoint (placeholder).

    The Streamable HTTP spec allows GET for server-initiated events.
    We don't push events, so this returns 405 for now.
    """
    header_version, version_error = _validate_protocol_version(request)
    if version_error is not None:
        return version_error
    return Response(
        status_code=405,
        headers={MCP_PROTOCOL_VERSION_HEADER: header_version or DEFAULT_PROTOCOL_VERSION},
    )


@mcp_router.delete("")
@mcp_router.delete("/", include_in_schema=False)
def mcp_session_teardown(request: Request) -> Response:
    """Session teardown (no-op for stateless server)."""
    header_version, version_error = _validate_protocol_version(request)
    if version_error is not None:
        return version_error
    return Response(
        status_code=200,
        headers={MCP_PROTOCOL_VERSION_HEADER: header_version or DEFAULT_PROTOCOL_VERSION},
    )

"""Minimal stdio MCP server for the Hermes Market Copilot integration."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any, Literal

from app.config import settings
from app.database import SessionLocal
from app.wiring.bootstrap import initialize_process_runtime_services

from . import catalog
from .market_copilot import MarketCopilotService

logger = logging.getLogger(__name__)

SUPPORTED_PROTOCOL_VERSIONS = (
    "2025-11-25",
    "2025-11-05",
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SERVER_VERSION = "0.1.0"
SERVER_INSTRUCTIONS = (
    "StockScreenClaude market data, served from published feature runs. Every tool "
    "reads except watchlist_add, which writes only when the server enables writes. "
    "Watchlists: list_watchlists finds a watchlist's name, watchlist_snapshot rates it, "
    "watchlist_add adds symbols to it. "
    "One stock: search_stocks finds a ticker by symbol or name, stock_lookup for universe "
    "facts (optionally score, RS and stage), stock_snapshot for the combined view (themes, "
    "breadth, watchlists, plus optional include_earnings and include_explanation), "
    "explain_symbol for full setup details and industry peers, earnings_lookup for "
    "standalone stored earnings freshness, rs_line_summary for the RS line and blue dots "
    "from cached prices. "
    "Market: market_overview for the latest run, breadth, alerts and task health; "
    "daily_digest for the narrative digest (optional profile); breadth_snapshot for US "
    "breadth history; group_rankings for one market's industry groups; options_analytics "
    "for the US options command center or one symbol's options detail. "
    "Screening: list_presets names the saved presets and strategy profiles that "
    "find_candidates(preset=..., profile=...) applies under any explicit filters; "
    "find_setups filters Setup Engine pivots, patterns and readiness. "
    "Runs are published per market (US, HK, JP, DE and others): stock and watchlist "
    "tools rate each symbol in its own market's run, and market_overview, "
    "compare_feature_runs, find_candidates and find_setups take a market argument. "
    "Call market_calendar_status before judging whether a run is fresh. "
    "Read the resources stockscreen://copilot/guide for the full reading guide and "
    "stockscreen://copilot/fields for the field glossary."
)


class JsonRpcError(Exception):
    """Structured JSON-RPC error."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


Framing = Literal["auto", "ndjson", "content-length"]
_HEADER_PREFIXES = (b"content-length:", b"content-type:")
_UTF8_BOM = b"\xef\xbb\xbf"
MAX_CONTENT_LENGTH_BYTES = 64 * 1024 * 1024


class StdioTransport:
    """Read and write JSON-RPC messages over stdio.

    Standard MCP clients send one JSON message per line (NDJSON). Older callers
    frame each message with a ``Content-Length`` header. With ``framing="auto"``
    the first message decides: a ``Content-Length:`` or ``Content-Type:`` header
    selects ``content-length``, and everything else stays ``ndjson``. Replies use
    the framing the client chose.
    """

    def __init__(self, instream=None, outstream=None, framing: Framing = "auto") -> None:
        self._instream = instream or sys.stdin.buffer
        self._outstream = outstream or sys.stdout.buffer
        self._detect = framing == "auto"
        self._framing = "ndjson" if self._detect else framing

    def read_message(self) -> Any:
        line = self._instream.readline()
        while line and not line.strip():
            line = self._instream.readline()
        if not line:
            return None

        if self._detect:
            self._detect = False
            head = line.removeprefix(_UTF8_BOM).lstrip().lower()
            self._framing = "content-length" if head.startswith(_HEADER_PREFIXES) else "ndjson"

        if self._framing == "ndjson":
            return self._decode(line)
        return self._read_content_length_body(line.removeprefix(_UTF8_BOM))

    def _read_content_length_body(self, line: bytes) -> Any:
        headers: dict[str, str] = {}
        while line not in (b"\r\n", b"\n"):
            try:
                decoded = line.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise JsonRpcError(-32700, f"Malformed header encoding: {exc}") from exc
            if ":" not in decoded:
                raise JsonRpcError(-32700, "Malformed header line")
            name, value = decoded.split(":", 1)
            headers[name.lower()] = value.strip()
            line = self._instream.readline()
            if not line:
                return None

        try:
            content_length = int(headers["content-length"])
        except (KeyError, ValueError) as exc:
            raise JsonRpcError(-32700, "Missing or invalid Content-Length header") from exc
        if content_length < 0 or content_length > MAX_CONTENT_LENGTH_BYTES:
            raise JsonRpcError(-32700, "Missing or invalid Content-Length header")

        body = self._instream.read(content_length)
        if len(body) != content_length:
            return None
        return self._decode(body)

    @staticmethod
    def _decode(raw: bytes) -> Any:
        try:
            return json.loads(raw.decode("utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise JsonRpcError(-32700, f"Failed to decode JSON payload: {exc}") from exc

    def write_message(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), default=str).encode("utf-8")
        if self._framing == "ndjson":
            self._outstream.write(body + b"\n")
        else:
            self._outstream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8"))
            self._outstream.write(body)
        self._outstream.flush()


class MarketCopilotMcpServer:
    """Serve StockScreenClaude tools using the MCP tool protocol."""

    def __init__(self, service: MarketCopilotService, transport: StdioTransport | None = None) -> None:
        self._service = service
        self._transport = transport or StdioTransport()

    def serve_forever(self) -> None:
        while True:
            try:
                message = self._transport.read_message()
            except JsonRpcError as exc:
                self._transport.write_message(self._error_response(None, exc.code, exc.message))
                continue

            if message is None:
                return

            response = self.dispatch(message)
            if response is not None:
                self._transport.write_message(response)

    def dispatch(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Dispatch a JSON-RPC message and return the response (or None for notifications)."""
        if not isinstance(message, dict):
            return self._error_response(None, -32600, "Invalid Request")
        try:
            return self._handle_message(message)
        except Exception:
            logger.exception("MCP request %r failed", message.get("method"))
            return self._error_response(message.get("id"), -32603, "Internal error")

    def _handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        request_id = message.get("id")
        raw_params = message.get("params")
        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        elif request_id is None:
            return None
        else:
            return self._error_response(request_id, -32602, "Invalid params: expected an object")

        if method == "initialize":
            protocol_version = params.get("protocolVersion")
            negotiated = (
                protocol_version
                if protocol_version in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return self._result_response(
                request_id,
                {
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": getattr(settings, "mcp_server_name", "stockscreen-market-copilot"),
                        "version": SERVER_VERSION,
                    },
                    "instructions": SERVER_INSTRUCTIONS,
                },
            )

        if method == "notifications/initialized":
            return None

        if method == "ping":
            return self._result_response(request_id, {})

        if method == "tools/list":
            return self._result_response(request_id, {"tools": self._service.list_tools()})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(tool_name, str) or not tool_name:
                return self._error_response(request_id, -32602, "tools/call requires a non-empty tool name")
            return self._result_response(request_id, self._service.call_tool(tool_name, arguments))

        if method == "resources/list":
            return self._result_response(request_id, {"resources": catalog.list_resources()})

        if method == "resources/templates/list":
            return self._result_response(request_id, {"resourceTemplates": []})

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                return self._error_response(request_id, -32602, "Invalid params: resources/read requires a uri string")
            contents = catalog.read_resource(uri)
            if contents is None:
                return self._error_response(request_id, -32002, f"Resource not found: {uri}")
            return self._result_response(request_id, {"contents": [contents]})

        if method == "prompts/list":
            return self._result_response(request_id, {"prompts": catalog.list_prompts()})

        if method == "prompts/get":
            try:
                prompt = catalog.get_prompt(params.get("name"), params.get("arguments"))
            except catalog.PromptRequestError as exc:
                return self._error_response(request_id, -32602, f"Invalid params: {exc}")
            return self._result_response(request_id, prompt)

        if request_id is None:
            return None
        return self._error_response(request_id, -32601, f"Method not found: {method}")

    def _result_response(self, request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _error_response(self, request_id: Any, code: int, message: str) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": code,
                "message": message,
            },
        }


def main() -> None:
    """Run the stdio MCP server."""

    original_stdout = sys.stdout
    protocol_out = getattr(original_stdout, "buffer", None) or getattr(sys.__stdout__, "buffer", None)
    sys.stdout = sys.stderr
    try:
        # The stdio process never runs the FastAPI lifespan and is not a Celery
        # worker, so nothing else builds the process-scoped runtime services. Tools
        # that resolve a service - group_rankings and market_calendar_status among
        # them - fail with "RuntimeServices are not initialized" without this call.
        initialize_process_runtime_services(session_factory=SessionLocal)
        service = MarketCopilotService(SessionLocal, settings)
        transport = StdioTransport(outstream=protocol_out)
        MarketCopilotMcpServer(service, transport=transport).serve_forever()
    finally:
        sys.stdout = original_stdout


if __name__ == "__main__":
    main()

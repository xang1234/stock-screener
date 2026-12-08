"""The stdio entry point must build the process-scoped runtime services.

Only the FastAPI lifespan and the Celery worker built them, so over stdio every
tool that resolves a service failed with "RuntimeServices are not initialized" -
``group_rankings`` did so on main before this change. One call in ``main()``
makes the stdio transport behave like the other two entry points.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from app.interfaces.mcp import server as server_module


def test_main_initializes_runtime_services_before_serving(monkeypatch):
    """One initialisation call, before the transport starts serving."""
    calls: list[str] = []

    def fake_initialize(*, session_factory=None, force=False):
        calls.append(f"initialize:{force}")
        return object()

    monkeypatch.setattr(server_module, "initialize_process_runtime_services", fake_initialize)
    monkeypatch.setattr(
        server_module.MarketCopilotMcpServer,
        "serve_forever",
        lambda self: calls.append("serve"),
    )

    server_module.main()

    assert calls == ["initialize:False", "serve"]


def test_the_initialised_process_scope_resolves_the_shared_services(tmp_path):
    """After the call the stdio process resolves what the API resolves.

    ``group_rankings`` and ``market_calendar_status`` both go through this
    resolver, and both are the same process-scoped instance on every call - a
    private instance per tool would hide a broken scope instead of reporting it.
    """
    from app.wiring import runtime_context
    from app.wiring.bootstrap import get_group_rank_service, get_market_calendar_service
    from tests.helpers.mcp_fixture import create_mcp_test_session_factory

    session_factory, _engine = create_mcp_test_session_factory(
        f"sqlite:///{tmp_path / 'stdio-scope.sqlite3'}"
    )

    try:
        server_module.initialize_process_runtime_services(session_factory=session_factory)

        assert get_market_calendar_service() is get_market_calendar_service()
        assert get_group_rank_service() is get_group_rank_service()
    finally:
        runtime_context.clear_runtime_services()


def test_stdio_subprocess_emits_only_ndjson_on_stdout():
    """Importing and serving over stdio must never print non-JSON text to stdout."""
    backend_dir = Path(__file__).resolve().parents[2]
    payload = (
        "\n".join(
            json.dumps(msg)
            for msg in (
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
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
        )
        + "\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(backend_dir),
        "DATABASE_URL": "postgresql://user:pass@127.0.0.1:5432/stockscreen",
    }
    proc = subprocess.run(
        [sys.executable, "-m", "app.interfaces.mcp.server"],
        input=payload,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(backend_dir),
        env=env,
        timeout=30,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 2, f"Expected only 2 JSON-RPC replies on stdout, got: {lines!r}"
    init_reply = json.loads(lines[0])
    tools_reply = json.loads(lines[1])
    assert init_reply["result"]["protocolVersion"] == "2025-11-05"
    tools = {tool["name"]: tool for tool in tools_reply["result"]["tools"]}
    assert len(tools) == 21
    assert tools["list_watchlists"]["annotations"]["readOnlyHint"] is True
    assert tools["watchlist_add"]["annotations"]["readOnlyHint"] is False

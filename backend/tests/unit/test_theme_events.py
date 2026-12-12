from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

import httpx
import pytest
import pytest_asyncio

from app.database import SessionLocal, get_db
from app.main import app
from app.models.theme_event import ThemeEvent
from app.services.theme_events import (
    ENTRY_SURFACES,
    EventName,
    ProcessMinuteRateLimiter,
    Reason,
    Surface,
    ThemeMeasurementSettings,
    WorkspaceStage,
    measurement_settings,
)

URL = "/api/v1/telemetry/theme-events"


def _event(**overrides):
    return {
        "schema_version": 1,
        "event_id": str(uuid.uuid4()),
        "session_id": "10000000-0000-4000-8000-000000000001",
        "occurred_at": "2026-12-01T09:00:00Z",
        "event": "theme_open",
        "surface": "overview",
        "assignment": "control",
        "stage": "control",
        "release": "147c2705",
        "environment": "production",
        "theme_id": "20000000-0000-4000-8000-000000000001",
        "market": "hk",
        **overrides,
    }


def _rows():
    with SessionLocal() as db:
        return db.query(ThemeEvent).order_by(ThemeEvent.occurred_at).all()


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as value:
        yield value


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    from app.api.v1 import telemetry
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setattr(telemetry, "_theme_event_limiter", ProcessMinuteRateLimiter())
    # Environment variables outrank .env, so the defaults mask both.
    for name, field in ThemeMeasurementSettings.model_fields.items():
        monkeypatch.setenv(f"THEME_MEASUREMENT_{name.upper()}", str(field.default))
    measurement_settings.cache_clear()
    yield
    measurement_settings.cache_clear()


@pytest.fixture
def clock(monkeypatch):
    from app.api.v1 import telemetry

    now = SimpleNamespace(value=1_800_000_030.0)  # mid-minute
    monkeypatch.setattr(telemetry, "time", SimpleNamespace(time=lambda: now.value))
    return now


@pytest.fixture
def configure(monkeypatch):
    def apply(**env):
        for key, value in env.items():
            monkeypatch.setenv(f"THEME_MEASUREMENT_{key.upper()}", str(value))
        measurement_settings.cache_clear()

    return apply


@pytest.mark.asyncio
async def test_disabled_by_default_writes_nothing(client):
    response = await client.post(URL, json={"events": [_event()]})

    assert response.status_code == 200
    assert response.json()["status"] == "disabled"
    assert _rows() == []


@pytest.mark.asyncio
async def test_themes_feature_off_writes_nothing_even_with_measurement_on(
    client, configure, monkeypatch
):
    from app.config import settings

    configure(enabled="true")
    monkeypatch.setattr(settings, "feature_themes", False)

    response = await client.post(URL, json={"events": [_event()]})

    assert response.json()["status"] == "disabled"
    assert _rows() == []


@pytest.mark.asyncio
async def test_replayed_batch_keeps_one_row_per_event(client, configure):
    configure(enabled="true")
    batch = {"events": [_event(), _event(event="evidence_open")]}

    first = await client.post(URL, json=batch)
    second = await client.post(URL, json=batch)
    repeated = _event()
    within = await client.post(URL, json={"events": [repeated, repeated]})

    assert first.json() == {"status": "stored", "stored": 2, "duplicates": 0, "excluded": 0}
    assert second.json() == {"status": "stored", "stored": 0, "duplicates": 2, "excluded": 0}
    assert within.json() == {"status": "stored", "stored": 1, "duplicates": 1, "excluded": 0}
    rows = _rows()
    assert len(rows) == 3
    assert {row.market for row in rows} == {"HK"}
    assert all(row.received_at is not None for row in rows)


def _many(count):
    return [_event() for _ in range(count)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"{}",
        json.dumps({"events": []}).encode(),
        json.dumps({"events": _many(21)}).encode(),
        json.dumps({"events": [_event(symbol="NVDA")]}).encode(),
        json.dumps({"events": [_event()], "note": "NVDA"}).encode(),
        json.dumps({"events": [_event(occurred_at="2026-12-01T09:00:00")]}).encode(),
        json.dumps({"events": [_event(event="page_view")]}).encode(),
        json.dumps({"events": [_event(market="NVDA")]}).encode(),
        json.dumps({"events": [_event(release="see https://x.test")]}).encode(),
        json.dumps({"events": [_event(reason="bought NVDA")]}).encode(),
        json.dumps({"events": [_event(theme_id="AI chips")]}).encode(),
        json.dumps({"events": [_event(event="entry", surface="scan")]}).encode(),
        json.dumps({"events": [_event(eligible_count=-1)]}).encode(),
        json.dumps({"events": [_event(schema_version=2)]}).encode(),
    ],
    ids=[
        "not-json", "no-events", "empty", "21-events", "symbol-field", "top-level-extra",
        "naive-time", "unknown-event", "unknown-market", "free-text-release",
        "free-text-reason", "non-uuid-theme", "entry-off-route", "negative-count",
        "future-schema",
    ],
)
async def test_malformed_body_is_rejected_without_echo_or_write(client, configure, body):
    configure(enabled="true")

    response = await client.post(URL, content=body, headers={"content-type": "application/json"})

    assert response.status_code == 422
    assert "NVDA" not in response.text
    assert "AI chips" not in response.text
    assert _rows() == []


@pytest.mark.asyncio
async def test_oversized_body_is_rejected(client, configure):
    configure(enabled="true")
    body = json.dumps({"events": [_event()], "pad": "x" * 40_000})

    response = await client.post(URL, content=body, headers={"content-type": "application/json"})

    assert response.status_code == 413
    assert _rows() == []


@pytest.mark.asyncio
async def test_global_privacy_control_writes_nothing(client, configure):
    configure(enabled="true")

    response = await client.post(URL, json={"events": [_event()]}, headers={"Sec-GPC": "1"})

    assert response.json()["status"] == "opted_out"
    assert _rows() == []


@pytest.mark.asyncio
async def test_production_server_excludes_non_production_traffic(client, configure):
    configure(enabled="true")

    response = await client.post(
        URL,
        json={"events": [_event(environment="test"), _event(environment="demo"), _event()]},
    )

    assert response.json() == {"status": "stored", "stored": 1, "duplicates": 0, "excluded": 2}
    assert [row.environment for row in _rows()] == ["production"]


@pytest.mark.asyncio
async def test_development_server_keeps_test_traffic_for_verification(client, configure):
    configure(enabled="true", environment="development")

    response = await client.post(URL, json={"events": [_event(environment="test")]})

    assert response.json()["stored"] == 1


@pytest.mark.asyncio
async def test_device_key_is_dropped_unless_deployment_allows_it(client, configure):
    device = "50000000-0000-4000-8000-000000000001"
    configure(enabled="true")
    await client.post(URL, json={"events": [_event(device_key=device)]})
    configure(device_keys_allowed="true")
    await client.post(URL, json={"events": [_event(device_key=device)]})

    assert sorted(str(row.device_key) for row in _rows()) == [device, "None"]


@pytest.mark.asyncio
async def test_one_session_is_rate_limited(client, configure, clock):
    configure(enabled="true")
    statuses = [
        (await client.post(URL, json={"events": _many(20)})).status_code for _ in range(7)
    ]
    other_session = await client.post(
        URL, json={"events": [_event(session_id=str(uuid.uuid4()))]}
    )

    assert statuses == [200] * 6 + [429]
    assert other_session.status_code == 200
    assert len(_rows()) == 121


@pytest.mark.asyncio
async def test_session_quota_resets_at_the_next_minute(client, configure, clock):
    configure(enabled="true")
    for _ in range(6):
        await client.post(URL, json={"events": _many(20)})
    limited = await client.post(URL, json={"events": _many(1)})
    clock.value += 60
    next_minute = await client.post(URL, json={"events": _many(1)})

    assert (limited.status_code, next_minute.status_code) == (429, 200)


async def _capabilities(client, monkeypatch, themes=True):
    from app.api.v1 import app_runtime as module

    monkeypatch.setattr(
        type(module.settings),
        "capability_flags",
        lambda _self: {"themes": themes, "chatbot": True, "tasks": True, "social_signals": False},
    )
    monkeypatch.setattr(
        module,
        "get_runtime_bootstrap_status",
        lambda _db: SimpleNamespace(
            bootstrap_required=False,
            primary_market="US",
            enabled_markets=["US"],
            bootstrap_state="ready",
        ),
    )
    app.dependency_overrides[get_db] = lambda: object()
    try:
        response = await client.get("/api/v1/app-capabilities")
    finally:
        app.dependency_overrides.pop(get_db, None)
    assert response.status_code == 200
    return response.json()["theme_measurement"]


@pytest.mark.asyncio
async def test_capabilities_default_to_measurement_off_and_control(client, monkeypatch):
    assert await _capabilities(client, monkeypatch) == {
        "enabled": False,
        "workspace_stage": "control",
        "schema_version": 1,
        "environment": "production",
        "release": "unknown",
        "device_keys_allowed": False,
        "experiment_salt": None,
    }


@pytest.mark.asyncio
async def test_capabilities_never_expose_an_incomplete_stage(client, monkeypatch, configure):
    configure(enabled="true", workspace_stage="research", experiment_salt="cohort-1")

    runtime = await _capabilities(client, monkeypatch)

    assert runtime["enabled"] is True
    assert runtime["workspace_stage"] == "control"
    assert runtime["experiment_salt"] == "cohort-1"


@pytest.mark.asyncio
async def test_themes_feature_off_turns_measurement_off(client, monkeypatch, configure):
    configure(enabled="true")

    assert (await _capabilities(client, monkeypatch, themes=False))["enabled"] is False


def test_frontend_allowlists_match_the_server_contract():
    client = (
        Path(__file__).resolve().parents[3]
        / "frontend/src/features/themes/measurement/themeMeasurement.js"
    ).read_text()

    def exported(name):
        body = re.search(rf"export const {name} = \[(.*?)\];", client, re.S).group(1)
        return re.findall(r"'([a-z_]+)'", body)

    assert exported("THEME_EVENTS") == list(get_args(EventName))
    assert exported("THEME_SURFACES") == list(get_args(Surface))
    assert exported("THEME_REASONS") == list(get_args(Reason))
    assert exported("WORKSPACE_STAGES") == list(get_args(WorkspaceStage))
    assert set(exported("ENTRY_SURFACES")) == ENTRY_SURFACES


@pytest.mark.asyncio
async def test_invalid_measurement_config_disables_collection_only(client, monkeypatch, configure):
    configure(enabled="true", release="v2.0.0", device_keys_allowed="true")
    runtime = await _capabilities(client, monkeypatch)
    assert not runtime["enabled"]
    assert not runtime["device_keys_allowed"]
    assert runtime["workspace_stage"] == "control"
    response = await client.post(URL, json={"events": [_event()]})
    assert response.json()["status"] == "disabled"
    assert _rows() == []

"""Published bootstrap snapshots are served pre-serialized, with ETag revalidation."""

from __future__ import annotations

from datetime import datetime, timezone

import httpx
import pytest
import pytest_asyncio

from app.main import app
from app.services.ui_snapshot_service import SnapshotResult
from app.wiring.bootstrap import get_ui_snapshot_service

SNAPSHOT = SnapshotResult(
    snapshot_revision="7",
    source_revision="rev-1",
    published_at=datetime(2026, 12, 4, 21, 5, tzinfo=timezone.utc),
    is_stale=False,
    payload={"rows": [{"symbol": "NVDA", "score": 91.5}], "note": "café"},
)


class _SnapshotService:
    def get_scan_bootstrap(self, scan_id, market=None):
        return SNAPSHOT

    def get_breadth_bootstrap(self, market=None):
        return SNAPSHOT

    def get_groups_bootstrap(self):
        return SNAPSHOT

    def get_themes_bootstrap(self, pipeline="technical", theme_view="grouped"):
        return SNAPSHOT


@pytest_asyncio.fixture
async def client(monkeypatch):
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    app.dependency_overrides[get_ui_snapshot_service] = lambda: _SnapshotService()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.pop(get_ui_snapshot_service, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/scans/bootstrap?market=US",
        "/api/v1/breadth/bootstrap?market=US",
        "/api/v1/groups/bootstrap?market=US",
        "/api/v1/themes/bootstrap?pipeline=technical",
    ],
)
async def test_bootstrap_serves_the_envelope_and_revalidates_with_etag(client, path):
    response = await client.get(path)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "private, no-cache"
    assert response.headers["etag"] == SNAPSHOT.etag
    assert response.json() == {
        "snapshot_revision": "7",
        "source_revision": "rev-1",
        "published_at": "2026-12-04T21:05:00Z",
        "is_stale": False,
        "payload": {"rows": [{"symbol": "NVDA", "score": 91.5}], "note": "café"},
    }

    revalidated = await client.get(path, headers={"If-None-Match": SNAPSHOT.etag})

    assert revalidated.status_code == 304
    assert revalidated.content == b""
    assert revalidated.headers["etag"] == SNAPSHOT.etag

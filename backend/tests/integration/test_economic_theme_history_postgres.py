from __future__ import annotations

import asyncio
from datetime import timedelta
from threading import Event
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import event, text

from app.api.v1 import economic_themes
from app.database import SessionLocal, engine
from app.services.theme_history import capture_generation, gap_manifest, read_history
from tests.unit.test_economic_theme_history import (
    DUPLICATE,
    MEMORY,
    T0,
    _publish,
    _scaffold,
    _theme,
    _walk,
    assert_pages_join_to_one_read,
    rich_history,
)

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="requires PostgreSQL snapshot isolation",
)

AS_OF = T0 + timedelta(days=3)


@pytest.fixture
def middle_uncaptured():
    with SessionLocal() as db:
        scaffold = _scaffold(db)
        first, middle, last = (
            _publish(
                db, scaffold, [_theme(MEMORY, "AI Memory")],
                published_at=T0 + timedelta(days=day),
            )
            for day in range(3)
        )
    for generation_id in (first, last):
        capture_generation(SessionLocal, generation_id, source="test")
    return first, middle, last


def _capture_after_first_header_query(generation_id, outcomes):
    fired = Event()

    def capture(_conn, _cursor, statement, *_args):
        if fired.is_set() or "FROM economic_theme_history_generations" not in statement:
            return
        fired.set()
        outcomes.append(capture_generation(SessionLocal, generation_id, source="test"))

    return capture


def _read_session(theme_id):
    with SessionLocal() as db:
        return read_history(db, theme_id, as_of=AS_OF, days=7)


def _read_in_open_transaction(theme_id):
    with SessionLocal() as db:
        db.execute(text("SELECT 1"))
        history = read_history(db, theme_id, as_of=AS_OF, days=7)
        assert db.in_transaction()
        assert db.scalar(text("SHOW transaction_read_only")) == "off"
        return history


def _read_endpoint(theme_id):
    app = FastAPI()
    app.include_router(economic_themes.router, prefix="/v1/economic-themes")

    async def get():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.get(
                f"/v1/economic-themes/{theme_id}/history",
                params={"as_of": AS_OF.isoformat(), "days": 7},
            )

    response = asyncio.run(get())
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    "read",
    [_read_session, _read_in_open_transaction, _read_endpoint],
    ids=["session", "open_transaction", "endpoint"],
)
def test_capture_committing_mid_read_leaves_the_generation_a_gap(middle_uncaptured, read):
    first, middle, last = middle_uncaptured
    outcomes = []
    capture = _capture_after_first_header_query(middle, outcomes)

    event.listen(engine, "after_cursor_execute", capture)
    try:
        history = read(UUID(MEMORY))
    finally:
        event.remove(engine, "after_cursor_execute", capture)

    assert [outcome["status"] for outcome in outcomes] == ["captured"]
    assert [row["generation_id"] for row in history["generations"]] == [str(first), str(last)]
    assert history["generations"][0]["available_until"] == (T0 + timedelta(days=1)).isoformat()
    assert history["gaps"][-1] == {
        "start": (T0 + timedelta(days=1)).isoformat(),
        "end": (T0 + timedelta(days=2)).isoformat(),
        "reason": "generation_not_captured",
        "generation_id": str(middle),
    }
    assert [row["generation_id"] for row in read(UUID(MEMORY))["generations"]] == [
        str(first), str(middle), str(last),
    ]


def test_capture_committing_mid_manifest_is_not_a_parent_gap(middle_uncaptured):
    _first, middle, _last = middle_uncaptured
    outcomes = []
    capture = _capture_after_first_header_query(middle, outcomes)

    event.listen(engine, "after_cursor_execute", capture)
    try:
        with SessionLocal() as db:
            manifest = gap_manifest(db, verify=True)
    finally:
        event.remove(engine, "after_cursor_execute", capture)

    assert [outcome["status"] for outcome in outcomes] == ["captured"]
    assert [(row["generation_id"], row["reason"]) for row in manifest["uncaptured"]] == [
        (str(middle), "capture_pending")
    ]
    assert manifest["parent_gaps"] == []


def test_pages_join_to_the_unpaged_read():
    with SessionLocal() as db:
        window, *_ = rich_history(db, _scaffold(db))
    with SessionLocal() as db:
        whole = read_history(db, UUID(DUPLICATE), **window)
        pages = _walk(db, UUID(DUPLICATE), **window, limit=2)

    assert len(pages) == 3
    assert_pages_join_to_one_read(pages, whole)

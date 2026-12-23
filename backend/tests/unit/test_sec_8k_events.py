from __future__ import annotations

from contextlib import contextmanager
from datetime import date

import httpx
import pytest
import pytest_asyncio
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.sec_8k_event import Sec8kEvent
from app.services import sec_8k_service, server_auth
from app.services.rate_limiter import RateLimitTimeoutError
from app.services.sec_8k_service import (
    SecCikNotFoundError,
    SecUpstreamError,
    SecUserAgentMissingError,
    build_edgar_filing_url,
    extract_8k_rows_from_submissions,
    get_symbol_8k_events,
    sync_symbol_8k_events,
)
from app.services.sec_8k_taxonomy import (
    ITEM_TAXONOMY,
    classify_8k_items,
    item_code_for_description,
    pick_primary_event,
)
from tests.unit.test_economic_theme_history_migration import VERSIONS, _run, _tables

MIGRATION = VERSIONS / "20261221_0093_sec_8k_events.py"
APPLE_CIK = "0000320193"
TICKERS = {"fields": ["cik", "name", "ticker", "exchange"], "data": [[320193, "Apple Inc.", "AAPL", "Nasdaq"]]}


def _submissions(items=("2.02,9.01", "", "5.02", "9.01")) -> dict:
    return {
        "filings": {
            "recent": {
                "accessionNumber": [
                    "0000320193-26-000050",
                    "0000320193-26-000049",
                    "0000320193-26-000048",
                    "0000320193-26-000047",
                ],
                "filingDate": ["2026-12-01", "2026-11-20", "2026-11-01", "2026-10-15"],
                "reportDate": ["2026-11-30", "", "2026-10-30", ""],
                "form": ["8-K", "10-Q", "8-K/A", "8-K"],
                "primaryDocument": ["a8k.htm", "q.htm", "", "b8k.htm"],
                "items": list(items),
            }
        }
    }


class _Sec:
    """Fake SEC: serves the ticker file and Apple's submissions JSON."""

    def __init__(self, submissions: dict | None = None, submissions_status: int = 200):
        self.submissions = submissions or _submissions()
        self.submissions_status = submissions_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.endswith("company_tickers_exchange.json"):
            return httpx.Response(200, json=TICKERS)
        if url.endswith(f"CIK{APPLE_CIK}.json"):
            return httpx.Response(self.submissions_status, json=self.submissions)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


class _Limiter:
    """Stands in for the shared Redis limiter; records each paced key."""

    def __init__(self, error: Exception | None = None):
        self.keys: list[str] = []
        self.error = error

    def wait(self, key, min_interval_s, timeout_s=120.0, **_):
        if self.error:
            raise self.error
        assert min_interval_s > 0
        self.keys.append(key)
        return 0.0


@pytest.fixture(autouse=True)
def _isolated_sec(monkeypatch):
    monkeypatch.setattr(sec_8k_service, "_rate_limiter", _Limiter())
    monkeypatch.setattr(sec_8k_service, "_ticker_ciks", None)
    monkeypatch.setenv("EXPOSURE_SEC_USER_AGENT", "StockScreen test@example.com")
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Sec8kEvent.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


# --- taxonomy -----------------------------------------------------------------


def test_every_known_code_classifies_to_its_taxonomy_entry():
    for code, (event_type, claimable) in ITEM_TAXONOMY.items():
        [item] = classify_8k_items([code])
        assert (item.item_code, item.event_type, item.claimable) == (code, event_type, claimable)


def test_comma_joined_codes_dedupe_in_order_and_unknown_codes_are_claimable_events():
    items = classify_8k_items(["2.02,9.01", "2.02", "8.01"])

    assert [item.item_code for item in items] == ["2.02", "9.01", "8.01"]
    assert items[0].label == "Earnings / Results"
    assert (items[2].event_type, items[2].claimable) == ("material_event", True)


def test_header_titles_resolve_to_codes_and_unknown_titles_keep_their_text():
    title_502 = "Departure of Directors or Certain Officers; Election of Directors; Compensatory Arrangements"
    items = classify_8k_items([title_502, "  Results of Operations and  Financial Condition", "Something New"])

    assert [item.item_code for item in items] == ["5.02", "2.02", None]
    assert items[2].item_description == "Something New"
    assert item_code_for_description("Regulation FD Disclosure") == "7.01"
    assert item_code_for_description("Not an item") is None


def test_no_item_data_is_one_generic_claimable_event():
    [item] = classify_8k_items([""])
    assert (item.item_code, item.event_type, item.claimable) == (None, "material_event", True)


def test_primary_event_prefers_the_most_severe_claimable_item():
    assert pick_primary_event(classify_8k_items(["2.02", "5.02", "1.03", "9.01"])) == ("bankruptcy", True)
    assert pick_primary_event(classify_8k_items(["9.01"])) == ("material_event", False)
    assert pick_primary_event(classify_8k_items(["8.01", "9.01"])) == ("material_event", True)


# --- ingestion ----------------------------------------------------------------


def test_extract_keeps_8k_forms_and_builds_filing_urls():
    rows = extract_8k_rows_from_submissions(_submissions(), cik=APPLE_CIK)

    assert [row["accession_number"] for row in rows] == [
        "0000320193-26-000050",
        "0000320193-26-000048",
        "0000320193-26-000047",
    ]
    assert rows[0]["items"] == ["2.02", "9.01"]
    assert rows[0]["filed_date"] == date(2026, 12, 1)
    assert rows[0]["filing_url"] == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000050/a8k.htm"
    assert rows[1]["report_date"] == date(2026, 10, 30)
    assert rows[1]["filing_url"] == build_edgar_filing_url(APPLE_CIK, "0000320193-26-000048", None)
    assert rows[1]["filing_url"].endswith("/000032019326000048/0000320193-26-000048-index.htm")
    assert extract_8k_rows_from_submissions(_submissions(), cik=APPLE_CIK, limit=1)[0]["form"] == "8-K"


def test_sync_is_idempotent_and_updates_amended_rows(db):
    sec = _Sec()
    with sec.client() as client:
        sync_symbol_8k_events(db, "aapl", http_client=client)
        sec.submissions = _submissions(items=("2.02,9.01", "", "1.01", "9.01"))
        sync_symbol_8k_events(db, "AAPL", http_client=client)

    rows = {row.accession_number: row for row in db.query(Sec8kEvent).all()}
    assert len(rows) == 3
    assert rows["0000320193-26-000048"].primary_event_type == "material_agreement"
    assert rows["0000320193-26-000050"].item_codes == ["2.02", "9.01"]
    assert rows["0000320193-26-000047"].is_claimable is False
    assert all(row.cik == APPLE_CIK and row.symbol == "AAPL" for row in rows.values())
    assert all(request.headers["User-Agent"] == "StockScreen test@example.com" for request in sec.requests)
    # The ticker file is fetched once and cached across syncs.
    assert sum(str(r.url).endswith("company_tickers_exchange.json") for r in sec.requests) == 1


def test_every_sec_request_spends_the_shared_sec_edgar_budget(db, monkeypatch):
    limiter = _Limiter()
    monkeypatch.setattr(sec_8k_service, "_rate_limiter", limiter)
    sec = _Sec()
    with sec.client() as client:
        sync_symbol_8k_events(db, "AAPL", http_client=client)
        monkeypatch.setattr(sec_8k_service, "_rate_limiter", _Limiter(RateLimitTimeoutError("busy")))
        with pytest.raises(SecUpstreamError):
            sync_symbol_8k_events(db, "AAPL", http_client=client)

    assert limiter.keys == ["sec_edgar:shared"] * len(sec.requests) == ["sec_edgar:shared"] * 2


def test_sync_refuses_without_user_agent_and_reports_unknown_symbols(db, monkeypatch):
    with _Sec().client() as client:
        with pytest.raises(SecCikNotFoundError):
            sync_symbol_8k_events(db, "ZZZZ", http_client=client)
        monkeypatch.setenv("EXPOSURE_SEC_USER_AGENT", "")
        with pytest.raises(SecUserAgentMissingError):
            sync_symbol_8k_events(db, "AAPL", http_client=client)
        monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "Fallback ops@example.com")
        assert sync_symbol_8k_events(db, "AAPL", http_client=client)


def test_reads_hide_boilerplate_and_sort_newest_first(db):
    with _Sec().client() as client:
        sync_symbol_8k_events(db, "AAPL", http_client=client)

    claimable = get_symbol_8k_events(db, "aapl")
    everything = get_symbol_8k_events(db, "AAPL", include_boilerplate=True, limit=2)

    assert claimable.configured is True
    assert [event.primary_label for event in claimable.events] == ["Earnings / Results", "Director or Officer Change"]
    assert claimable.total == 2
    assert everything.total == 3
    assert [event.filed_date for event in everything.events] == [date(2026, 12, 1), date(2026, 11, 1)]


def test_migration_matches_the_model_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    Sec8kEvent.__table__.to_metadata(metadata)
    try:
        with engine.begin() as connection:
            _run(connection, MIGRATION, "upgrade")
            diff = compare_metadata(MigrationContext.configure(connection), metadata)
            _run(connection, MIGRATION, "downgrade")
            remaining = _tables(connection)
    finally:
        engine.dispose()

    assert diff == []
    assert "sec_8k_events" not in remaining


# --- HTTP ---------------------------------------------------------------------


@pytest_asyncio.fixture
async def client(db, monkeypatch):
    sec = _Sec()

    @contextmanager
    def fake_scope(_http_client):
        with sec.client() as fake:
            yield fake

    monkeypatch.setattr(sec_8k_service, "sec_client_scope", fake_scope)
    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    app.dependency_overrides[get_db] = lambda: db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        http.sec = sec
        yield http
    app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_refresh_then_get_over_http(client):
    refreshed = await client.post("/api/v1/stocks/AAPL/sec-events/refresh")
    listed = await client.get("/api/v1/stocks/AAPL/sec-events", params={"include_boilerplate": "true"})

    assert refreshed.status_code == 200
    assert refreshed.json()["total"] == 2
    body = listed.json()
    assert body["symbol"] == "AAPL"
    assert body["total"] == 3
    assert body["events"][0]["events"][0] == {
        "item_code": "2.02",
        "item_description": None,
        "event_type": "guidance_update",
        "label": "Earnings / Results",
        "claimable": True,
    }


@pytest.mark.asyncio
async def test_refresh_errors_map_to_actionable_statuses(client, monkeypatch):
    unknown = await client.post("/api/v1/stocks/ZZZZ/sec-events/refresh")
    client.sec.submissions_status = 500
    upstream = await client.post("/api/v1/stocks/AAPL/sec-events/refresh")
    monkeypatch.setenv("EXPOSURE_SEC_USER_AGENT", "")
    unconfigured = await client.post("/api/v1/stocks/AAPL/sec-events/refresh")
    listed = await client.get("/api/v1/stocks/AAPL/sec-events")

    assert unknown.status_code == 404
    assert upstream.status_code == 502
    assert unconfigured.status_code == 503
    assert "SEC_USER_AGENT" in unconfigured.json()["detail"]
    assert listed.json() == {"symbol": "AAPL", "configured": False, "total": 0, "events": []}

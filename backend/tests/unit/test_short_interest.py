from __future__ import annotations

import io
import json
import zipfile
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import sqlalchemy as sa
import yaml
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import get_db
from app.main import app
from app.models.short_interest import SecFtdHistory, ShortInterestHistory
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.services import sec_8k_service, server_auth, short_interest_service
from app.services.rate_limiter import RateLimitTimeoutError
from app.services.sec_8k_service import SecUserAgentMissingError
from app.services.short_interest_service import (
    FinraCredentialsMissingError,
    ShortInterestUpstreamError,
    fetch_finra_short_interest,
    get_finra_access_token,
    get_symbol_short_interest,
    parse_sec_ftd_text,
    parse_sec_ftd_zip,
    sec_ftd_url,
    sync_sec_ftd_period,
    sync_symbol_short_interest,
)
from tests.unit.test_economic_theme_history_migration import VERSIONS, _run, _tables

MIGRATION = VERSIONS / "20261221_0094_short_interest_ftd.py"
SETTINGS = short_interest_service.settings

FINRA_ROWS = [
    {
        "settlementDate": "2026-11-28",
        "symbolCode": "AAPL",
        "currentShortPositionQuantity": 120_000_000,
        "previousShortPositionQuantity": 100_000_000,
        "changePreviousNumber": 20_000_000,
        "changePercent": 20.0,
        "averageDailyVolumeQuantity": 60_000_000,
        "daysToCoverQuantity": 2.0,
    },
    {
        "settlementDate": "2026-11-14",
        "symbolCode": "AAPL",
        "currentShortPositionQuantity": "100000000",
        "previousShortPositionQuantity": None,
        "changePreviousNumber": None,
        "changePercent": None,
        "averageDailyVolumeQuantity": None,
        "daysToCoverQuantity": "1.5",
    },
    {"settlementDate": "not-a-date", "currentShortPositionQuantity": 1},
    "not-an-object",
]

FTD_TEXT = "\n".join(
    [
        "SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE",
        "20261201|037833100|AAPL|1500|APPLE INC|190.50",
        "20261201|037833999|AAPL|500|APPLE INC CL B|.",
        "20261202|037833100|aapl|700|APPLE INC|191.00\r",
        "20261202|594918104|MSFT|900|MICROSOFT CORP|400.10",
        "20261203|594918104|MSFT|n/a|MICROSOFT CORP|400.10",
        "garbage line",
        "Trailer record count 6",
        "Trailer total quantity of shares 3600",
    ]
)


def _zip(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("cnsfails202612a.txt", text)
    return buffer.getvalue()


class _Upstream:
    """Fake FINRA token + data endpoints and SEC FTD file host."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.finra_rows = list(FINRA_ROWS)
        self.data_status = 200
        self.ftd_payload = _zip(FTD_TEXT)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        if url.startswith(SETTINGS.finra_token_url.split("?")[0]):
            return httpx.Response(200, json={"access_token": "tok-1", "expires_in": "1799"})
        if url == SETTINGS.finra_short_interest_url:
            return httpx.Response(self.data_status, json=self.finra_rows)
        if url.endswith(".zip"):
            return httpx.Response(200, content=self.ftd_payload)
        return httpx.Response(404)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def count(self, prefix: str) -> int:
        return sum(str(request.url).startswith(prefix) for request in self.requests)


class _Limiter:
    def __init__(self, error: Exception | None = None):
        self.keys: list[str] = []
        self.error = error

    def wait(self, key, min_interval_s, timeout_s=120.0, **_):
        if self.error:
            raise self.error
        self.keys.append(key)
        return 0.0


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(short_interest_service, "_token_cache", None)
    monkeypatch.setattr(sec_8k_service, "_rate_limiter", _Limiter())
    monkeypatch.setattr(SETTINGS, "finra_client_id", "client-id")
    monkeypatch.setattr(SETTINGS, "finra_client_secret", "client-secret")
    monkeypatch.setenv("EXPOSURE_SEC_USER_AGENT", "StockScreen test@example.com")
    monkeypatch.delenv("SEC_EDGAR_USER_AGENT", raising=False)


@pytest.fixture
def db():
    engine = sa.create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    for model in (ShortInterestHistory, SecFtdHistory, StockFundamental, StockUniverse):
        model.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


# --- FINRA --------------------------------------------------------------------


def test_token_uses_basic_auth_and_is_cached():
    upstream = _Upstream()
    with upstream.client() as client:
        assert get_finra_access_token(client) == "tok-1"
        assert get_finra_access_token(client) == "tok-1"

    [token_request] = upstream.requests
    assert token_request.method == "POST"
    assert token_request.headers["Authorization"].startswith("Basic ")
    assert "grant_type=client_credentials" in str(token_request.url)


def test_token_refuses_without_credentials(monkeypatch):
    monkeypatch.setattr(SETTINGS, "finra_client_secret", "  ")
    with pytest.raises(FinraCredentialsMissingError):
        get_finra_access_token(_Upstream().client())


def test_fetch_filters_by_symbol_and_maps_fields():
    upstream = _Upstream()
    upstream.finra_rows.reverse()  # FINRA returns reports oldest first
    with upstream.client() as client:
        rows = fetch_finra_short_interest(" aapl ", limit=5, http_client=client, today=date(2026, 12, 21))

    data_request = upstream.requests[-1]
    assert data_request.headers["Authorization"] == "Bearer tok-1"
    body = json.loads(data_request.read())
    assert body["compareFilters"] == [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": "AAPL"}]
    # FINRA rejects sortFields on this dataset, so the request windows by date instead.
    assert "sortFields" not in body
    [window] = body["dateRangeFilters"]
    assert window["fieldName"] == "settlementDate"
    assert window["endDate"] == "2026-12-21"
    assert date.fromisoformat(window["startDate"]) <= date(2026, 12, 21) - timedelta(days=5 * 16)
    assert len(rows) == 2  # the malformed date row and the non-object are dropped
    assert rows[0] == {
        "settlement_date": date(2026, 11, 28),
        "short_interest": 120_000_000,
        "previous_short_interest": 100_000_000,
        "change_shares": 20_000_000,
        "change_pct": 20.0,
        "avg_daily_volume": 60_000_000,
        "days_to_cover": 2.0,
    }
    assert rows[1]["short_interest"] == 100_000_000
    assert rows[1]["days_to_cover"] == 1.5


def test_fetch_keeps_only_the_newest_reports():
    upstream = _Upstream()
    upstream.finra_rows.reverse()
    with upstream.client() as client:
        [row] = fetch_finra_short_interest("AAPL", limit=1, http_client=client)

    assert row["settlement_date"] == date(2026, 11, 28)


def test_fetch_errors_raise_upstream_and_drop_a_rejected_token():
    upstream = _Upstream()
    upstream.data_status = 401
    with upstream.client() as client:
        with pytest.raises(ShortInterestUpstreamError):
            fetch_finra_short_interest("AAPL", http_client=client)
        upstream.data_status = 200
        fetch_finra_short_interest("AAPL", http_client=client)

    assert upstream.count(SETTINGS.finra_token_url.split("?")[0]) == 2


def test_sync_is_idempotent_and_updates_revised_reports(db):
    upstream = _Upstream()
    with upstream.client() as client:
        assert sync_symbol_short_interest(db, "aapl", http_client=client) == 2
        upstream.finra_rows[0] = {**FINRA_ROWS[0], "currentShortPositionQuantity": 125_000_000}
        upstream.finra_rows.append(dict(FINRA_ROWS[0]))  # a duplicate date must not break the upsert
        assert sync_symbol_short_interest(db, "AAPL", http_client=client) == 2

    rows = {row.settlement_date: row for row in db.query(ShortInterestHistory).all()}
    assert len(rows) == 2
    assert rows[date(2026, 11, 28)].short_interest == 125_000_000
    assert all(row.symbol == "AAPL" and row.source == "finra" for row in rows.values())


@pytest.mark.parametrize(
    ("symbol", "queried"),
    [("BRK-B", "BRKB"), ("brk.b", "BRKB"), ("AAPL", "AAPL"), ("T.TO", "T.TO")],  # TTO is another company
)
def test_fetch_queries_share_classes_by_their_finra_symbol(symbol, queried):
    upstream = _Upstream()
    with upstream.client() as client:
        fetch_finra_short_interest(symbol, http_client=client)

    [symbol_filter] = json.loads(upstream.requests[-1].read())["compareFilters"]
    assert symbol_filter["fieldValue"] == queried


def test_sync_stores_share_classes_under_the_app_symbol(db):
    upstream = _Upstream()
    upstream.finra_rows = [{**FINRA_ROWS[0], "symbolCode": "BRKB"}]
    with upstream.client() as client:
        assert sync_symbol_short_interest(db, "BRK-B", http_client=client) == 1

    assert [row.symbol for row in db.query(ShortInterestHistory)] == ["BRK-B"]
    assert get_symbol_short_interest(db, "BRK-B").summary.short_interest == 120_000_000


# --- SEC fails-to-deliver -----------------------------------------------------


def test_sec_ftd_url_validates_half():
    assert sec_ftd_url(2026, 3, "a") == "https://www.sec.gov/files/data/fails-deliver-data/cnsfails202603a.zip"
    with pytest.raises(ValueError):
        sec_ftd_url(2026, 3, "c")


def test_parse_aggregates_cusips_and_skips_header_trailer_and_malformed_lines():
    rows = {(row["symbol"], row["settlement_date"]): row for row in parse_sec_ftd_text(FTD_TEXT)}

    assert set(rows) == {
        ("AAPL", date(2026, 12, 1)),
        ("AAPL", date(2026, 12, 2)),
        ("MSFT", date(2026, 12, 2)),
    }
    aapl = rows[("AAPL", date(2026, 12, 1))]
    assert (aapl["quantity"], aapl["cusip"], aapl["price"]) == (2000, "037833100", 190.5)
    assert rows[("AAPL", date(2026, 12, 2))]["price"] == 191.0


def test_parse_filters_symbols_and_reads_zip():
    rows = parse_sec_ftd_zip(_zip(FTD_TEXT), symbols={"msft"})
    assert [(row["symbol"], row["quantity"]) for row in rows] == [("MSFT", 900)]


def test_ftd_sync_is_idempotent_and_sends_user_agent(db):
    upstream = _Upstream()
    with upstream.client() as client:
        assert sync_sec_ftd_period(db, 2026, 12, "a", http_client=client) == 3
        upstream.ftd_payload = _zip(FTD_TEXT.replace("|1500|", "|2500|"))
        assert sync_sec_ftd_period(db, 2026, 12, "a", symbols={"AAPL"}, http_client=client) == 2

    rows = {(row.symbol, row.settlement_date): row.quantity for row in db.query(SecFtdHistory).all()}
    assert rows == {
        ("AAPL", date(2026, 12, 1)): 3000,
        ("AAPL", date(2026, 12, 2)): 700,
        ("MSFT", date(2026, 12, 2)): 900,
    }
    assert all(r.headers["User-Agent"] == "StockScreen test@example.com" for r in upstream.requests)
    assert str(upstream.requests[0].url).endswith("cnsfails202612a.zip")


SHARE_CLASS_FTD_TEXT = "\n".join(
    [
        "20261201|084670702|BRKB|300|BERKSHIRE HATHAWAY CL B|500.00",
        "20261201|115637209|BFB|40|BROWN FORMAN CL B|30.00",
        "20261201|999999999|OTCXX|7|NOT IN THE UNIVERSE|1.00",
    ]
)


def _list_us(db, *symbols, **values):
    db.add_all(StockUniverse(symbol=symbol, market="US", **values) for symbol in symbols)
    db.commit()


@pytest.mark.parametrize(
    ("symbols", "stored"),
    [
        ({"brk-b"}, {("BRK-B", 300)}),
        (None, {("BRK-B", 300), ("BF-B", 40), ("OTCXX", 7)}),
    ],
)
def test_ftd_sync_stores_share_classes_under_the_app_symbol(db, symbols, stored):
    _list_us(db, "BRK-B", "BF-B")
    upstream = _Upstream()
    upstream.ftd_payload = _zip(SHARE_CLASS_FTD_TEXT)
    with upstream.client() as client:
        sync_sec_ftd_period(db, 2026, 12, "a", symbols=symbols, http_client=client)

    assert {(row.symbol, row.quantity) for row in db.query(SecFtdHistory)} == stored


def test_ftd_sync_resolves_a_requested_symbol_missing_from_the_universe(db):
    upstream = _Upstream()
    upstream.ftd_payload = _zip(SHARE_CLASS_FTD_TEXT)
    with upstream.client() as client:
        assert sync_sec_ftd_period(db, 2026, 12, "a", symbols={"BRK-B"}, http_client=client) == 1

    assert [point.quantity for point in get_symbol_short_interest(db, "BRK-B").ftd_history] == [300]


@pytest.mark.parametrize(
    ("symbols", "stored"),
    [(None, {"BRK-B", "OTCXX"}), ({"BF-B"}, set()), ({"BFB"}, set())],
)
def test_ftd_sync_skips_a_sec_symbol_that_two_listings_share(db, symbols, stored):
    _list_us(db, "BRK-B", "BF-B", "BFB")
    _list_us(db, "BRKB", is_active=False)  # a delisted ticker does not make BRKB ambiguous
    upstream = _Upstream()
    upstream.ftd_payload = _zip(SHARE_CLASS_FTD_TEXT)
    with upstream.client() as client:
        sync_sec_ftd_period(db, 2026, 12, "a", symbols=symbols, http_client=client)

    assert {row.symbol for row in db.query(SecFtdHistory)} == stored


def test_ftd_download_spends_the_shared_sec_edgar_budget(db, monkeypatch):
    limiter = _Limiter()
    monkeypatch.setattr(sec_8k_service, "_rate_limiter", limiter)
    upstream = _Upstream()
    with upstream.client() as client:
        sync_sec_ftd_period(db, 2026, 12, "a", http_client=client)
        monkeypatch.setattr(sec_8k_service, "_rate_limiter", _Limiter(RateLimitTimeoutError("busy")))
        with pytest.raises(ShortInterestUpstreamError):
            sync_sec_ftd_period(db, 2026, 12, "b", http_client=client)

    assert limiter.keys == ["sec_edgar:shared"]
    assert len(upstream.requests) == 1  # a busy budget sends nothing


def test_ftd_sync_refuses_without_user_agent_and_rejects_non_zip(db, monkeypatch):
    upstream = _Upstream()
    upstream.ftd_payload = b"<html>not a zip</html>"
    with upstream.client() as client:
        with pytest.raises(ShortInterestUpstreamError):
            sync_sec_ftd_period(db, 2026, 12, "b", http_client=client)
        monkeypatch.setenv("EXPOSURE_SEC_USER_AGENT", "")
        with pytest.raises(SecUserAgentMissingError):
            sync_sec_ftd_period(db, 2026, 12, "b", http_client=client)


# --- read model ---------------------------------------------------------------


def _fundamental(db, **values):
    db.add(StockFundamental(symbol="AAPL", **values))
    db.commit()


def test_summary_uses_latest_finra_report_and_shares_outstanding(db):
    with _Upstream().client() as client:
        sync_symbol_short_interest(db, "AAPL", http_client=client)
        sync_sec_ftd_period(db, 2026, 12, "a", http_client=client)
    _fundamental(db, shares_outstanding=15_000_000_000, short_float=9.9)

    result = get_symbol_short_interest(db, "aapl", ftd_limit=1)

    assert result.summary.source == "finra"
    assert result.summary.settlement_date == date(2026, 11, 28)
    assert result.summary.short_pct_shares == pytest.approx(0.8)
    assert result.summary.short_pct_basis == "shares_outstanding"
    assert (result.summary.change_shares, result.summary.days_to_cover) == (20_000_000, 2.0)
    assert [point.settlement_date for point in result.history] == [date(2026, 11, 14), date(2026, 11, 28)]
    assert [point.settlement_date for point in result.ftd_history] == [date(2026, 12, 2)]
    assert (result.finra_configured, result.sec_configured) == (True, True)


@pytest.mark.parametrize(
    ("shares_outstanding", "short_float", "expected"),
    [(None, 0.9, (0.9, "float")), (0, 0.9, (0.9, "float")), (0, None, (None, None))],
)
def test_finra_summary_names_the_float_basis_without_shares_outstanding(
    db, shares_outstanding, short_float, expected
):
    with _Upstream().client() as client:
        sync_symbol_short_interest(db, "AAPL", http_client=client)
    _fundamental(db, shares_outstanding=shares_outstanding, short_float=short_float)

    summary = get_symbol_short_interest(db, "AAPL").summary

    assert summary.source == "finra"
    assert (summary.short_pct_shares, summary.short_pct_basis) == expected


def test_summary_falls_back_to_fundamentals_snapshot_then_none(db, monkeypatch):
    empty = get_symbol_short_interest(db, "AAPL")
    _fundamental(db, short_interest=90_000_000, short_float=0.6, short_ratio=1.4)
    monkeypatch.setattr(SETTINGS, "finra_client_id", "")
    snapshot = get_symbol_short_interest(db, "AAPL")

    assert (empty.summary.source, empty.summary.short_pct_basis) == ("none", None)
    assert (empty.history, empty.ftd_history) == ([], [])
    assert snapshot.summary.model_dump() == {
        "source": "fundamentals_snapshot",
        "settlement_date": None,
        "short_interest": 90_000_000,
        "short_pct_shares": 0.6,
        "short_pct_basis": "float",
        "days_to_cover": 1.4,
        "change_shares": None,
        "change_pct": None,
    }
    assert snapshot.finra_configured is False


# --- migration ----------------------------------------------------------------


def test_migration_matches_the_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    ShortInterestHistory.__table__.to_metadata(metadata)
    SecFtdHistory.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        _run(connection, MIGRATION, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        _run(connection, MIGRATION, "downgrade")
        remaining = _tables(connection)

    assert diff == []
    assert not {"short_interest_history", "sec_ftd_history"} & remaining


def test_migration_is_on_the_single_head():
    backend_root = Path(__file__).parents[2]
    config = Config(str(backend_root / "alembic.ini"))
    config.set_main_option("script_location", str(backend_root / "alembic"))
    script = ScriptDirectory.from_config(config)
    assert len(script.get_heads()) == 1
    assert "20261221_0094" in {rev.revision for rev in script.walk_revisions()}


# --- HTTP ---------------------------------------------------------------------


@pytest_asyncio.fixture
async def client(db, monkeypatch):
    upstream = _Upstream()

    @contextmanager
    def fake_scope(_http_client):
        with upstream.client() as fake:
            yield fake

    monkeypatch.setattr(short_interest_service, "sec_client_scope", fake_scope)
    monkeypatch.setattr(sec_8k_service, "sec_client_scope", fake_scope)
    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    app.dependency_overrides[get_db] = lambda: db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        http.upstream = upstream
        yield http
    app.dependency_overrides.pop(get_db, None)


@pytest.mark.asyncio
async def test_refresh_then_get_over_http(client):
    refreshed = await client.post("/api/v1/stocks/AAPL/short-interest/refresh")
    listed = await client.get("/api/v1/stocks/AAPL/short-interest", params={"short_limit": 1})

    assert refreshed.status_code == 200
    assert len(refreshed.json()["history"]) == 2
    body = listed.json()
    assert body["symbol"] == "AAPL"
    assert body["summary"]["source"] == "finra"
    assert [point["settlement_date"] for point in body["history"]] == ["2026-11-28"]
    assert body["ftd_history"] == []


@pytest.mark.asyncio
async def test_refresh_errors_map_to_actionable_statuses(client, monkeypatch):
    client.upstream.data_status = 500
    upstream = await client.post("/api/v1/stocks/AAPL/short-interest/refresh")
    monkeypatch.setattr(SETTINGS, "finra_client_id", "")
    unconfigured = await client.post("/api/v1/stocks/AAPL/short-interest/refresh")
    listed = await client.get("/api/v1/stocks/AAPL/short-interest")

    assert upstream.status_code == 502
    assert unconfigured.status_code == 503
    assert "FINRA_CLIENT_ID" in unconfigured.json()["detail"]
    assert listed.json()["finra_configured"] is False
    assert listed.json()["summary"]["source"] == "none"


def test_base_compose_forwards_finra_credentials_to_the_backend():
    compose = yaml.safe_load((Path(__file__).parents[3] / "docker-compose.yml").read_text())
    environment = compose["services"]["backend"]["environment"]

    assert environment["FINRA_CLIENT_ID"] == "${FINRA_CLIENT_ID:-}"
    assert environment["FINRA_CLIENT_SECRET"] == "${FINRA_CLIENT_SECRET:-}"


def test_ftd_script_parses_half_month_periods():
    import argparse

    from scripts.sync_sec_ftd import parse_period

    assert parse_period("202611A") == (2026, 11, "a")
    for bad in ("2026-11a", "202613a", "202611c"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_period(bad)

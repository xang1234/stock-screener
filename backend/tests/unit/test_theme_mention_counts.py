"""AssetFeed mention counts for theme tickers, with mocked API answers."""

import asyncio
from datetime import date, timedelta

import httpx
import pytest
import requests
from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1 import theme_mention_counts
from app.config import settings
from app.database import get_db
from app.models.stock_universe import StockUniverse
from app.services import assetfeed_mentions

# Seven days that end the day before yesterday, as delayed data does.
DATES = [(date.today() - timedelta(days=offset)).isoformat() for offset in range(8, 1, -1)]
MENTIONS = [40, 35, 0, 8, 6, 30, 45]
INDEX = [60, None, 40, None, 50, 50, None]


def refused(status, code):
    return FakeResponse(status, {"success": False, "error": {"code": code, "message": "server text"}})


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body

    def json(self):
        if self._body is None:
            # What requests raises for a body that is not JSON.
            raise requests.exceptions.JSONDecodeError("not JSON", "", 0)
        return self._body


def chart(symbol, kind, values):
    return FakeResponse(200, {
        "success": True,
        "data": {
            "asset": {"class": "stock", "identifier": symbol, "name": symbol},
            "kind": kind,
            "days": 7,
            "series": [{"date": day, "value": value} for day, value in zip(DATES, values)],
        },
        "meta": None,
    })


@pytest.fixture
def calls(monkeypatch):
    made = []

    def fake_get(url, params, headers, timeout):
        made.append({"url": url, "params": params, "headers": headers})
        values = MENTIONS if params["kind"] == "mentions" else INDEX
        return chart(params["identifier"], params["kind"], values)

    monkeypatch.setattr(assetfeed_mentions.requests, "get", fake_get)
    monkeypatch.setattr(settings, "assetfeed_api_key", "test-key")
    monkeypatch.setattr(settings, "assetfeed_days", 7)
    monkeypatch.setattr(assetfeed_mentions, "_CACHE", {})
    return made


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    StockUniverse.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    symbols = ["NVDA", "AMD"] + [f"T{number:02d}" for number in range(12)]
    session.add_all([StockUniverse(symbol=symbol, market="US") for symbol in symbols])
    session.add(StockUniverse(symbol="0700.HK", market="HK"))
    session.commit()

    app = FastAPI()
    app.include_router(theme_mention_counts.router, prefix="/counts")
    async def database():
        yield session

    app.dependency_overrides[get_db] = database
    app.state.session = session
    return app


def fetch(app, path, params=None):
    async def request():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(path, params=params)
            response.raise_for_status()
            return response.json()

    return asyncio.run(request())


def get(app, symbols):
    return fetch(app, "/counts", {"symbols": symbols})


def test_a_very_large_theme_is_still_accepted(client, calls):
    others = [f"Z{number:04d}" for number in range(500)]  # about 3000 characters

    body = get(client, ",".join(["NVDA"] + others))

    assert [ticker["symbol"] for ticker in body["tickers"]] == ["NVDA"]


def test_returns_seven_delayed_days(client, calls):
    body = get(client, "nvda")

    ticker = body["tickers"][0]
    assert [row["date"] for row in ticker["mentions"]] == DATES
    assert ticker["total_mentions"] == sum(MENTIONS)
    assert body["error"] is None
    assert [call["params"] for call in calls] == [
        {"class": "stock", "identifier": "NVDA", "kind": "mentions", "days": 7},
        {"class": "stock", "identifier": "NVDA", "kind": "index", "days": 7},
    ]
    assert calls[0]["headers"]["Authorization"] == "Bearer test-key"


def test_no_database_connection_is_held_while_asking_assetfeed(client, calls, monkeypatch):
    held = []
    answer = assetfeed_mentions.requests.get

    def watch(*args, **kwargs):
        held.append(client.state.session.in_transaction())
        return answer(*args, **kwargs)

    monkeypatch.setattr(assetfeed_mentions.requests, "get", watch)

    get(client, "NVDA")

    assert held == [False, False]


def test_null_sentiment_days_are_not_zero(client, calls):
    ticker = get(client, "NVDA")["tickers"][0]

    assert ticker["sentiment"] == 50
    assert ticker["sentiment_days"] == 4


def test_only_null_days_give_no_sentiment(client, calls, monkeypatch):
    monkeypatch.setattr(
        assetfeed_mentions.requests, "get",
        lambda url, params, headers, timeout: chart(
            "NVDA", params["kind"], MENTIONS if params["kind"] == "mentions" else [None] * 7
        ),
    )

    ticker = get(client, "NVDA")["tickers"][0]

    assert ticker["sentiment"] is None
    assert ticker["sentiment_days"] == 0


def test_off_without_a_key(client, calls, monkeypatch):
    monkeypatch.setattr(settings, "assetfeed_api_key", "")

    assert fetch(client, "/counts/status") == {"enabled": False, "days": 7}
    assert get(client, "NVDA")["enabled"] is False
    assert calls == []


def test_only_us_stocks_are_requested(client, calls):
    body = get(client, "0700.HK,NVDA,UNKNOWN,NVDA")

    assert [ticker["symbol"] for ticker in body["tickers"]] == ["NVDA"]
    assert {call["params"]["identifier"] for call in calls} == {"NVDA"}


def test_one_lookup_is_limited_to_ten_tickers(client, calls):
    body = get(client, ",".join(f"T{number:02d}" for number in range(12)))

    assert len(body["tickers"]) == 10
    assert body["omitted"] == ["T10", "T11"]
    assert len(calls) == 20


def test_answers_are_cached(client, calls):
    get(client, "NVDA")
    get(client, "NVDA")

    assert len(calls) == 2


@pytest.mark.parametrize(("configured", "requested"), [(30, 30), (5, 7)])
def test_days_setting(client, calls, monkeypatch, configured, requested):
    monkeypatch.setattr(settings, "assetfeed_days", configured)

    get(client, "NVDA")

    assert {call["params"]["days"] for call in calls} == {requested}
    assert fetch(client, "/counts/status")["days"] == requested


@pytest.mark.parametrize("response", [FakeResponse(422), chart("OTHER", "mentions", MENTIONS)])
def test_unlisted_ticker_shows_no_data(client, calls, monkeypatch, response):
    monkeypatch.setattr(assetfeed_mentions.requests, "get", lambda *args, **kwargs: response)

    ticker = get(client, "NVDA")["tickers"][0]

    assert ticker["has_data"] is False
    assert ticker["total_mentions"] is None
    assert ticker["mentions"] == []


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (refused(401, "invalid_api_key"), "AssetFeed did not accept the API key. Check ASSETFEED_API_KEY."),
        (refused(401, "unauthenticated"), "AssetFeed did not accept the API key. Check ASSETFEED_API_KEY."),
        (refused(403, "tier_restricted"),
         "This AssetFeed key does not include that many days. Set ASSETFEED_DAYS to 7."),
        (refused(429, "credits_exhausted"), "This AssetFeed key has no requests left for now."),
        (refused(429, "insufficient_credits"), "This AssetFeed key has no requests left for now."),
        (refused(429, "member_limit_reached"), "This AssetFeed key has no requests left for now."),
        (refused(429, "rate_limited"), "AssetFeed got too many requests. Try again later."),
        (FakeResponse(500), "AssetFeed answered HTTP 500."),
        (FakeResponse(200), "AssetFeed sent an unreadable answer."),
        (requests.Timeout(), "AssetFeed could not be reached."),
    ],
)
def test_an_api_error_stops_the_lookup(client, calls, monkeypatch, response, message):
    made = []

    def fail(*args, **kwargs):
        made.append(1)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(assetfeed_mentions.requests, "get", fail)

    body = get(client, "NVDA,AMD")

    assert body["tickers"] == []
    assert body["error"] == message
    assert len(made) == 1

"""Optional daily mention counts for theme tickers, read from AssetFeed.

Off unless ``ASSETFEED_API_KEY`` is set. The counts are shown next to a theme;
they are not stored and do not feed theme extraction or scoring.

API reference:
https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=stock-screener
"""

from __future__ import annotations

import time

import requests

from ..config import settings

CHART_DATA_URL = "https://api.assetfeed.com/api/v2/get_chart_data"
# 7 days is the window every key includes; the other values need a key that has them.
DEFAULT_DAYS = 7
ALLOWED_DAYS = (7, 14, 30, 90)
# Each ticker costs two requests, so one lookup stays small.
MAX_SYMBOLS = 10
_TIMEOUT_SECONDS = 15
# The counts are daily, so one answer per ticker per day is enough.
_CACHE_SECONDS = 24 * 60 * 60
_CACHE: dict[tuple[str, int], tuple[float, dict]] = {}


class AssetFeedError(RuntimeError):
    """AssetFeed could not answer, for a reason that would repeat for other tickers."""


def is_enabled() -> bool:
    return bool(settings.assetfeed_api_key.strip())


def days() -> int:
    value = settings.assetfeed_days
    return value if value in ALLOWED_DAYS else DEFAULT_DAYS


def _refusal(response) -> str:
    """What to tell the user when AssetFeed does not answer with data."""
    try:
        code = response.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        code = None
    status = response.status_code
    if status == 401:
        return "AssetFeed did not accept the API key. Check ASSETFEED_API_KEY."
    if status == 403 and code == "tier_restricted":
        return "This AssetFeed key does not include that many days. Set ASSETFEED_DAYS to 7."
    if status == 403:
        return "This AssetFeed key has no access to the data right now."
    if status == 429 and code in ("rate_limited", "too_many_invalid_keys"):
        return "AssetFeed got too many requests. Try again later."
    if status == 429:
        return "This AssetFeed key has no requests left for now."
    return f"AssetFeed answered HTTP {status}."


def _series(symbol: str, kind: str) -> list[dict] | None:
    """The daily ``[{date, value}]`` rows, or None when AssetFeed has no data."""
    try:
        response = requests.get(
            CHART_DATA_URL,
            params={"class": "stock", "identifier": symbol, "kind": kind, "days": days()},
            headers={
                "Authorization": f"Bearer {settings.assetfeed_api_key.strip()}",
                "Accept": "application/json",
            },
            timeout=_TIMEOUT_SECONDS,
        )
        if response.status_code == 422:
            return None
        if response.status_code != 200:
            raise AssetFeedError(_refusal(response))
        data = response.json()["data"]
        # A ticker AssetFeed does not list can resolve to another company by name.
        if str(data["asset"]["identifier"]).upper() != symbol:
            return None
        return [{"date": row["date"], "value": row["value"]} for row in data["series"]]
    except requests.exceptions.JSONDecodeError as exc:
        # Also a RequestException, so it has to be caught before that one.
        raise AssetFeedError("AssetFeed sent an unreadable answer.") from exc
    except requests.RequestException as exc:
        raise AssetFeedError("AssetFeed could not be reached.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise AssetFeedError("AssetFeed sent an unreadable answer.") from exc


def _ticker(symbol: str) -> dict:
    cache_key = (symbol, days())
    cached = _CACHE.get(cache_key)
    if cached and time.monotonic() - cached[0] < _CACHE_SECONDS:
        return cached[1]

    mentions = _series(symbol, "mentions")
    index = _series(symbol, "index") if mentions is not None else None
    # A null day had too few posts to tell. It is left out, never counted as 0.
    known = [row["value"] for row in index or [] if row["value"] is not None]
    result = {
        "symbol": symbol,
        "has_data": mentions is not None,
        "mentions": mentions or [],
        "total_mentions": None if mentions is None else sum(row["value"] for row in mentions),
        "sentiment": round(sum(known) / len(known)) if known else None,
        "sentiment_days": len(known),
    }
    _CACHE[cache_key] = (time.monotonic(), result)
    return result


def lookup(symbols: list[str]) -> dict:
    """Counts for up to ``MAX_SYMBOLS`` tickers, stopping at the first API error."""
    tickers: list[dict] = []
    error = None
    for symbol in symbols[:MAX_SYMBOLS]:
        try:
            tickers.append(_ticker(symbol))
        except AssetFeedError as exc:
            error = str(exc)
            break
    return {"tickers": tickers, "omitted": symbols[MAX_SYMBOLS:], "error": error}

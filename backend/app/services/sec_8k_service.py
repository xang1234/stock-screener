"""Fetch a symbol's SEC Form 8-K filings and store them as classified events.

Reads EDGAR's submissions JSON (``filings.recent``), classifies each 8-K's
item codes with ``sec_8k_taxonomy`` and upserts one ``sec_8k_events`` row per
accession. Only ``POST .../sec-events/refresh`` reaches SEC; reads serve rows
already stored.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from datetime import date

import httpx
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config.exposure_settings import ExposureSettings
from app.models.sec_8k_event import Sec8kEvent
from app.schemas.sec_8k_event import (
    Sec8kEventItem,
    Sec8kEventRecord,
    Sec8kEventsResponse,
)
from app.services.company_exposure.markets.us import (
    TICKERS_EXCHANGE_URL,
    TICKERS_URL,
    parse_ticker_file,
    sec_submission_url,
    sec_ticker,
)
from app.services.rate_budget_policy import get_rate_budget_policy
from app.services.rate_limiter import RateLimitTimeoutError, RedisRateLimiter
from app.services.sec_8k_taxonomy import (
    EVENT_TYPE_LABELS,
    classify_8k_items,
    pick_primary_event,
)

EIGHT_K_FORMS = ("8-K", "8-K/A")
REQUEST_TIMEOUT_SECONDS = 30.0
_TICKER_FILE_TTL_SECONDS = 24 * 60 * 60


class SecUserAgentMissingError(RuntimeError):
    """No identifying User-Agent is configured, so SEC must not be called."""


class SecCikNotFoundError(LookupError):
    """SEC's ticker file has no CIK for the symbol."""


class SecUpstreamError(RuntimeError):
    """SEC answered with an error or a body that is not JSON."""


def get_sec_user_agent() -> str:
    return (
        ExposureSettings().sec_user_agent.strip()
        or os.getenv("SEC_EDGAR_USER_AGENT", "").strip()
    )


def build_edgar_filing_url(cik: str, accession_number: str, primary_document: str | None) -> str:
    folder = accession_number.replace("-", "")
    document = primary_document or f"{accession_number}-index.htm"
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{folder}/{document}"


_rate_limiter = RedisRateLimiter()


def pace_sec_request() -> None:
    """Spend the ``sec_edgar`` budget that company-exposure research shares.

    SEC's fair-access limit is per host, so every process that calls SEC must
    draw from one Redis key. Without Redis the limiter paces in-process.
    """
    policy = get_rate_budget_policy()
    try:
        _rate_limiter.wait(
            policy.provider_key("sec_edgar", "US"),
            policy.get_rate_interval("sec_edgar", "US"),
            timeout_s=REQUEST_TIMEOUT_SECONDS,
        )
    except RateLimitTimeoutError as exc:
        raise SecUpstreamError(f"SEC rate budget busy: {exc}") from exc


@contextmanager
def sec_client_scope(http_client: httpx.Client | None):
    if http_client is not None:
        yield http_client
        return
    with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        yield client


def _get_json(client: httpx.Client, url: str, user_agent: str) -> dict:
    pace_sec_request()
    try:
        response = client.get(
            url,
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise SecUpstreamError(f"SEC request failed for {url}: {exc}") from exc


_ticker_ciks: tuple[float, dict[str, str]] | None = None


def _ticker_cik_map(client: httpx.Client, user_agent: str) -> dict[str, str]:
    global _ticker_ciks
    if _ticker_ciks and time.monotonic() - _ticker_ciks[0] < _TICKER_FILE_TTL_SECONDS:
        return _ticker_ciks[1]
    try:
        payload = _get_json(client, TICKERS_EXCHANGE_URL, user_agent)
    except SecUpstreamError:
        payload = _get_json(client, TICKERS_URL, user_agent)
    mapping: dict[str, str] = {}
    for row in parse_ticker_file(payload):
        cik = row["cik"].strip()
        if row["ticker"] and cik.isdigit():
            mapping.setdefault(row["ticker"], cik.zfill(10))
    if mapping:
        _ticker_ciks = (time.monotonic(), mapping)
    return mapping


def resolve_symbol_cik(symbol: str, *, http_client: httpx.Client | None = None) -> str | None:
    user_agent = require_sec_user_agent()
    with sec_client_scope(http_client) as client:
        return _ticker_cik_map(client, user_agent).get(sec_ticker(symbol))


def _parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def extract_8k_rows_from_submissions(payload: dict, *, cik: str, limit: int = 25) -> list[dict]:
    """8-K rows from the submissions API's parallel ``filings.recent`` arrays, newest first."""

    recent = ((payload or {}).get("filings") or {}).get("recent") or {}
    columns = {
        name: recent.get(name) or []
        for name in ("accessionNumber", "filingDate", "reportDate", "form", "primaryDocument", "items")
    }

    def at(name: str, index: int):
        values = columns[name]
        return values[index] if index < len(values) else None

    rows: list[dict] = []
    for index, accession in enumerate(columns["accessionNumber"]):
        if len(rows) >= limit:
            break
        form = at("form", index)
        filed_date = _parse_date(at("filingDate", index))
        if form not in EIGHT_K_FORMS or not accession or filed_date is None:
            continue
        primary_document = at("primaryDocument", index) or None
        items = [code.strip() for code in (at("items", index) or "").split(",") if code.strip()]
        rows.append(
            {
                "accession_number": accession,
                "form": form,
                "filed_date": filed_date,
                "report_date": _parse_date(at("reportDate", index)),
                "primary_document": primary_document,
                "items": items,
                "filing_url": build_edgar_filing_url(cik, accession, primary_document),
            }
        )
    return rows


def require_sec_user_agent() -> str:
    user_agent = get_sec_user_agent()
    if not user_agent:
        raise SecUserAgentMissingError(
            "SEC requires an identifying User-Agent. Set EXPOSURE_SEC_USER_AGENT "
            "(or SEC_EDGAR_USER_AGENT), e.g. 'StockScreen you@example.com'."
        )
    return user_agent


def _row_values(symbol: str, cik: str, row: dict) -> dict:
    classifications = classify_8k_items(row["items"])
    primary_event_type, is_claimable = pick_primary_event(classifications)
    return {
        "symbol": symbol,
        "cik": cik,
        "accession_number": row["accession_number"],
        "form": row["form"],
        "filed_date": row["filed_date"],
        "report_date": row["report_date"],
        "primary_document": row["primary_document"],
        "filing_url": row["filing_url"],
        "item_codes": [item.item_code for item in classifications if item.item_code],
        "events": [
            {
                "item_code": item.item_code,
                "item_description": item.item_description,
                "event_type": item.event_type,
                "label": item.label,
                "claimable": item.claimable,
            }
            for item in classifications
        ],
        "primary_event_type": primary_event_type,
        "is_claimable": is_claimable,
    }


def _upsert(db: Session, symbol: str, values: list[dict]) -> list[Sec8kEvent]:
    accessions = [value["accession_number"] for value in values]
    existing = {
        event.accession_number: event
        for event in db.query(Sec8kEvent).filter(
            Sec8kEvent.symbol == symbol, Sec8kEvent.accession_number.in_(accessions)
        )
    }
    stored: list[Sec8kEvent] = []
    for value in values:
        event = existing.get(value["accession_number"])
        if event is None:
            event = Sec8kEvent(**value)
            db.add(event)
        else:
            for field, field_value in value.items():
                setattr(event, field, field_value)
        stored.append(event)
    db.commit()
    return stored


def sync_symbol_8k_events(
    db: Session,
    symbol: str,
    *,
    http_client: httpx.Client | None = None,
    limit: int = 25,
) -> list[Sec8kEvent]:
    """Fetch the symbol's recent 8-Ks from SEC and upsert them by accession.

    Raises ``SecUserAgentMissingError``, ``SecCikNotFoundError`` or
    ``SecUpstreamError``. Re-running converges on the same rows.
    """

    symbol = symbol.strip().upper()
    user_agent = require_sec_user_agent()
    with sec_client_scope(http_client) as client:
        cik = resolve_symbol_cik(symbol, http_client=client)
        if cik is None:
            raise SecCikNotFoundError(f"No SEC CIK found for {symbol}")
        payload = _get_json(client, sec_submission_url(cik), user_agent)

    rows = extract_8k_rows_from_submissions(payload, cik=cik, limit=limit)
    values = [_row_values(symbol, cik, row) for row in rows]
    try:
        return _upsert(db, symbol, values)
    except IntegrityError:
        # A concurrent refresh inserted the same accession first; the second
        # pass finds its rows and updates them instead.
        db.rollback()
        return _upsert(db, symbol, values)


def _record(event: Sec8kEvent) -> Sec8kEventRecord:
    return Sec8kEventRecord(
        accession_number=event.accession_number,
        form=event.form,
        filed_date=event.filed_date,
        report_date=event.report_date,
        primary_document=event.primary_document,
        filing_url=event.filing_url,
        item_codes=list(event.item_codes or []),
        events=[Sec8kEventItem(**item) for item in event.events or []],
        primary_event_type=event.primary_event_type,
        primary_label=EVENT_TYPE_LABELS.get(event.primary_event_type, event.primary_event_type),
        is_claimable=event.is_claimable,
    )


def get_symbol_8k_events(
    db: Session,
    symbol: str,
    *,
    limit: int = 20,
    include_boilerplate: bool = False,
) -> Sec8kEventsResponse:
    symbol = symbol.strip().upper()
    query = db.query(Sec8kEvent).filter(Sec8kEvent.symbol == symbol)
    if not include_boilerplate:
        query = query.filter(Sec8kEvent.is_claimable.is_(True))
    total = query.with_entities(func.count(Sec8kEvent.id)).scalar() or 0
    events = (
        query.order_by(Sec8kEvent.filed_date.desc(), Sec8kEvent.accession_number.desc())
        .limit(limit)
        .all()
    )
    return Sec8kEventsResponse(
        symbol=symbol,
        configured=bool(get_sec_user_agent()),
        total=total,
        events=[_record(event) for event in events],
    )

"""US short interest (FINRA consolidatedShortInterest) and SEC fails-to-deliver.

Only the refresh/sync functions reach FINRA or SEC; reads serve stored rows
plus the ``stock_fundamentals`` short-interest snapshot as a fallback.
"""

from __future__ import annotations

import io
import logging
import time
import zipfile
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta

import httpx
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.domain.markets.symbol_suffixes import market_symbol_suffix_registry
from app.models.short_interest import SecFtdHistory, ShortInterestHistory
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.schemas.short_interest import (
    SecFtdPoint,
    ShortInterestPoint,
    ShortInterestResponse,
    ShortInterestSummary,
)
from app.services.sec_8k_service import (
    SecUpstreamError,
    get_sec_user_agent,
    pace_sec_request,
    require_sec_user_agent,
    sec_client_scope,
)

logger = logging.getLogger(__name__)

_TOKEN_SAFETY_MARGIN_SECONDS = 60
_DAYS_PER_REPORT = 16  # FINRA settles short interest twice a month
_KEY_COLUMNS = ("symbol", "settlement_date")


class FinraCredentialsMissingError(RuntimeError):
    """FINRA_CLIENT_ID / FINRA_CLIENT_SECRET are not set, so FINRA must not be called."""


class ShortInterestUpstreamError(RuntimeError):
    """FINRA or SEC answered with an error or a body that cannot be parsed."""


def is_finra_configured() -> bool:
    return bool(settings.finra_client_id.strip() and settings.finra_client_secret.strip())


def _int(value) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def finra_symbol(symbol: str) -> str:
    """The FINRA and SEC fails-to-deliver spelling: share classes lose their separator (``BRK-B`` is ``BRKB``)."""
    symbol = symbol.strip().upper()
    if market_symbol_suffix_registry.market_for_symbol(symbol):
        return symbol  # a foreign listing: T.TO must not become the US ticker TTO
    return symbol.replace("-", "").replace(".", "")


def _upsert(db: Session, model, rows: list[dict]) -> int:
    """Insert or update rows on (symbol, settlement_date); re-running converges."""
    if not rows:
        return 0
    insert = postgresql_insert if db.get_bind().dialect.name == "postgresql" else sqlite_insert
    statement = insert(model)
    update = {column: statement.excluded[column] for column in rows[0] if column not in _KEY_COLUMNS}
    update["updated_at"] = func.now()
    db.execute(statement.on_conflict_do_update(index_elements=_KEY_COLUMNS, set_=update), rows)
    db.commit()
    return len(rows)


# --- FINRA ----------------------------------------------------------------------

# ponytail: process-local token cache; each worker process fetches its own token.
_token_cache: tuple[str, float] | None = None


def get_finra_access_token(http_client: httpx.Client | None = None) -> str:
    global _token_cache
    if not is_finra_configured():
        raise FinraCredentialsMissingError(
            "FINRA short interest needs API credentials. Set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET."
        )
    if _token_cache and time.monotonic() < _token_cache[1]:
        return _token_cache[0]
    with sec_client_scope(http_client) as client:
        try:
            response = client.post(
                settings.finra_token_url,
                auth=(settings.finra_client_id.strip(), settings.finra_client_secret.strip()),
            )
            response.raise_for_status()
            payload = response.json()
            token = payload["access_token"]
            expires_in = float(payload.get("expires_in") or 0)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise ShortInterestUpstreamError(f"FINRA token request failed: {exc}") from exc
    _token_cache = (token, time.monotonic() + max(expires_in - _TOKEN_SAFETY_MARGIN_SECONDS, 0))
    return token


def _finra_row(record) -> dict | None:
    if not isinstance(record, dict):
        return None
    short_interest = _int(record.get("currentShortPositionQuantity"))
    try:
        settlement_date = date.fromisoformat(str(record.get("settlementDate"))[:10])
    except ValueError:
        return None
    if short_interest is None:
        return None
    return {
        "settlement_date": settlement_date,
        "short_interest": short_interest,
        "previous_short_interest": _int(record.get("previousShortPositionQuantity")),
        "change_shares": _int(record.get("changePreviousNumber")),
        "change_pct": _float(record.get("changePercent")),
        "avg_daily_volume": _int(record.get("averageDailyVolumeQuantity")),
        "days_to_cover": _float(record.get("daysToCoverQuantity")),
    }


def fetch_finra_short_interest(
    symbol: str,
    *,
    limit: int = 24,
    http_client: httpx.Client | None = None,
    today: date | None = None,
) -> list[dict]:
    """The symbol's latest FINRA short-interest reports, newest first."""
    global _token_cache
    end = today or datetime.now(UTC).date()
    # FINRA refuses sortFields unless every partition key is filtered, and returns
    # reports oldest first, so ask for a window that holds `limit` reports and sort here.
    start = end - timedelta(days=_DAYS_PER_REPORT * (limit + 1))
    body = {
        "compareFilters": [
            {"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": finra_symbol(symbol)}
        ],
        "dateRangeFilters": [
            {"fieldName": "settlementDate", "startDate": start.isoformat(), "endDate": end.isoformat()}
        ],
        "limit": 2 * limit + 10,
    }
    with sec_client_scope(http_client) as client:
        token = get_finra_access_token(client)
        try:
            response = client.post(
                settings.finra_short_interest_url,
                json=body,
                headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            )
            if response.status_code == 401:
                _token_cache = None  # an expired or revoked token; the next call fetches a new one
            response.raise_for_status()
            records = response.json() if response.content else []
        except (httpx.HTTPError, ValueError) as exc:
            raise ShortInterestUpstreamError(f"FINRA short interest request failed: {exc}") from exc
    if not isinstance(records, list):
        raise ShortInterestUpstreamError("FINRA short interest response is not a list")
    rows = [row for row in map(_finra_row, records) if row is not None]
    return sorted(rows, key=lambda row: row["settlement_date"], reverse=True)[:limit]


def sync_symbol_short_interest(
    db: Session, symbol: str, *, limit: int = 24, http_client: httpx.Client | None = None
) -> int:
    """Fetch the symbol's FINRA reports and upsert them. Returns the rows written."""
    symbol = symbol.strip().upper()
    by_date: dict[date, dict] = {}
    for row in fetch_finra_short_interest(symbol, limit=limit, http_client=http_client):
        # One row per date: Postgres refuses ON CONFLICT updating the same row twice.
        by_date.setdefault(row["settlement_date"], {"symbol": symbol, "source": "finra", **row})
    return _upsert(db, ShortInterestHistory, list(by_date.values()))


# --- SEC fails-to-deliver -----------------------------------------------------


def sec_ftd_url(year: int, month: int, half: str) -> str:
    if half not in ("a", "b"):
        raise ValueError(f"half must be 'a' or 'b', got {half!r}")
    return (
        "https://www.sec.gov/files/data/fails-deliver-data/"
        f"cnsfails{year:04d}{month:02d}{half}.zip"
    )


def _app_symbols_by_sec_symbol(symbols: Iterable[str]) -> dict[str, str | None]:
    """App symbol per SEC spelling, or None where several app symbols share one."""
    resolved: dict[str, str | None] = {}
    for symbol in {symbol.strip().upper() for symbol in symbols}:
        key = finra_symbol(symbol)
        if key in resolved:
            logger.warning("SEC symbol %s matches several listed symbols; skipping its fails-to-deliver", key)
        resolved[key] = None if key in resolved else symbol
    return resolved


def parse_sec_ftd_text(
    text: str, *, symbols: set[str] | None = None, listed: Iterable[str] = ()
) -> list[dict]:
    """Rows of ``SETTLEMENT DATE|CUSIP|SYMBOL|QUANTITY (FAILS)|DESCRIPTION|PRICE``.

    Skips the header, trailer and malformed lines, and sums the quantity when a
    symbol fails under several CUSIPs on one date. SEC writes BRK-B as BRKB, so
    rows take the app symbol found among ``symbols`` and ``listed``. A SEC symbol
    that matches several is skipped; one that matches none is kept as SEC wrote it.
    """
    wanted = {symbol.strip().upper() for symbol in symbols} if symbols is not None else None
    app_symbols = _app_symbols_by_sec_symbol({*listed, *(symbols or ())})
    rows: dict[tuple[str, date], dict] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 6:
            continue
        raw_date, cusip, symbol, raw_quantity = parts[:4]
        symbol = app_symbols.get(finra_symbol(symbol), symbol.upper())
        quantity = int(raw_quantity) if raw_quantity.isdigit() else None
        try:
            settlement_date = date.fromisoformat(raw_date)  # Python 3.11+ reads YYYYMMDD
        except ValueError:
            continue
        if not symbol or quantity is None or (wanted is not None and symbol not in wanted):
            continue
        key = (symbol, settlement_date)
        if key in rows:
            rows[key]["quantity"] += quantity
            continue
        rows[key] = {
            "symbol": symbol,
            "settlement_date": settlement_date,
            "cusip": cusip or None,
            "quantity": quantity,
            "price": _float(parts[-1]),
        }
    return list(rows.values())


def parse_sec_ftd_zip(
    payload: bytes, *, symbols: set[str] | None = None, listed: Iterable[str] = ()
) -> list[dict]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        text = archive.read(archive.namelist()[0]).decode("latin-1")
    return parse_sec_ftd_text(text, symbols=symbols, listed=listed)


def sync_sec_ftd_period(
    db: Session,
    year: int,
    month: int,
    half: str,
    *,
    symbols: set[str] | None = None,
    http_client: httpx.Client | None = None,
) -> int:
    """Download one half-month SEC fails-to-deliver file and upsert its rows."""
    url = sec_ftd_url(year, month, half)
    user_agent = require_sec_user_agent()
    with sec_client_scope(http_client) as client:
        try:
            pace_sec_request()
            response = client.get(url, headers={"User-Agent": user_agent})
            response.raise_for_status()
            # The whole active universe, even for a few symbols: only it shows that two share a SEC spelling.
            listed = db.scalars(
                select(StockUniverse.symbol).where(StockUniverse.market == "US", StockUniverse.is_active.is_(True))
            )
            rows = parse_sec_ftd_zip(response.content, symbols=symbols, listed=listed)
        except (SecUpstreamError, httpx.HTTPError, zipfile.BadZipFile, IndexError) as exc:
            raise ShortInterestUpstreamError(f"SEC fails-to-deliver download failed for {url}: {exc}") from exc
    return _upsert(db, SecFtdHistory, rows)


# --- read model -----------------------------------------------------------------


def _latest(db: Session, model, symbol: str, limit: int) -> list:
    rows = (
        db.query(model)
        .filter(model.symbol == symbol)
        .order_by(model.settlement_date.desc())
        .limit(limit)
        .all()
    )
    return rows[::-1]  # oldest first, for charting


def short_interest_summary(
    latest: ShortInterestHistory | None, fundamental: StockFundamental | None
) -> ShortInterestSummary:
    shares = fundamental.shares_outstanding if fundamental else None
    short_float = fundamental.short_float if fundamental else None
    pct, basis = short_float, "float" if short_float is not None else None
    if latest is not None:
        if shares and shares > 0:
            pct, basis = latest.short_interest / shares * 100, "shares_outstanding"
        return ShortInterestSummary(
            source="finra",
            settlement_date=latest.settlement_date,
            short_interest=latest.short_interest,
            short_pct_shares=pct,
            short_pct_basis=basis,
            days_to_cover=latest.days_to_cover,
            change_shares=latest.change_shares,
            change_pct=latest.change_pct,
        )
    if fundamental is None or all(
        value is None for value in (fundamental.short_interest, short_float, fundamental.short_ratio)
    ):
        return ShortInterestSummary(source="none")
    return ShortInterestSummary(
        source="fundamentals_snapshot",
        short_interest=fundamental.short_interest,
        short_pct_shares=pct,
        short_pct_basis=basis,
        days_to_cover=fundamental.short_ratio,
    )


def get_symbol_short_interest(
    db: Session, symbol: str, *, short_limit: int = 24, ftd_limit: int = 60
) -> ShortInterestResponse:
    symbol = symbol.strip().upper()
    history = _latest(db, ShortInterestHistory, symbol, short_limit)
    ftd = _latest(db, SecFtdHistory, symbol, ftd_limit)
    fundamental = db.query(StockFundamental).filter(StockFundamental.symbol == symbol).first()
    return ShortInterestResponse(
        symbol=symbol,
        finra_configured=is_finra_configured(),
        sec_configured=bool(get_sec_user_agent()),
        summary=short_interest_summary(history[-1] if history else None, fundamental),
        history=[ShortInterestPoint.model_validate(row, from_attributes=True) for row in history],
        ftd_history=[SecFtdPoint.model_validate(row, from_attributes=True) for row in ftd],
    )

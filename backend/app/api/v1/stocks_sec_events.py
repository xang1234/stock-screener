"""SEC Form 8-K material events for a stock (kept out of the already-large stocks.py)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ...database import get_db
from ...schemas.sec_8k_event import Sec8kEventsResponse
from ...services.sec_8k_service import (
    SecCikNotFoundError,
    SecUpstreamError,
    SecUserAgentMissingError,
    get_symbol_8k_events,
    sync_symbol_8k_events,
)
from ...services.symbol_format import require_valid_symbol

logger = logging.getLogger(__name__)
router = APIRouter()
DEFAULT_RESPONSE_LIMIT = 20


@router.get("/{symbol}/sec-events", response_model=Sec8kEventsResponse)
def get_sec_events(
    symbol: str = Depends(require_valid_symbol),
    limit: int = Query(DEFAULT_RESPONSE_LIMIT, ge=1, le=100),
    include_boilerplate: bool = False,
    db: Session = Depends(get_db),
):
    """Stored 8-K events, newest first. Exhibit-only (Item 9.01) filings are hidden by default."""
    return get_symbol_8k_events(db, symbol, limit=limit, include_boilerplate=include_boilerplate)


@router.post("/{symbol}/sec-events/refresh", response_model=Sec8kEventsResponse)
def refresh_sec_events(
    symbol: str = Depends(require_valid_symbol),
    limit: int = Query(25, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """Fetch the symbol's recent 8-Ks from SEC EDGAR, store them, and return the stored list."""
    try:
        sync_symbol_8k_events(db, symbol, limit=limit)
    except SecUserAgentMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except SecCikNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SecUpstreamError as exc:
        logger.warning("SEC 8-K refresh failed for %s: %s", symbol, exc)
        raise HTTPException(status_code=502, detail="SEC EDGAR request failed; try again later.") from exc
    return get_symbol_8k_events(db, symbol, limit=DEFAULT_RESPONSE_LIMIT)

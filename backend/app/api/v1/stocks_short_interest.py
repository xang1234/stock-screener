"""Short interest (FINRA) and fails-to-deliver (SEC) for a stock (kept out of the already-large stocks.py)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ...database import get_db
from ...schemas.short_interest import ShortInterestResponse
from ...services.short_interest_service import (
    FinraCredentialsMissingError,
    ShortInterestUpstreamError,
    get_symbol_short_interest,
    sync_symbol_short_interest,
)
from ...services.symbol_format import require_valid_symbol

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/{symbol}/short-interest", response_model=ShortInterestResponse)
def get_short_interest(
    symbol: str = Depends(require_valid_symbol),
    short_limit: int = Query(24, ge=1, le=120),
    ftd_limit: int = Query(60, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """Stored FINRA short-interest reports and SEC fails-to-deliver, oldest first."""
    return get_symbol_short_interest(db, symbol, short_limit=short_limit, ftd_limit=ftd_limit)


@router.post("/{symbol}/short-interest/refresh", response_model=ShortInterestResponse)
def refresh_short_interest(
    symbol: str = Depends(require_valid_symbol),
    limit: int = Query(24, ge=1, le=120),
    db: Session = Depends(get_db),
):
    """Fetch the symbol's latest FINRA short-interest reports, store them, and return the stored view."""
    try:
        sync_symbol_short_interest(db, symbol, limit=limit)
    except FinraCredentialsMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ShortInterestUpstreamError as exc:
        logger.warning("FINRA short interest refresh failed for %s: %s", symbol, exc)
        raise HTTPException(status_code=502, detail="FINRA request failed; try again later.") from exc
    return get_symbol_short_interest(db, symbol, short_limit=limit)

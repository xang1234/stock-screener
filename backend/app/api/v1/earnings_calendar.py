"""Weekly earnings calendar endpoint."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...database import get_db
from ...schemas.earnings_calendar import EarningsCalendarResponse
from ...services.earnings_calendar_service import get_weekly_earnings_calendar

router = APIRouter()


@router.get("/weekly", response_model=EarningsCalendarResponse)
def weekly_earnings_calendar(
    week_start: date | None = Query(None, description="Any date in the week; weekends roll to the next week"),
    market: str | None = Query(None, max_length=8, description="Market code, or ALL"),
    watchlist_id: int | None = Query(None),
    watchlists_only: bool = Query(False),
    search: str | None = Query(None, max_length=100),
    min_market_cap_usd: int | None = Query(None, ge=0),
    limit_per_day: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> EarningsCalendarResponse:
    return get_weekly_earnings_calendar(
        db,
        week_start=week_start,
        market=market,
        watchlist_id=watchlist_id,
        watchlists_only=watchlists_only,
        search=search,
        min_market_cap_usd=min_market_cap_usd,
        limit_per_day=limit_per_day,
    )

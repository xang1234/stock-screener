"""Short interest (FINRA) and fails-to-deliver (SEC) for one stock."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel


class ShortInterestPoint(BaseModel):
    settlement_date: date
    short_interest: int
    previous_short_interest: int | None = None
    change_shares: int | None = None
    change_pct: float | None = None
    avg_daily_volume: int | None = None
    days_to_cover: float | None = None


class SecFtdPoint(BaseModel):
    settlement_date: date
    quantity: int
    price: float | None = None


class ShortInterestSummary(BaseModel):
    source: Literal["finra", "fundamentals_snapshot", "none"]
    settlement_date: date | None = None
    short_interest: int | None = None
    short_pct_shares: float | None = None
    # What short_pct_shares divides by: the fundamentals fallback is a share of float.
    short_pct_basis: Literal["shares_outstanding", "float"] | None = None
    days_to_cover: float | None = None
    change_shares: int | None = None
    change_pct: float | None = None


class ShortInterestResponse(BaseModel):
    symbol: str
    finra_configured: bool
    sec_configured: bool
    summary: ShortInterestSummary
    history: list[ShortInterestPoint]
    ftd_history: list[SecFtdPoint]

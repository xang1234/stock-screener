"""Response shapes for the weekly earnings calendar."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, Field


class EarningsCalendarEntry(BaseModel):
    symbol: str
    name: str | None = None
    market: str
    earnings_date: dt.date
    market_cap: int | None = None
    market_cap_usd: int | None = None
    currency: str = "USD"
    sector: str | None = None
    industry: str | None = None
    eps_next_q: float | None = None
    eps_growth_quarterly: float | None = None
    sales_growth_qq: float | None = None
    eps_rating: int | None = None
    last_surprise_pct: float | None = None
    watchlist_ids: list[int] = Field(default_factory=list)
    watchlist_names: list[str] = Field(default_factory=list)
    event_calendar_as_of_date: dt.date | None = None


class EarningsCalendarDay(BaseModel):
    date: dt.date
    weekday: str
    count: int
    entries: list[EarningsCalendarEntry]


class EarningsCalendarResponse(BaseModel):
    week_start: dt.date
    week_end: dt.date
    market: str | None = None
    watchlist_id: int | None = None
    watchlists_only: bool = False
    total: int
    truncated: bool = False
    days: list[EarningsCalendarDay]

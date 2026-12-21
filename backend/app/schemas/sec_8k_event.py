"""Response schemas for SEC 8-K material events."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel


class Sec8kEventItem(BaseModel):
    item_code: str | None = None
    item_description: str | None = None
    event_type: str
    label: str
    claimable: bool


class Sec8kEventRecord(BaseModel):
    accession_number: str
    form: str
    filed_date: date
    report_date: date | None = None
    primary_document: str | None = None
    filing_url: str
    item_codes: list[str]
    events: list[Sec8kEventItem]
    primary_event_type: str
    primary_label: str
    is_claimable: bool


class Sec8kEventsResponse(BaseModel):
    symbol: str
    # False when no SEC User-Agent is set, so a refresh cannot run.
    configured: bool
    total: int
    events: list[Sec8kEventRecord]

"""SEC Form 8-K filings classified into material-event types."""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from ..database import Base
from .types import JsonColumn


class Sec8kEvent(Base):
    """One 8-K or 8-K/A filing for a symbol (see ``services/sec_8k_taxonomy.py``)."""

    __tablename__ = "sec_8k_events"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    cik = Column(String(10), nullable=False, index=True)
    accession_number = Column(String(32), nullable=False)
    form = Column(String(16), nullable=False, default="8-K")
    filed_date = Column(Date, nullable=False, index=True)
    report_date = Column(Date, nullable=True)
    primary_document = Column(String(255), nullable=True)
    filing_url = Column(String(512), nullable=False)
    item_codes = Column(JsonColumn, nullable=False)
    # [{item_code, item_description, event_type, label, claimable}, ...]
    events = Column(JsonColumn, nullable=False)
    primary_event_type = Column(String(40), nullable=False, index=True)
    is_claimable = Column(Boolean, nullable=False, default=True, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        UniqueConstraint("symbol", "accession_number", name="uix_sec_8k_symbol_accession"),
        Index("idx_sec_8k_symbol_filed", "symbol", "filed_date"),
    )

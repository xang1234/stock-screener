"""Chained theme basket state per theme, market and session close.

A cache, not evidence: every value derives from theme history, prices, scans
and the calendar, so a later run may rewrite a row whose inputs arrived late.
``calc_version`` keeps methodologies apart.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Uuid,
    func,
)

from ..database import Base


class EconomicThemeBasketSession(Base):
    __tablename__ = "economic_theme_basket_sessions"

    # The ID as published in the generation in force, never a later canonical one.
    economic_theme_id = Column(Uuid(as_uuid=True), primary_key=True)
    market = Column(String(16), primary_key=True)
    calc_version = Column(String(40), primary_key=True)
    session_date = Column(Date, primary_key=True)
    # The publication whose members the basket held at this close, and the
    # session it was bought at.
    generation_id = Column(Uuid(as_uuid=True), nullable=False)
    entry_date = Column(Date, nullable=False)
    benchmark_symbol = Column(String(32), nullable=False)
    benchmark_close = Column(Float)
    eligible_count = Column(Integer, nullable=False)
    priced_count = Column(Integer, nullable=False)
    # Basket value over its entry value; on a rebalance session, exit_growth is
    # the outgoing basket's, so a chain can cross the rebalance.
    segment_growth = Column(Float)
    exit_growth = Column(Float)
    reason = Column(String(64))
    returns = Column(JSON, nullable=False)
    breadth = Column(JSON, nullable=False)
    breadth_change = Column(JSON, nullable=False)
    scan_id = Column(String(64))
    computed_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index(
            "ix_economic_theme_basket_sessions_market_session",
            "market",
            "calc_version",
            "session_date",
        ),
    )

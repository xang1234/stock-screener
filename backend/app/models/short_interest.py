"""US short-interest reports (FINRA) and SEC fails-to-deliver, one row per symbol and settlement date."""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from ..database import Base


class ShortInterestHistory(Base):
    """One bi-monthly FINRA short-interest report for a symbol."""

    __tablename__ = "short_interest_history"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    settlement_date = Column(Date, nullable=False, index=True)
    short_interest = Column(BigInteger, nullable=False)
    previous_short_interest = Column(BigInteger, nullable=True)
    change_shares = Column(BigInteger, nullable=True)
    change_pct = Column(Float, nullable=True)
    avg_daily_volume = Column(BigInteger, nullable=True)
    days_to_cover = Column(Float, nullable=True)
    source = Column(String(32), nullable=False, default="finra")
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        UniqueConstraint("symbol", "settlement_date", name="uix_short_interest_symbol_date"),
        Index("idx_short_interest_symbol_date", "symbol", "settlement_date"),
    )


class SecFtdHistory(Base):
    """Fails-to-deliver shares for a symbol on one settlement date (SEC cnsfails files)."""

    __tablename__ = "sec_ftd_history"

    id = Column(Integer, primary_key=True, index=True)
    symbol = Column(String(20), nullable=False, index=True)
    settlement_date = Column(Date, nullable=False, index=True)
    cusip = Column(String(16), nullable=True)
    quantity = Column(BigInteger, nullable=False)
    price = Column(Float, nullable=True)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        UniqueConstraint("symbol", "settlement_date", name="uix_sec_ftd_symbol_date"),
        Index("idx_sec_ftd_symbol_date", "symbol", "settlement_date"),
    )

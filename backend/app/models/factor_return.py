"""Daily factor returns by market, in decimal fractions (Ken French for US)."""

from sqlalchemy import Column, Date, DateTime, Float, String

from ..database import Base


class FactorReturn(Base):
    __tablename__ = "factor_returns"

    market = Column(String(8), primary_key=True)
    date = Column(Date, primary_key=True)
    mkt_rf = Column(Float)
    smb = Column(Float)
    # The three-factor file's SMB, which FF3 and Carhart use; smb is the five-factor one.
    smb3 = Column(Float)
    hml = Column(Float)
    rmw = Column(Float)
    cma = Column(Float)
    mom = Column(Float)
    rf = Column(Float)
    source = Column(String(64), nullable=False)
    fetched_at = Column(DateTime(timezone=True), nullable=False)

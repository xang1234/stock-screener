from __future__ import annotations

from sqlalchemy import Column, DateTime, Index, Integer, SmallInteger, String, Uuid

from ..database import Base


class ThemeEvent(Base):
    __tablename__ = "theme_events"

    event_id = Column(Uuid(as_uuid=True), primary_key=True)
    schema_version = Column(SmallInteger, nullable=False)
    session_id = Column(Uuid(as_uuid=True), nullable=False)
    occurred_at = Column(DateTime(timezone=True), nullable=False)
    received_at = Column(DateTime(timezone=True), nullable=False)
    event = Column(String(24), nullable=False)
    surface = Column(String(16), nullable=False)
    assignment = Column(String(16), nullable=False)
    stage = Column(String(16), nullable=False)
    release = Column(String(40), nullable=False)
    environment = Column(String(16), nullable=False)
    device_key = Column(Uuid(as_uuid=True))
    generation_id = Column(Uuid(as_uuid=True))
    theme_id = Column(Uuid(as_uuid=True))
    market = Column(String(8))
    correlation_id = Column(Uuid(as_uuid=True))
    reason = Column(String(24))
    eligible_count = Column(Integer)
    duration_ms = Column(Integer)

    __table_args__ = (
        Index("ix_theme_events_occurred_at", "occurred_at"),
        Index("ix_theme_events_session_id", "session_id"),
    )

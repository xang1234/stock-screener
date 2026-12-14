"""Immutable point-in-time history of published Economic Theme generations.

One generation row per captured publication and one observation row per theme
in it, copied from the verified sealed bundle, plus each theme's per-market
price summary taken at publication. No table has a foreign key to the serving
tables: storage GC may prune a generation, its history stays.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
    func,
)

from ..database import Base


class EconomicThemeHistoryGeneration(Base):
    __tablename__ = "economic_theme_history_generations"

    generation_id = Column(Uuid(as_uuid=True), primary_key=True)
    # The serving generation at this one's cutoff, which was the previously
    # published one. A parent that was never captured marks a gap.
    parent_generation_id = Column(Uuid(as_uuid=True))
    # Release: when readers could first see it. Queries filter on this.
    published_at = Column(DateTime(timezone=True), nullable=False)
    authority_mode = Column(String(16), nullable=False)
    # Observation date of the metrics, distinct from release.
    metrics_as_of = Column(DateTime(timezone=True))
    metrics_formula_version = Column(String(120))
    metrics_revision_id = Column(Uuid(as_uuid=True), nullable=False)
    taxonomy_version_id = Column(Uuid(as_uuid=True), nullable=False)
    manifest_hash = Column(String(128), nullable=False)
    bundle_hash = Column(String(128), nullable=False)
    ranking_cohorts = Column(JSON, nullable=False)
    redirects = Column(JSON, nullable=False)
    theme_count = Column(Integer, nullable=False)
    capture_source = Column(String(16), nullable=False)
    captured_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_economic_theme_history_generations_published_at", "published_at"),
    )


class EconomicThemeHistoryObservation(Base):
    __tablename__ = "economic_theme_history_observations"

    generation_id = Column(
        Uuid(as_uuid=True),
        ForeignKey(
            "economic_theme_history_generations.generation_id", ondelete="CASCADE"
        ),
        primary_key=True,
    )
    # The ID as published in that generation, never today's canonical one.
    economic_theme_id = Column(Uuid(as_uuid=True), primary_key=True)
    display_name = Column(Text)
    lifecycle = Column(String(40))
    rankings = Column(JSON, nullable=False)
    members = Column(JSON, nullable=False)
    unresolved_exposure_count = Column(Integer, nullable=False)
    source_refs = Column(JSON, nullable=False)
    relationships = Column(JSON, nullable=False)

    __table_args__ = (
        Index("ix_economic_theme_history_observations_theme", "economic_theme_id"),
    )


class EconomicThemeHistoryGap(Base):
    __tablename__ = "economic_theme_history_gaps"

    generation_id = Column(Uuid(as_uuid=True), primary_key=True)
    published_at = Column(DateTime(timezone=True), nullable=False)
    reason = Column(String(120), nullable=False)
    recorded_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        Index("ix_economic_theme_history_gaps_published_at", "published_at"),
    )


class EconomicThemeMarketSummary(Base):
    """One theme's price check in one market, computed when its generation published.

    The key leads with (generation, market), so a list read is one index range.
    """

    __tablename__ = "economic_theme_market_summaries"

    generation_id = Column(Uuid(as_uuid=True), primary_key=True)
    market = Column(String(16), primary_key=True)
    economic_theme_id = Column(Uuid(as_uuid=True), primary_key=True)
    as_of_date = Column(Date)
    benchmark_symbol = Column(String(32))
    eligible_count = Column(Integer, nullable=False)
    priced_count = Column(Integer, nullable=False)
    single_stock = Column(Boolean, nullable=False)
    rel_return_5d = Column(Float)
    rel_return_21d = Column(Float)
    rel_return_63d = Column(Float)
    median_rs_rating = Column(Float)
    scan_id = Column(String(64))
    scan_is_stale = Column(Boolean)
    reason = Column(String(64))
    computed_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

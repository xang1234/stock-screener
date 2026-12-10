"""
Feature Store SQLAlchemy models.

Stores pre-computed daily screening snapshots decoupled from individual scans.
Uses a pointer-based atomic publishing pattern: compute a new FeatureRun,
populate StockFeatureDaily rows, then atomically swap FeatureRunPointer
to make the new data visible to readers.

Tables:
    feature_runs              — One row per screening computation
    feature_run_universe_symbols — Symbols included in each run
    stock_feature_daily       — Per-symbol screening scores
    feature_run_pointers      — Atomic publish pointers (e.g. 'latest_published')
"""
import math

from sqlalchemy import (
    Boolean, Column, Integer, Float, Text, Date, DateTime, JSON,
    ForeignKey, Index, cast, event, false, inspect,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import deferred, relationship
from sqlalchemy.orm.attributes import flag_modified

from app.database import Base
from app.infra.serialization import convert_numpy_types, vcp_num_bases_from_details


class FeatureRun(Base):
    """A single screening computation run."""

    __tablename__ = "feature_runs"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    as_of_date = Column(Date, nullable=False, index=True)
    run_type = Column(Text, nullable=False)  # daily_snapshot / backfill / manual
    status = Column(Text, nullable=False, index=True)  # running / completed / failed / quarantined / published
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)
    published_at = Column(DateTime(timezone=True), nullable=True)
    code_version = Column(Text, nullable=True)
    universe_hash = Column(Text, nullable=True)
    input_hash = Column(Text, nullable=True)
    config_json = Column(JSON, nullable=True)
    correlation_id = Column(Text, nullable=True, index=True)
    stats_json = Column(JSON, nullable=True)
    warnings_json = Column(JSON, nullable=True)

    # Relationships
    universe_symbols = relationship(
        "FeatureRunUniverseSymbol",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    features = relationship(
        "StockFeatureDaily",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        Index("ix_feature_runs_date_status", "as_of_date", "status"),
        Index(
            "ix_feature_runs_exact_lookup",
            "status",
            "universe_hash",
            "input_hash",
            "published_at",
        ),
    )


class FeatureRunUniverseSymbol(Base):
    """Symbol included in a feature run's universe."""

    __tablename__ = "feature_run_universe_symbols"

    run_id = Column(
        Integer,
        ForeignKey("feature_runs.id", ondelete="CASCADE"),
        primary_key=True,
        index=True,
    )
    symbol = Column(Text, nullable=False, primary_key=True, index=True)

    # Relationships
    run = relationship("FeatureRun", back_populates="universe_symbols")


class StockFeatureDaily(Base):
    """Pre-computed screening scores for a single stock on a single day."""

    __tablename__ = "stock_feature_daily"

    # No index of its own: the primary key (run_id, symbol) leads with it.
    run_id = Column(
        Integer,
        ForeignKey("feature_runs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    symbol = Column(Text, nullable=False, primary_key=True, index=True)
    as_of_date = Column(Date, nullable=False, index=True)  # denormalized from FeatureRun
    composite_score = Column(Float, nullable=True, index=True)
    overall_rating = Column(Integer, nullable=True, index=True)
    passes_count = Column(Integer, nullable=True)
    rs_line_new_high = Column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )
    rs_line_new_high_before_price = Column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )
    rs_line_blue_dot_recent = Column(
        Boolean, nullable=False, default=False, server_default=false(), index=True
    )
    rs_line_new_high_date = Column(Text, nullable=True, index=True)
    details_json = Column(JSON, nullable=True)
    # details_json minus the setup payload and screener breakdowns
    # (table_details()): what JSON filters, sorts and table pages read.
    # _store_table_details derives it on unit-of-work flushes; Core statements and ORM bulk operations skip mapper
    # events, so they must set it via derived_details_columns().
    # NULL on rows written before 20261011_0064; such runs read details_json.
    table_details_json = deferred(
        Column(JSON().with_variant(JSONB(), "postgresql"), nullable=True)
    )
    # Typed copies of the hottest sort/filter fields (HOT_NUMERIC_FIELDS,
    # HOT_TEXT_FIELDS), written with table_details_json by the same writers.
    # NULL on rows written before 20261013_0066; hot_fields_stored marks rows
    # that carry them, since NULL is also a legitimate value for each field.
    hot_fields_stored = Column(Boolean, nullable=True)
    rs_rating = Column(Float, nullable=True)
    rs_rating_1m = Column(Float, nullable=True)
    rs_rating_3m = Column(Float, nullable=True)
    rs_rating_12m = Column(Float, nullable=True)
    minervini_score = Column(Float, nullable=True)
    canslim_score = Column(Float, nullable=True)
    adr_percent = Column(Float, nullable=True)
    eps_growth_qq = Column(Float, nullable=True)
    sales_growth_qq = Column(Float, nullable=True)
    beta = Column(Float, nullable=True)
    perf_week = Column(Float, nullable=True)
    perf_month = Column(Float, nullable=True)
    perf_3m = Column(Float, nullable=True)
    perf_6m = Column(Float, nullable=True)
    avg_dollar_volume = Column(Float, nullable=True)
    ibd_industry_group = Column(Text, nullable=True)
    gics_sector = Column(Text, nullable=True)

    # Relationships
    run = relationship("FeatureRun", back_populates="features")

    __table_args__ = (
        Index("ix_stock_feature_daily_run_score", "run_id", "composite_score"),
        Index("ix_stock_feature_daily_run_rating", "run_id", "overall_rating"),
        Index("ix_sfd_run_rs_line_new_high", "run_id", "rs_line_new_high"),
        Index("ix_sfd_run_rs_line_new_high_before_price", "run_id", "rs_line_new_high_before_price"),
        Index("ix_sfd_run_rs_line_blue_dot_recent", "run_id", "rs_line_blue_dot_recent"),
        Index("ix_sfd_run_rs_line_new_high_date", "run_id", "rs_line_new_high_date"),
    )


SETUP_PAYLOAD_KEYS = ("explain", "candidates")


def table_details(details):
    """``details`` without the setup engine's explain/candidates or the
    per-screener ``details`` breakdowns, keeping the one value read from those,
    the VCP base count, as a top-level ``vcp_num_bases``."""
    if not isinstance(details, dict):
        return details
    compact = {key: value for key, value in details.items() if key != "details"}
    if isinstance(setup := compact.get("setup_engine"), dict):
        compact["setup_engine"] = {
            key: value for key, value in setup.items() if key not in SETUP_PAYLOAD_KEYS
        }
    if (num_bases := vcp_num_bases_from_details(details)) is not None:
        compact["vcp_num_bases"] = num_bases
    return compact


def table_details_or_legacy(table_details_column, details_column, *, postgres: bool):
    """Each row's ``table_details_json``, or its ``details_json`` on rows written
    before 20261011_0064, as one ``json`` value.

    COALESCE reads ``details_column`` only where the copy is NULL. PostgreSQL
    casts the ``jsonb`` copy to ``json``, a cast that cannot fail; the reverse
    rejects the ``\\u0000`` escapes ``json`` accepts.
    """
    if postgres:
        table_details_column = cast(table_details_column, JSON)
    return func.coalesce(table_details_column, details_column)


# Hot details keys stored as typed columns of the same name.
HOT_NUMERIC_FIELDS = (
    "rs_rating",
    "rs_rating_1m",
    "rs_rating_3m",
    "rs_rating_12m",
    "minervini_score",
    "canslim_score",
    "adr_percent",
    "eps_growth_qq",
    "sales_growth_qq",
    "beta",
    "perf_week",
    "perf_month",
    "perf_3m",
    "perf_6m",
    "avg_dollar_volume",
)
HOT_TEXT_FIELDS = ("ibd_industry_group", "gics_sector")


def _hot_number(value):
    """``value`` as PostgreSQL's ``CAST(details ->> key AS FLOAT)`` reads it,
    with NULL where that cast would fail the whole query or overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    # float() also reads digit separators and non-ASCII digits; the cast doesn't.
    if isinstance(value, str) and ("_" in value or not value.isascii()):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    if isinstance(value, str):
        # float() turns an out-of-range string into inf ("1e400") or 0.0
        # ("1e-400") where the cast fails; only the digit-free NaN/Infinity
        # literals are non-finite there, and only a zero mantissa reads as 0.
        if not math.isfinite(number) and any(char.isdigit() for char in value):
            return None
        mantissa = value.lower().partition("e")[0]
        if number == 0 and any(char in "123456789" for char in mantissa):
            return None
    return number


# Details keys behind CAST(<details> ->> key AS FLOAT) expression indexes
# (20260617_0021, 20260821_0028, 20260925_0057, 20261011_0064). PostgreSQL
# casts each one on every write, so a value the cast rejects fails the INSERT.
INDEXED_NUMERIC_FIELDS = (
    "rs_rating",
    "minervini_score",
    "canslim_score",
    "stage",
    "eps_growth_qq",
    "volume_breakthrough_score",
    "ipo_score",
    "perf_week",
    "price_change_1d",
    "avg_dollar_volume",
    "ibd_group_rank",
    "resilience_score",
)


def castable_details(details):
    """``details`` with each indexed numeric value the float cast rejects set
    to None, so the row writes and the field reads as missing."""
    if not isinstance(details, dict):
        return details
    rejected = [
        field
        for field in INDEXED_NUMERIC_FIELDS
        if details.get(field) is not None and _hot_number(details[field]) is None
    ]
    return {**details, **dict.fromkeys(rejected)} if rejected else details


def derived_details_columns(details) -> dict:
    """Every column derived from ``details_json``; writers set all of them."""
    source = details if isinstance(details, dict) else {}
    return {
        "table_details_json": table_details(details),
        "hot_fields_stored": True,
        **{field: _hot_number(source.get(field)) for field in HOT_NUMERIC_FIELDS},
        **{
            field: value if isinstance(value := source.get(field), str) else None
            for field in HOT_TEXT_FIELDS
        },
    }


@event.listens_for(StockFeatureDaily, "before_insert")
@event.listens_for(StockFeatureDaily, "before_update")
def _store_table_details(_mapper, _connection, target) -> None:
    if inspect(target).attrs.details_json.history.has_changes():
        # As the Core upsert does: JSONB rejects the NaN/Infinity tokens.
        target.details_json = castable_details(convert_numpy_types(target.details_json))
        for column, value in derived_details_columns(target.details_json).items():
            setattr(target, column, value)
        # The copy shares nested values with the details object, so an
        # in-place edit of one leaves no history on the copy; always write it.
        flag_modified(target, "table_details_json")


class FeatureRunPointer(Base):
    """Named pointer to a feature run for atomic publishing."""

    __tablename__ = "feature_run_pointers"

    key = Column(Text, primary_key=True)  # e.g. 'latest_published'
    run_id = Column(
        Integer,
        ForeignKey("feature_runs.id", ondelete="CASCADE"),
        nullable=False,
    )
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

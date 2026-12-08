"""Pydantic models for the Hermes Market Copilot MCP server."""

from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
)

from app.tasks.market_queues import SUPPORTED_MARKETS


class ToolFact(BaseModel):
    """A machine-readable fact in a tool response."""

    key: str
    value: Any
    source: str
    as_of: str | None = None


class ToolCitation(BaseModel):
    """A stable internal reference that supports a tool response."""

    source: str
    label: str
    reference: str
    as_of: str | None = None


class ToolFreshness(BaseModel):
    """Freshness metadata for a tool response."""

    generated_at: str
    as_of_date: str | None = None
    sources: dict[str, str | None] = Field(default_factory=dict)


class ToolEnvelope(BaseModel):
    """Shared result envelope returned by every MCP tool."""

    model_config = ConfigDict(extra="allow")

    summary: str = Field(description="One-sentence answer.")
    facts: list[ToolFact] = Field(
        default_factory=list,
        description="Key/value facts, each with its source table and as-of date.",
    )
    citations: list[ToolCitation] = Field(
        default_factory=list,
        description="Stable internal references behind the answer, such as feature_runs:2 or filter_presets:1.",
    )
    freshness: ToolFreshness = Field(
        description="When the answer was generated, the run's as_of_date and each source's timestamp."
    )
    next_actions: list[str] = Field(default_factory=list, description="Suggested follow-up calls.")


def _supported_market(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().upper()
    if normalized not in SUPPORTED_MARKETS:
        raise ValueError(f"market must be one of {', '.join(sorted(SUPPORTED_MARKETS))}")
    return normalized


# An optional market code, normalized to upper case and checked against the
# markets this install can publish.
MarketCode = Annotated[str | None, AfterValidator(_supported_market)]


class MarketOverviewArgs(BaseModel):
    """Arguments for market_overview."""

    as_of_date: date | None = None
    market: MarketCode = Field(
        None,
        description="Market whose published run to summarize (e.g. US, DE). "
        "Omit for the newest published run of any market.",
    )


# Accepted ticker shape: a letter or a digit first, because HK codes start with
# one (0700.HK), then up to 19 further characters of the provider suffixes that
# occur in stored symbols (7203.T, 2330.TW, BRK.B, RDS-A). Anchored, so a
# partial match cannot slip through.
_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,19}$")


class MarketCalendarStatusArgs(BaseModel):
    """Arguments for market_calendar_status."""

    market: str = Field("US", min_length=1, max_length=8)

    @field_validator("market")
    @classmethod
    def normalize_market(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("market must not be empty")
        return normalized


class EarningsLookupArgs(BaseModel):
    """Arguments for earnings_lookup."""

    symbol: str = Field(min_length=1, max_length=20)

    @field_validator("symbol", mode="before")
    @classmethod
    def strip_symbol(cls, value: object) -> object:
        # max_length runs before a plain validator, so "  AAPL  " would be
        # rejected on width before it is ever normalized.
        return value.strip() if isinstance(value, str) else value

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.upper()
        if not _SYMBOL_RE.match(normalized):
            raise ValueError("symbol must look like a ticker (A-Z, 0-9, '.', '-')")
        return normalized


class RsLineSummaryArgs(EarningsLookupArgs):
    """Arguments for rs_line_summary."""

    period: Literal["3mo", "6mo", "1y", "2y"] = "6mo"


class OptionsAnalyticsArgs(BaseModel):
    """Arguments for options_analytics."""

    symbol: str | None = Field(
        None, min_length=1, max_length=20, description="US ticker for one symbol's detail. Omit for the command center."
    )
    limit: int = Field(20, ge=1, le=80, description="Most command-center rows to return.")

    @field_validator("symbol", mode="before")
    @classmethod
    def strip_symbol(cls, value: object) -> object:
        # Stripped before the length check, so "   " fails min_length.
        return value.strip() if isinstance(value, str) else value

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.upper()
        if not _SYMBOL_RE.match(normalized):
            raise ValueError("symbol must look like a ticker (A-Z, 0-9, '.', '-')")
        return normalized


class CompareFeatureRunsArgs(BaseModel):
    """Arguments for compare_feature_runs."""

    run_a: int | None = Field(None, ge=1)
    run_b: int | None = Field(None, ge=1)
    market: MarketCode = Field(
        None,
        description="Compare this market's latest published run with its previous one. "
        "Omitted, the newest published run is compared with the previous run of its own market.",
    )
    limit: int = Field(25, ge=1, le=100)


CandidateSortField = Literal[
    "composite_score",
    "rs_rating",
    "price",
    "market_cap",
    "volume",
    "eps_growth_qq",
    "sales_growth_qq",
    "stage",
]


class CandidateFilters(BaseModel):
    """Supported filters for find_candidates."""

    min_score: float | None = Field(None, ge=0, le=100)
    min_rs_rating: float | None = Field(None, ge=0, le=100)
    min_eps_growth_qq: float | None = None
    min_sales_growth_qq: float | None = None
    min_market_cap: float | None = Field(None, ge=0)
    max_market_cap: float | None = Field(None, ge=0)
    min_price: float | None = Field(None, gt=0)
    max_price: float | None = Field(None, gt=0)
    min_volume: float | None = Field(None, ge=0)
    stage: int | None = Field(None, ge=1, le=4)
    rating: str | list[str] | None = None
    sector: str | None = None
    industry_group: str | None = None
    text_query: str | None = None
    sort_field: CandidateSortField = "composite_score"
    sort_order: Literal["asc", "desc"] = "desc"

    @field_validator("rating", mode="before")
    @classmethod
    def normalize_rating(cls, value: str | list[str] | None) -> str | list[str] | None:
        if isinstance(value, str):
            value = value.strip()
        return value


# The profiles StrategyProfileService registers; a unit test keeps the two equal.
StrategyProfileName = Literal["default", "growth", "momentum", "risk_off"]


def _lowercase(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


# An optional strategy profile, trimmed and lower-cased before validation.
ProfileCode = Annotated[StrategyProfileName | None, BeforeValidator(_lowercase)]


class FindCandidatesArgs(BaseModel):
    """Arguments for find_candidates."""

    filters: CandidateFilters = Field(default_factory=CandidateFilters)
    preset: str | None = Field(
        None,
        min_length=1,
        max_length=100,
        description="Saved filter preset (id or name, see list_presets). Its filters are the base "
        "conditions and its sort applies unless filters sets sort_field or sort_order.",
    )
    profile: ProfileCode = Field(
        None,
        description="Strategy profile whose minimum score, RS, EPS growth and sales growth replace "
        "the preset's conditions on those fields. Explicit filters replace both on any field they set.",
    )
    market: MarketCode = Field(
        None,
        description="Select the canonical published run for this market (e.g. US or DE). "
        "Missing or invalid market publication fails closed; no global fallback. "
        "Omit for the existing global latest-run behavior.",
    )
    universe: str | None = Field(
        None,
        description="Optional scope. Omit or use 'all' for the latest published run, or pass a watchlist name to restrict the search.",
    )
    limit: int = Field(25, ge=1, le=100)

    @field_validator("preset", mode="before")
    @classmethod
    def strip_preset(cls, value: object) -> object:
        # Stripped before the length check, so "   " fails min_length.
        return value.strip() if isinstance(value, str) else value


# Setup Engine primary patterns; a unit test keeps this equal to default_pattern_detectors().
SetupPattern = Literal[
    "vcp",
    "cup_with_handle",
    "double_bottom",
    "three_weeks_tight",
    "high_tight_flag",
    "first_pullback",
    "nr7_inside_day",
]

# Setup fields the feature-store query sorts in SQL; a unit test keeps each in
# SORT_FIELDS. se_readiness_score and se_quality_score filter but do not sort.
SetupSortField = Literal["se_setup_score", "se_distance_to_pivot_pct", "rs_rating", "composite_score"]


class FindSetupsArgs(BaseModel):
    """Arguments for find_setups."""

    market: MarketCode = Field(
        None,
        description="Select this market's canonical published run (e.g. US or HK); a missing or invalid "
        "publication fails closed. Omit for the newest published run of any market.",
    )
    ready_only: bool = Field(True, description="Only setups the Setup Engine marks ready.")
    pattern: Annotated[SetupPattern | None, BeforeValidator(_lowercase)] = Field(
        None,
        description="Primary pattern: vcp, cup_with_handle, double_bottom, three_weeks_tight, "
        "high_tight_flag, first_pullback or nr7_inside_day.",
    )
    in_early_zone: bool | None = Field(None, description="Price inside (true) or outside (false) the early entry zone.")
    exclude_extended: bool = Field(False, description="Drop setups already extended from the pivot.")
    min_setup_score: float | None = Field(None, ge=0, le=100)
    min_readiness_score: float | None = Field(None, ge=0, le=100)
    max_distance_to_pivot_pct: float | None = Field(None, description="Largest distance to the pivot, in percent.")
    rs_line_new_high: bool | None = None
    rs_line_blue_dot: bool | None = None
    bb_squeeze: bool | None = None
    sort_field: SetupSortField = "se_setup_score"
    sort_order: Literal["asc", "desc"] = "desc"
    limit: int = Field(25, ge=1, le=100)


class ListPresetsArgs(BaseModel):
    """list_presets takes no arguments."""


class ExplainSymbolArgs(BaseModel):
    """Arguments for explain_symbol."""

    symbol: str = Field(..., min_length=1, max_length=20)
    depth: Literal["brief", "full"] = "brief"

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.strip().upper()


class ListWatchlistsArgs(BaseModel):
    """list_watchlists takes no arguments."""


class WatchlistSnapshotArgs(BaseModel):
    """Arguments for watchlist_snapshot."""

    watchlist: str = Field(..., min_length=1, max_length=100)


class ThemeStateArgs(BaseModel):
    """Arguments for theme_state."""

    theme_name: str | None = None
    limit: int = Field(10, ge=1, le=25)


class TaskStatusArgs(BaseModel):
    """Arguments for task_status."""

    task_name: str | None = None


class WatchlistAddArgs(BaseModel):
    """Arguments for watchlist_add."""

    watchlist: str = Field(..., min_length=1, max_length=100)
    symbols: list[str] = Field(..., min_length=1, max_length=50)
    reason: str | None = Field(None, max_length=500)

    @field_validator("symbols")
    @classmethod
    def normalize_symbols(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for symbol in value:
            clean = symbol.strip().upper()
            if clean and clean not in seen:
                seen.add(clean)
                normalized.append(clean)
        if not normalized:
            raise ValueError("symbols must include at least one non-empty ticker")
        return normalized


class GroupRankingsArgs(BaseModel):
    """Arguments for group_rankings."""

    limit: int = Field(20, ge=1, le=197)
    period: Literal["1w", "1m", "3m", "6m"] = "1w"
    market: MarketCode = Field("US", description="Market whose IBD industry group rankings to return (default US).")


class SearchStocksArgs(BaseModel):
    """Arguments for search_stocks."""

    query: str = Field(..., min_length=1, max_length=50, description="Ticker or company-name fragment.")
    market: MarketCode = Field(
        None, description="Optional market filter (e.g. US, HK, JP, DE). Omit to search all markets."
    )
    limit: int = Field(10, ge=1, le=50)

    @field_validator("query", mode="before")
    @classmethod
    def strip_query(cls, value: object) -> object:
        # Stripped before the length check, so "   " fails min_length.
        return value.strip() if isinstance(value, str) else value


class StockLookupArgs(BaseModel):
    """Arguments for stock_lookup."""

    symbol: str = Field(..., min_length=1, max_length=20)
    include_technicals: bool = False

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must contain at least one non-whitespace character")
        return normalized


class StockSnapshotArgs(BaseModel):
    """Arguments for stock_snapshot."""

    symbol: str = Field(..., min_length=1, max_length=20)
    include_earnings: bool = Field(
        False,
        description="Include the stored earnings-calendar observation using the same canonical freshness rules as earnings_lookup.",
    )
    include_explanation: bool = Field(
        False,
        description="Include brief screener scoring breakdowns from the symbol's resolved market run.",
    )

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must contain at least one non-whitespace character")
        return normalized


class BreadthSnapshotArgs(BaseModel):
    """Arguments for breadth_snapshot."""

    days: int = Field(5, ge=1, le=30)


class DailyDigestArgs(BaseModel):
    """Arguments for daily_digest."""

    as_of_date: date | None = None
    profile: ProfileCode = Field(
        None, description="Optional strategy profile overlay (default, growth, momentum, risk_off)."
    )

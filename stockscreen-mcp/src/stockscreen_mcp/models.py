"""Output schemas the tools publish. The SDK validates each result against them and keeps only declared keys,
so every key a tool returns is declared here, and values read from the publish are typed loosely enough
(Number for any number, dict[str, Any] for rows) that validation never changes or rejects them.

No `from __future__ import annotations`: a TypedDict reads NotRequired from evaluated annotations."""

import sys
from typing import Any, Literal, Union

from pydantic import BaseModel, ConfigDict

# Pydantic reads TypedDict only from typing_extensions before Python 3.12.
if sys.version_info >= (3, 12):
    from typing import NotRequired, TypedDict
else:
    from typing_extensions import NotRequired, TypedDict

# int | float, so an integer stays an integer.
Number = Union[int, float]


class MarketInfo(TypedDict):
    code: str
    name: str
    as_of_date: str | None
    status: Literal["current", "late", "unknown"]
    features: list[str]


class MarketsResult(TypedDict):
    markets: list[MarketInfo]
    unavailable_markets: list[str]
    published_at: str | None
    source: str


class ScreenInfo(TypedDict):
    id: str
    name: str
    description: str | None
    sort_by: str | None
    sort_order: str | None
    match_count: int
    rules: NotRequired[list[dict[str, Any]]]


class ScreensResult(TypedDict):
    market: str
    as_of_date: str | None
    screens: list[ScreenInfo]


class FieldsResult(TypedDict):
    market: str
    as_of_date: str | None
    rows: int
    groups: dict[str, str]
    fields: dict[str, dict[str, Any]]


class ScreenRunResult(TypedDict):
    market: str
    as_of_date: str | None
    screen: str | None
    screens: NotRequired[list[str]]
    match: NotRequired[Literal["all", "any"]]
    total_matches: int
    offset: int
    has_more: bool
    sorted_by: str
    rows: list[dict[str, Any]]


class StockDetailResult(BaseModel):
    """Every non-null field on the stock's row, which varies by market, plus these."""

    model_config = ConfigDict(extra="allow")

    symbol: str
    as_of_date: str | None
    passes_screens: list[str]
    missing_key_fields: list[str]


class SearchMatch(TypedDict):
    market: str
    as_of_date: str | None
    symbol: str
    company_name: NotRequired[str]
    exchange: NotRequired[str]
    currency: NotRequired[str]
    current_price: NotRequired[Number]
    rs_rating: NotRequired[Number]
    stage: NotRequired[Number]
    ibd_industry_group: NotRequired[str]
    ibd_group_rank: NotRequired[Number]
    market_cap_usd: NotRequired[Number]


class SearchResult(TypedDict):
    query: str
    markets_searched: list[str]
    total_matches: int
    truncated: bool
    matches: list[SearchMatch]


class ComparedStock(TypedDict):
    symbol: str
    values: dict[str, Any]
    passes_screens: list[str]


class CompareResult(TypedDict):
    market: str
    as_of_date: str | None
    fields: list[str]
    stocks: list[ComparedStock]
    not_found: list[str]


class AuditedStock(TypedDict):
    symbol: str
    snapshot: dict[str, Any]
    passes: list[str]
    near_misses: dict[str, str]
    notes: NotRequired[dict[str, str]]
    failed_rules: NotRequired[dict[str, list[dict[str, Any]]]]


class AuditResult(TypedDict):
    market: str
    as_of_date: str | None
    screens: list[str]
    stocks: list[AuditedStock]
    not_found: list[str]


class TrackRecordRow(TypedDict):
    screen: str
    name: str
    retired: bool
    definition: str
    origin: str
    first_date: str | None
    last_date: str | None
    sample_size: NotRequired[int]
    signal_dates: NotRequired[int]
    effective_dates: NotRequired[Number]
    pending_windows: NotRequired[int]
    oldest_open_sessions: NotRequired[int]
    thin: NotRequired[bool]
    positive_rate: NotRequired[Number]
    beat_benchmark_rate: NotRequired[Number]
    median_return_pct: NotRequired[Number]
    median_excess_return_pct: NotRequired[Number]
    excess_sample_size: NotRequired[int]
    skipped_missing_history: NotRequired[int]
    suppressed_overlapping: NotRequired[int]


class TrackRecordResult(TypedDict):
    market: str
    as_of_date: str | None
    benchmark: str | None
    recording_since: str | None
    scored_since: str | None
    ledger_through: str | None
    missing_sessions: int
    horizon_sessions: int
    how_to_read: NotRequired[str]
    cohorts: list[TrackRecordRow]


class SessionSide(TypedDict):
    as_of_date: str
    published_at: str | None
    origin: str
    rs_universe_size: int | None
    rs_formula_version: str | None


class ListedSymbols(TypedDict):
    count: int
    symbols: list[str]
    truncated: bool


class ScreenChange(TypedDict):
    name: str | None
    definition_changed: bool
    entered: ListedSymbols
    entered_with_new_data: ListedSymbols
    entered_with_basis_change: ListedSymbols
    left: ListedSymbols
    left_with_lost_data: ListedSymbols
    left_with_basis_change: ListedSymbols
    new_to_publish: ListedSymbols
    dropped_from_publish: ListedSymbols


class SymbolChange(TypedDict):
    in_since: bool
    in_until: bool
    entered: list[str]
    entered_with_new_data: list[str]
    entered_with_basis_change: list[str]
    left: list[str]
    left_with_lost_data: list[str]
    left_with_basis_change: list[str]
    changed: dict[str, dict[str, Any]]
    missing: list[str]
    warnings: list[str]


class WhatChangedResult(TypedDict):
    market: str
    since: SessionSide
    until: SessionSide
    sessions_between: int
    warnings: list[str]
    screens: dict[str, ScreenChange]
    symbols: NotRequired[dict[str, SymbolChange]]
    how_to_read: NotRequired[str]


class KeyMarket(TypedDict):
    symbol: str
    name: str | None
    close: Number | None
    change_1d_pct: Number | None
    date: str | None


class GroupSummary(TypedDict):
    rank: Number | None
    group: str | None
    avg_rs_rating: Number | None
    median_rs_rating: Number | None
    pct_rs_above_80: Number | None
    num_stocks: Number | None
    rank_change_1w: Number | None
    rank_change_1m: Number | None
    rank_change_3m: Number | None
    rank_change_6m: Number | None
    top_stock: str | None


class Breadth(TypedDict):
    latest: NotRequired[dict[str, Any]]
    recent: NotRequired[list[dict[str, Any]]]
    available: NotRequired[bool]
    reason: NotRequired[str]


class OverviewResult(TypedDict):
    market: str
    as_of_date: str | None
    exposure: dict[str, Any] | None
    breadth: Breadth
    key_markets: list[KeyMarket]
    top_groups: list[GroupSummary]
    scan_counts: dict[str, Any]


class GroupMover(TypedDict):
    group: str
    rank: Number | None
    rank_change_1w: Number | None


class RankPoint(TypedDict):
    date: str
    rank: Number | None
    avg_rs_rating: Number | None


class GroupDetail(TypedDict):
    group: str
    rank: Number | None
    avg_rs_rating: Number | None
    median_rs_rating: Number | None
    pct_rs_above_80: Number | None
    num_stocks: Number | None
    rank_change_1w: Number | None
    rank_change_1m: Number | None
    rank_change_3m: Number | None
    rank_change_6m: Number | None
    rank_history: list[RankPoint]
    stocks: list[dict[str, Any]]


class GroupRankingsResult(TypedDict):
    market: str
    as_of_date: str | None
    total_groups: NotRequired[int]
    groups: NotRequired[list[GroupSummary]]
    movers_1w: NotRequired[dict[str, list[GroupMover]]]
    group: NotRequired[GroupDetail]

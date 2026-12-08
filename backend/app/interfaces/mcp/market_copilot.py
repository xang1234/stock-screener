"""Hermes Market Copilot tool adapters exposed over MCP."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping

import pandas as pd
from pydantic import ValidationError
from sqlalchemy import desc, func
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.analysis.patterns.rs_line import blue_dot_series, compute_rs_line
from app.api.v1._price_history import PERIOD_DAYS, window_cutoff
from app.config import settings
from app.contracts.filter_expression import (
    FilterExpressionFieldPolicy,
    FilterExpressionPayload,
)
from app.domain.common.query import (
    FilterSpec,
    PageSpec,
    RangeFilter,
    SortOrder,
    SortSpec,
)
from app.domain.feature_store.models import RunStatus
from app.domain.feature_store.run_metadata import feature_run_market
from app.domain.markets.symbol_suffixes import market_symbol_suffix_registry
from app.domain.scanning.filter_capabilities import LEGACY_RANGE_FILTER_FIELDS, SORT_FIELDS
from app.domain.scanning.filter_expression_evaluator import (
    evaluate_expression,
    scan_result_values,
)
from app.domain.scanning.filter_expression_model import (
    FilterCondition,
    FilterExpression,
    FilterGroup,
    MatchOperator,
    QuerySpec,
    filter_spec_to_expression,
)
from app.domain.scanning.legacy_filter_expression import legacy_filters_to_expression
from app.domain.scanning.scoring import is_core_scored
from app.infra.db.models.feature_store import FeatureRun
from app.infra.db.uow import SqlUnitOfWork
from app.models.filter_preset import FilterPreset
from app.models.market_breadth import MarketBreadth
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.theme import ThemeAlert, ThemeCluster, ThemeConstituent, ThemeMetrics
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.schemas.options_analytics import OptionsCommandCenterResponse, OptionsSymbolDetailResponse
from app.schemas.scanning import ExplainResponse, ScanResultItem
from app.schemas.strategy_profile import StrategyProfileDetail
from app.services import yahoo_earnings_calendar
from app.services.breadth.query import breadth_query, latest_breadth
from app.services.economic_theme_read_service import (
    EconomicThemeReader,
    distinct_constituents,
)
from app.services.strategy_profile_service import StrategyProfileService
from app.services.task_registry_service import SCHEDULED_TASKS
from app.services.watchlist_capacity import check_watchlist_capacity, lock_watchlist
from app.tasks.market_queues import SUPPORTED_MARKETS
from app.use_cases.feature_store.compare_runs import (
    CompareFeatureRunsUseCase,
    CompareRunsQuery,
)
from app.use_cases.scanning.explain_stock import ExplainStockUseCase
from app.utils.market_hours import to_eastern_date
from app.wiring.bootstrap import (
    get_benchmark_cache,
    get_group_rank_service,
    get_market_calendar_service,
    get_options_analytics_queries,
    get_price_cache,
    get_task_registry_service,
)

from .models import (
    BreadthSnapshotArgs,
    CandidateFilters,
    CompareFeatureRunsArgs,
    DailyDigestArgs,
    EarningsLookupArgs,
    ExplainSymbolArgs,
    FindCandidatesArgs,
    FindSetupsArgs,
    GroupRankingsArgs,
    ListPresetsArgs,
    ListWatchlistsArgs,
    MarketCalendarStatusArgs,
    MarketOverviewArgs,
    OptionsAnalyticsArgs,
    RsLineSummaryArgs,
    SearchStocksArgs,
    StockLookupArgs,
    StockSnapshotArgs,
    TaskStatusArgs,
    ThemeStateArgs,
    ToolCitation,
    ToolEnvelope,
    ToolFact,
    ToolFreshness,
    WatchlistAddArgs,
    WatchlistSnapshotArgs,
)
from .run_resolver import (
    StoredFeatureRunInvalid,
    latest_published_run_for_same_universe,
    previous_published_run_for_market,
    resolve_latest_published_run,
    resolve_published_run_for_market,
    resolve_published_run_for_symbol,
    run_applies_to_market,
)

# Fields a candidate record projects from ``ScanResultItem``.
# The record is a projection of the shared schema, not a second field list: a new
# fact is added in ``ScanResultItem`` and appears here by being named once.
CANDIDATE_FIELDS = frozenset(
    {
        "symbol",
        "company_name",
        "composite_score",
        "rating",
        "current_price",
        "rs_rating",
        "stage",
        "gics_sector",
        "ibd_industry_group",
        "market_cap",
        "volume",
        "eps_growth_qq",
        "sales_growth_qq",
        "minervini_rating",
        "canslim_rating",
        "volume_breakthrough_rating",
        "data_status",
        "is_scannable",
        "action_state",
        "opportunity_state",
        "vcp_detected",
        "vcp_num_bases",
        "volume_surge",
        "se_setup_score",
        "se_setup_ready",
        "se_readiness_score",
        "se_quality_score",
        "se_pattern_primary",
        "se_pivot_price",
        "se_pivot_type",
        "se_pivot_date",
        "se_distance_to_pivot_pct",
        "se_in_early_zone",
        "se_extended_from_pivot",
        "se_atr14_pct",
        "se_volume_vs_50d",
    }
)
# find_setups filters on these leadership flags, so its records carry them too.
SETUP_FIELDS = CANDIDATE_FIELDS | {"se_rs_line_new_high", "se_rs_line_blue_dot", "se_bb_squeeze"}

logger = logging.getLogger(__name__)

# find_candidates filter -> (strategy-profile custom_filters key, scan field).
# A profile contributes these four minimums; its other scan defaults (price,
# volume, market cap, MA alignment) configure scans, not candidate searches.
PROFILE_THRESHOLDS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "min_score": ("min_score", "composite_score"),
        "min_rs_rating": ("rs_rating_min", "rs_rating"),
        "min_eps_growth_qq": ("eps_growth_min", "eps_growth_qq"),
        "min_sales_growth_qq": ("sales_growth_min", "sales_growth_qq"),
    }
)


def profile_summary(profile: StrategyProfileDetail) -> dict[str, Any]:
    """One strategy profile and the find_candidates minimums it applies."""
    custom_filters = profile.scan_defaults.criteria.get("custom_filters") or {}
    return {
        "profile": profile.profile,
        "label": profile.label,
        "description": profile.description,
        "filter_defaults": {
            name: custom_filters.get(key) for name, (key, _field) in PROFILE_THRESHOLDS.items()
        },
    }


# Equivalent fields across legacy preset conditions and CandidateFilters so
# explicit filters replace the preset's matching rule instead of ANDing both.
_FIELD_OVERRIDE_ALIAS: Mapping[str, str] = MappingProxyType(
    {
        "listing_search": "symbol",
        "listing_aware_volume": "volume",
    }
)


def _read_preset(raw: Any, today: date | None = None) -> tuple[dict[str, Any], FilterExpression]:
    """A stored preset's filters and their canonical expression.

    Supports both v2 grouped expression payloads (``schema_version: 2`` saved by
    the scan page) and legacy flat filter dicts (seeded and pre-v2 presets).
    Raises ValueError or TypeError when the stored row cannot be read.
    """
    filters = json.loads(raw)
    if not isinstance(filters, dict):
        raise TypeError("stored preset filters are not a JSON object")
    if "schema_version" in filters:
        schema_version = filters.get("schema_version")
        if schema_version != 2:
            raise ValueError(f"unsupported preset schema_version: {schema_version!r}")
        raw_expression = filters.get("expression")
        if not isinstance(raw_expression, Mapping):
            raise TypeError("v2 preset is missing an expression object")
        payload = FilterExpressionPayload.model_validate(raw_expression)
        return filters, payload.to_domain_expression(FilterExpressionFieldPolicy.API)
    for key in LEGACY_RANGE_FILTER_FIELDS:
        value = filters.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"legacy range filter {key!r} must be a JSON object")
    return filters, legacy_filters_to_expression(filters, today=today)


def _active_filters(filters: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize active preset filters concisely for list_presets."""
    if filters.get("schema_version") == 2 and isinstance(filters.get("expression"), Mapping):
        expr = filters["expression"]
        summary: dict[str, Any] = {"schema_version": 2}
        required = expr.get("required")
        if isinstance(required, Mapping) and required.get("conditions"):
            summary["required_conditions"] = list(required["conditions"])
        groups = [g for g in (expr.get("groups") or []) if isinstance(g, Mapping) and g.get("enabled", True)]
        if groups:
            summary["group_join"] = expr.get("group_join", "any")
            summary["groups"] = groups
        return summary

    active: dict[str, Any] = {}
    for key, value in filters.items():
        if isinstance(value, Mapping):
            if "values" in value:  # an include/exclude selector
                if value.get("values"):
                    active[key] = dict(value)
                continue
            value = {bound: limit for bound, limit in value.items() if limit is not None}
        if value is not None and value != "" and value != [] and value != {}:
            active[key] = value
    return active


def _pct_change(value: float, base: float) -> float | None:
    if base <= 0:
        return None
    return round((float(value) / float(base) - 1) * 100, 2)


def _session_date_series(series: pd.Series) -> pd.Series:
    """Normalize positive close bars onto timezone-naive local session dates.

    Redis benchmark frames keep the exchange timezone while database price bars
    are timezone-naive. Stripping tz without converting to UTC preserves local
    session dates (including UTC+ markets such as HK and JP) so reindex aligns.
    """
    values = series.astype(float)
    values = values[values > 0]
    if values.empty:
        return values
    if isinstance(values.index, pd.DatetimeIndex):
        index = values.index.tz_localize(None) if values.index.tz is not None else values.index
    else:
        index = pd.DatetimeIndex([pd.Timestamp(ts).replace(tzinfo=None) for ts in values.index])
    normalized = values.copy()
    normalized.index = index.normalize()
    return normalized[~normalized.index.duplicated(keep="last")]


def _summarize_rs_line(stock_close: pd.Series, benchmark_close: pd.Series, days: int) -> dict[str, Any] | None:
    """Compact RS-line facts for the last ``days``, or None when no session aligns.

    Same series as the /stocks/{symbol}/rs-line chart: the RS line is normalized
    and blue dots are detected over the whole cached history (a 252-session
    lookback needs more than the period), then both are trimmed to the period.
    Non-positive cached closes are excluded and indexes are normalized to local
    session dates so mixed Redis/DB cache frames align cleanly.
    """
    positive_close = _session_date_series(stock_close)
    positive_benchmark = _session_date_series(benchmark_close)
    if positive_close.empty or positive_benchmark.empty:
        return None
    rs_full = compute_rs_line(positive_close, positive_benchmark, normalize=True)
    blue_full = blue_dot_series(positive_close, positive_benchmark)
    cutoff = window_cutoff(rs_full.index, days)
    window = pd.DataFrame({"close": positive_close, "rs": rs_full})
    window = window[window.index >= cutoff].dropna()
    if window.empty:
        return None

    close, rs = window["close"], window["rs"]
    blue_dates = [ts.strftime("%Y-%m-%d") for ts in blue_full[(blue_full.index >= cutoff) & blue_full].index]
    return {
        "as_of_date": window.index[-1].strftime("%Y-%m-%d"),
        "start_date": window.index[0].strftime("%Y-%m-%d"),
        "bars": len(window),
        "price": {
            "latest_close": round(float(close.iloc[-1]), 2),
            "period_return_pct": _pct_change(close.iloc[-1], close.iloc[0]),
            "period_high": round(float(close.max()), 2),
            "period_low": round(float(close.min()), 2),
            "distance_from_period_high_pct": _pct_change(close.iloc[-1], close.max()),
        },
        "rs_line": {
            "latest": round(float(rs.iloc[-1]), 4),
            "period_change_pct": _pct_change(rs.iloc[-1], rs.iloc[0]),
            "period_high": round(float(rs.max()), 4),
            "period_low": round(float(rs.min()), 4),
            "at_period_high": bool(rs.iloc[-1] >= rs.max()),
            "distance_from_high_pct": _pct_change(rs.iloc[-1], rs.max()),
        },
        "blue_dots": {
            "count": len(blue_dates),
            "latest_date": blue_dates[-1] if blue_dates else None,
            "recent_dates": blue_dates[-10:],
        },
        "recent_points": [
            {"date": ts.strftime("%Y-%m-%d"), "close": round(float(c), 2), "rs_line": round(float(r), 4)}
            for ts, c, r in window.tail(10).itertuples()
        ],
    }


_MARKET_OVERVIEW_TASK_LIMIT = max(5, len(SUPPORTED_MARKETS))

# Names reported next to the stored observation. They identify the canonical
# modules to a consumer; neither module exports a source constant, so the values
# are literals here and have to be kept in step with the module names.
_EARNINGS_SOURCE = "xang_yahoo_calendar"
_CALENDAR_SOURCE = "xang_market_calendar_service"


class ToolSourceUnavailable(RuntimeError):
    """A canonical source could not answer; the tool must fail closed.

    Raised instead of returning a half-filled payload: a caller must not read
    a ``last_completed_trading_day`` or an ``available`` flag off a source that
    did not respond. ``call_tool`` turns this into an ``isError`` response with
    the given code and a message that carries no internal detail.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


# MCP ToolAnnotations. Every tool reads the local database only (no open
# world); watchlist_add is the one write, and re-adding a symbol skips it.
READ_ONLY_ANNOTATIONS: Mapping[str, bool] = MappingProxyType(
    {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
)
WRITE_ANNOTATIONS: Mapping[str, bool] = MappingProxyType(
    {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
)


@dataclass(frozen=True)
class ToolSpec:
    """Static description of one MCP tool."""

    name: str
    description: str
    args_model: type
    handler: Callable[[Any], ToolEnvelope]
    annotations: Mapping[str, bool] = field(default_factory=lambda: READ_ONLY_ANNOTATIONS)


def _status_value(status: Any) -> Any:
    """An ORM row stores the status string, a domain run carries RunStatus."""
    return getattr(status, "value", status)


class CandidateMarketRunUnavailable(RuntimeError):
    """An explicitly requested candidate market has no trustworthy publication."""


class MarketCopilotService:
    """Thin, deterministic adapters over the existing backend data model."""

    def __init__(
        self,
        session_factory: sessionmaker,
        app_settings: Any = settings,
        calendar_service: Any = None,
        now_provider: Callable[[], datetime] | None = None,
        price_cache: Any = None,
        benchmark_cache: Any = None,
        options_queries_factory: Callable[[Session], Any] = get_options_analytics_queries,
    ) -> None:
        self._session_factory = session_factory
        self._settings = app_settings
        # The canonical calendar and caches are resolved lazily: importing the
        # service must not require runtime services, and tests inject their own.
        self._calendar_service = calendar_service
        self._now_provider = now_provider or (lambda: datetime.now(UTC))
        self._price_cache = price_cache
        self._benchmark_cache = benchmark_cache
        self._options_queries = options_queries_factory
        self._tool_specs: dict[str, ToolSpec] = {
            spec.name: spec
            for spec in (
                ToolSpec(
                    name="market_overview",
                    description=(
                        "Summarize one market's latest published run: freshness, a diff against that "
                        "market's previous run, top candidates, US breadth, theme alerts and failed "
                        "tasks. Pass market (e.g. US, DE); omitted, the newest run of any market. "
                        "Use daily_digest for the narrative digest."
                    ),
                    args_model=MarketOverviewArgs,
                    handler=self._market_overview,
                ),
                ToolSpec(
                    name="compare_feature_runs",
                    description=(
                        "Diff two published runs: added and removed symbols, score movers and rating "
                        "changes. By default a market's latest run against its previous one (pass "
                        "market; omitted, the newest run and the previous run of its market). Pass "
                        "run_a and run_b to diff specific runs."
                    ),
                    args_model=CompareFeatureRunsArgs,
                    handler=self._compare_feature_runs,
                ),
                ToolSpec(
                    name="find_candidates",
                    description=(
                        "Find current stock candidates from the latest published feature run using "
                        "opinionated score, RS, price, growth, and classification filters. preset starts "
                        "from a saved filter preset and its sort, profile applies a strategy profile's "
                        "minimums, and explicit filters replace both on the fields they set. Use "
                        "list_presets for preset names."
                    ),
                    args_model=FindCandidatesArgs,
                    handler=self._find_candidates,
                ),
                ToolSpec(
                    name="find_setups",
                    description=(
                        "Find Setup Engine setups in a published run: ready setups by default, "
                        "filtered by pattern, early zone, extension, setup and readiness scores, "
                        "distance to pivot, RS-line new high or blue dot and Bollinger squeeze. Pass "
                        "market to read that market's run; it fails closed rather than read another."
                    ),
                    args_model=FindSetupsArgs,
                    handler=self._find_setups,
                ),
                ToolSpec(
                    name="list_presets",
                    description=(
                        "List the saved filter presets (id, name, sort and the filters each one sets) "
                        "and the strategy profiles with their minimums. Pass a preset's name or id, or "
                        "a profile, to find_candidates."
                    ),
                    args_model=ListPresetsArgs,
                    handler=self._list_presets,
                ),
                ToolSpec(
                    name="explain_symbol",
                    description=(
                        "Explain why one symbol is rated as it is in its market's published run: "
                        "screener breakdowns, plus setup details and industry peers with "
                        "depth='full'. Use stock_snapshot for themes, breadth and watchlists."
                    ),
                    args_model=ExplainSymbolArgs,
                    handler=self._explain_symbol,
                ),
                ToolSpec(
                    name="list_watchlists",
                    description=(
                        "List every watchlist with its id, item count and daily-scan flag. Start here "
                        "to find the name watchlist_snapshot and watchlist_add expect."
                    ),
                    args_model=ListWatchlistsArgs,
                    handler=self._list_watchlists,
                ),
                ToolSpec(
                    name="watchlist_snapshot",
                    description=(
                        "Rate one watchlist (by name or id) with each symbol in its own market's "
                        "published run: present, missing and strongest symbols. Use list_watchlists "
                        "first to find the name."
                    ),
                    args_model=WatchlistSnapshotArgs,
                    handler=self._watchlist_snapshot,
                ),
                ToolSpec(
                    name="theme_state",
                    description="Inspect theme momentum, constituents, and alerts for one theme or return a ranked snapshot of current themes.",
                    args_model=ThemeStateArgs,
                    handler=self._theme_state,
                ),
                ToolSpec(
                    name="task_status",
                    description="Inspect scheduled task health and last-run outcomes for StockScreenClaude background jobs.",
                    args_model=TaskStatusArgs,
                    handler=self._task_status,
                ),
                ToolSpec(
                    name="watchlist_add",
                    description=(
                        "Add symbols to an existing watchlist. Writes only when the server enables MCP "
                        "watchlist writes; symbols outside the active universe are reported invalid, "
                        "never added, and symbols already present are skipped."
                    ),
                    args_model=WatchlistAddArgs,
                    handler=self._watchlist_add,
                    annotations=WRITE_ANNOTATIONS,
                ),
                ToolSpec(
                    name="group_rankings",
                    description=(
                        "Current IBD industry group rankings for one market (default US) and the "
                        "biggest rank movers over 1w, 1m, 3m or 6m. Ranks compare groups within that "
                        "market only."
                    ),
                    args_model=GroupRankingsArgs,
                    handler=self._group_rankings,
                ),
                ToolSpec(
                    name="search_stocks",
                    description=(
                        "Find active stocks by ticker or company-name fragment, in one market or all. "
                        "Ranked by match quality only (exact ticker, ticker prefix, then name), never "
                        "by score or RS. Use stock_snapshot on a result for the full view."
                    ),
                    args_model=SearchStocksArgs,
                    handler=self._search_stocks,
                ),
                ToolSpec(
                    name="stock_lookup",
                    description=(
                        "Universe facts for one symbol: name, sector, industry, market cap and "
                        "exchange. With include_technicals, also score, rating, RS and stage from the "
                        "symbol's market run. Use stock_snapshot for the combined view."
                    ),
                    args_model=StockLookupArgs,
                    handler=self._stock_lookup,
                ),
                ToolSpec(
                    name="stock_snapshot",
                    description=(
                        "The combined view of one symbol: universe facts, its full candidate record "
                        "from its market's published run, theme membership, US breadth and the "
                        "watchlists that hold it. Set include_earnings or include_explanation to fold "
                        "in stored earnings freshness or brief screener breakdowns; use explain_symbol "
                        "with depth='full' for setup details and industry peers."
                    ),
                    args_model=StockSnapshotArgs,
                    handler=self._stock_snapshot,
                ),
                ToolSpec(
                    name="breadth_snapshot",
                    description=(
                        "US market breadth (stocks up and down 4%+, 5- and 10-day ratios) for the last "
                        "N trading days. market_overview carries only the latest day."
                    ),
                    args_model=BreadthSnapshotArgs,
                    handler=self._breadth_snapshot,
                ),
                ToolSpec(
                    name="market_calendar_status",
                    description=(
                        "Return the canonical market-calendar facts for one market: market_now, "
                        "market_date, is_trading_day, is_market_open and "
                        "last_completed_trading_day, the session a published run must carry. "
                        "Read-only; no trading decision."
                    ),
                    args_model=MarketCalendarStatusArgs,
                    handler=self._market_calendar_status,
                ),
                ToolSpec(
                    name="earnings_lookup",
                    description=(
                        "Read the stored earnings-calendar observation for one symbol: next_earnings_date, "
                        "event_calendar_as_of_date, freshness_status, date_confirmation and machine-readable "
                        "reasons. Missing or stale facts are named, never filled in. The only tool "
                        "that reports earnings dates."
                    ),
                    args_model=EarningsLookupArgs,
                    handler=self._earnings_lookup,
                ),
                ToolSpec(
                    name="rs_line_summary",
                    description=(
                        "Summarize one symbol's RS line against its market's benchmark over a period: "
                        "price return and range, RS-line change and high, blue-dot dates and the last "
                        "10 sessions. Reads cached prices only and reports available=false when the "
                        "cache lacks them."
                    ),
                    args_model=RsLineSummaryArgs,
                    handler=self._rs_line_summary,
                ),
                ToolSpec(
                    name="options_analytics",
                    description=(
                        "US-only published options analytics: the command center (max pain, GEX, IV, "
                        "activity per tracked symbol) or, with symbol, one symbol's detail with strike "
                        "points and history. stale=true means a newer equity run exists."
                    ),
                    args_model=OptionsAnalyticsArgs,
                    handler=self._options_analytics,
                ),
                ToolSpec(
                    name="daily_digest",
                    description=(
                        "The narrative daily digest: market stance, leaders, themes, watchlist "
                        "highlights and risk notes. Use market_overview for run-level facts and freshness."
                    ),
                    args_model=DailyDigestArgs,
                    handler=self._daily_digest,
                ),
            )
        }

    def list_tools(self) -> list[dict[str, Any]]:
        """Return MCP tool definitions."""

        return [
            {
                "name": spec.name,
                "description": spec.description,
                "inputSchema": spec.args_model.model_json_schema(),
                "annotations": dict(spec.annotations),
            }
            for spec in self._tool_specs.values()
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Validate, execute, and format an MCP tool call."""

        spec = self._tool_specs.get(name)
        if spec is None:
            return self._tool_error(
                f"Unknown tool: {name}",
                code="unknown_tool",
                details={"available_tools": sorted(self._tool_specs)},
            )

        try:
            parsed_args = spec.args_model.model_validate(arguments or {})
        except ValidationError as exc:
            return self._tool_error(
                f"Invalid arguments for {name}",
                code="invalid_arguments",
                # loc/msg/type only: ctx carries the original exception object,
                # which the JSON envelope cannot serialise.
                details={
                    "errors": [
                        {
                            "loc": list(error.get("loc", ())),
                            "msg": error.get("msg"),
                            "type": error.get("type"),
                        }
                        for error in exc.errors()
                    ]
                },
            )

        try:
            payload = spec.handler(parsed_args).model_dump(mode="json")
        except ValidationError as exc:
            # ValidationError subclasses ValueError, so without this clause a
            # stored row the schema rejects reads as invalid_arguments - the
            # caller's request was fine, the persisted data is not.
            logger.warning("Stored data rejected by the schema in %s: %s", name, exc)
            return self._tool_error(
                f"{name} could not read the stored row",
                code="invalid_stored_data",
                details={
                    "errors": [
                        {"loc": list(error.get("loc", ())), "msg": error.get("msg"), "type": error.get("type")}
                        for error in exc.errors()
                    ]
                },
            )
        except StoredFeatureRunInvalid as exc:
            logger.warning("Stored feature run rejected in %s: %s", name, exc)
            return self._tool_error(
                f"{name} could not read the stored feature run",
                code="invalid_stored_data",
                details={"message": str(exc)},
            )
        except CandidateMarketRunUnavailable as exc:
            return self._tool_error(
                "Requested candidate market publication is unavailable",
                code="market_run_unavailable",
                details={"message": str(exc)},
            )
        except ValueError as exc:
            return self._tool_error(
                f"Invalid arguments for {name}",
                code="invalid_arguments",
                details={"message": str(exc)},
            )
        except ToolSourceUnavailable as exc:
            # The message is written for the caller; the cause belongs in the
            # log, otherwise an expired calendar and a missing data root look
            # identical from the outside.
            logger.warning(
                "%s unavailable (%s)", name, exc.code, exc_info=exc.__cause__ or exc
            )
            return self._tool_error(exc.message, code=exc.code)
        except Exception as exc:  # pragma: no cover - defensive guard
            logger.exception("Unhandled MCP tool failure for %s", name)
            return self._tool_error(
                f"{name} failed: {exc}",
                code="tool_execution_failed",
            )

        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, separators=(",", ":"), sort_keys=True),
                }
            ],
            "structuredContent": payload,
        }

    # ------------------------------------------------------------------
    # Canonical calendar and stored earnings facts (read-only)
    # ------------------------------------------------------------------
    @staticmethod
    def _calendar_unavailable(
        message: str = "The canonical market calendar could not be loaded.",
    ) -> ToolSourceUnavailable:
        """Build the one error every calendar failure reports."""
        return ToolSourceUnavailable("calendar_unavailable", message)

    def _calendar(self) -> Any:
        """Return the canonical calendar service.

        The process-scoped instance is built by the process lifecycle - the
        FastAPI lifespan, the Celery worker and the stdio entry point all call
        ``initialize_process_runtime_services()`` - so the resolver is the only
        way to reach it. There is no second, privately built calendar; the
        constructor argument stays for tests that inject a double.
        """
        if self._calendar_service is not None:
            return self._calendar_service
        return get_market_calendar_service()

    def _calendar_error(self, market: str, exc: BaseException) -> ToolSourceUnavailable:
        """Log the cause and report the one calendar failure code."""
        # The message is written for the caller; the cause belongs in the log,
        # otherwise an expired calendar and a missing data root look identical.
        logger.warning(
            "calendar lookup failed for %s: %s",
            market,
            type(exc).__name__,
            exc_info=True,
        )
        return self._calendar_unavailable(
            "The canonical market calendar could not answer for this market."
        )

    def _earnings_reference_date(self, symbol: str, now: datetime) -> tuple[date, str]:
        """Calendar date the earnings freshness is measured against.

        Returns the date and the basis it came from: ``market`` when the
        symbol's own market answered, ``eastern`` for a plain US ticker, and
        ``eastern_fallback`` when a suffixed symbol's calendar was unavailable
        and the Eastern date had to stand in. The basis travels to the caller so
        a successful answer cannot be mistaken for market-local evidence.
        """
        market = market_symbol_suffix_registry.market_for_symbol(symbol)
        if market is None:
            return to_eastern_date(now), "eastern"
        try:
            market_date = self._calendar().market_now(market, now=now).date()
        except Exception as exc:  # noqa: BLE001 - the read must stay available
            logger.warning(
                "market date for %s (%s) unavailable, using the Eastern date: %s",
                symbol,
                market,
                type(exc).__name__,
            )
            return to_eastern_date(now), "eastern_fallback"
        return market_date, "market"

    def _now(self) -> datetime:
        current = self._now_provider()
        return current if current.tzinfo is not None else current.replace(tzinfo=UTC)

    def _market_calendar_status(self, args: MarketCalendarStatusArgs) -> ToolEnvelope:
        """Return the canonical calendar facts the run-freshness check needs.

        ``last_completed_trading_day`` is the day a published run must carry: a
        run is published after the close, so while a session is running the
        newest run that can exist belongs to the previous session. Judging
        freshness against anything later would call that run stale for the whole
        session. ``is_market_open`` answers "a session is running now" for
        consumers that need it; it does not change what counts as fresh.
        """

        # Resolving the calendar is a lookup of its own: the process-scoped
        # service builds the coverage registry on first use, and a malformed
        # manifest raises CalendarManifestError - a ValueError. It must not be
        # reported as a bad market, so it is guarded separately.
        try:
            calendar = self._calendar()
        except Exception as exc:  # noqa: BLE001 - provider/catalog drift
            raise self._calendar_error(args.market, exc) from exc

        try:
            market = calendar.normalize_market(args.market)
        except ValueError as exc:
            raise ValueError(f"Unsupported market: {args.market}") from exc
        except Exception as exc:  # noqa: BLE001 - provider/catalog drift
            raise self._calendar_error(args.market, exc) from exc

        now = self._now()
        try:
            market_now = calendar.market_now(market, now=now)
            market_date = market_now.date()
            is_trading_day = bool(calendar.is_trading_day(market, market_date))
            last_completed = calendar.last_completed_trading_day(market, now=now)
            market_timezone = str(calendar.market_timezone(market))
            is_open = bool(calendar.is_market_open(market, now=now))
        except Exception as exc:  # noqa: BLE001 - missing coverage, provider drift
            raise self._calendar_error(market, exc) from exc

        if is_open:
            summary = (
                f"{market} is in session on {market_date.isoformat()}; the last completed "
                f"session is {last_completed.isoformat()}."
            )
        elif is_trading_day:
            summary = (
                f"{market} has a session on {market_date.isoformat()} that is not open now; "
                f"the last completed session is {last_completed.isoformat()}."
            )
        else:
            summary = (
                f"{market} has no session on {market_date.isoformat()}; the last completed "
                f"session is {last_completed.isoformat()}."
            )

        payload = {
            "market": market,
            "market_timezone": market_timezone,
            "market_now": market_now.isoformat(),
            "market_date": market_date.isoformat(),
            "is_trading_day": is_trading_day,
            "is_market_open": is_open,
            "last_completed_trading_day": last_completed.isoformat(),
            "calendar_source": _CALENDAR_SOURCE,
        }

        facts = self._facts(
            {key: value for key, value in payload.items() if key != "calendar_source"},
            _CALENDAR_SOURCE,
            as_of=market_date,
            key_dates={"last_completed_trading_day": last_completed},
        )

        return self._envelope(
            summary,
            facts=facts,
            citations=[
                self._citation(
                    _CALENDAR_SOURCE,
                    "canonical market calendar",
                    f"market={market}, day={market_date.isoformat()}",
                    market_date,
                )
            ],
            next_actions=[],
            freshness=self._freshness(
                market_date,
                generated_at=now,
                market_calendar=_CALENDAR_SOURCE,
            ),
            **payload,
        )

    def _build_earnings_observation(
        self,
        symbol: str,
        row: StockFundamental | None,
        now: datetime,
    ) -> tuple[dict[str, Any], str]:
        """Compute canonical stored earnings observation payload and summary."""
        rules = yahoo_earnings_calendar
        # Freshness is judged in the symbol's own market date: 0700.HK at 08:00
        # HKT must not be measured against the previous Eastern date. A plain
        # US ticker has no suffix and keeps the Eastern date the scanners use.
        reference, reference_basis = self._earnings_reference_date(symbol, now)

        payload: dict[str, Any] = {
            "symbol": symbol,
            "next_earnings_date": None,
            "event_calendar_as_of_date": None,
            "source": _EARNINGS_SOURCE,
            "freshness_status": "unknown",
            "date_confirmation": "unknown",
            "available": False,
            "reasons": [],
            "generated_at": now.isoformat(),
            "freshness_reference_date": reference.isoformat(),
            "freshness_reference_basis": reference_basis,
            "event_calendar_max_age_days": rules.EVENT_CALENDAR_MAX_AGE_DAYS,
            "event_calendar_producer_refresh_after_days": (
                rules.EVENT_CALENDAR_PRODUCER_REFRESH_AFTER_DAYS
            ),
            "event_calendar_future_tolerance_days": rules.EVENT_CALENDAR_FUTURE_TOLERANCE_DAYS,
        }

        if row is None:
            payload["reasons"].append("symbol_not_found")
            summary = f"No stored earnings observation exists for {symbol}."
        else:
            observed = row.event_calendar_as_of_date
            if observed is None:
                payload["reasons"].append("observation_date_missing")
                summary = (
                    f"{symbol} has no event-calendar observation date; the freshness is unknown."
                )
            else:
                payload["event_calendar_as_of_date"] = observed.isoformat()
                age_days = (reference - observed).days
                payload["observation_age_days"] = age_days

                if not rules.is_event_calendar_observation_fresh(observed, reference_date=reference):
                    # The canonical rule decides; the branch only names the side.
                    if age_days > rules.EVENT_CALENDAR_MAX_AGE_DAYS:
                        payload["freshness_status"] = "stale"
                        payload["reasons"].append("observation_stale")
                        summary = (
                            f"The earnings observation for {symbol} is {age_days} days old "
                            f"and no longer counts as evidence."
                        )
                    else:
                        payload["freshness_status"] = "invalid"
                        payload["reasons"].append("observation_date_in_future")
                        summary = (
                            f"The earnings observation for {symbol} is dated in the future, "
                            "beyond the accepted tolerance."
                        )
                else:
                    payload["freshness_status"] = "ok"
                    stored_next, is_evidence = rules.persisted_next_earnings_date(
                        {
                            "event_calendar_as_of_date": observed,
                            "next_earnings_date": row.next_earnings_date,
                        },
                        as_of_date=reference,
                    )
                    if not is_evidence:
                        # The column is a SQL date and the canonical helper
                        # treats a missing date as usable evidence, so the only
                        # remaining cause is a date before the reference date.
                        # With a weekly producer cadence that is a normal state,
                        # not damaged storage: report it as stale.
                        payload["freshness_status"] = "stale"
                        payload["reasons"].append("earnings_date_in_past")
                        summary = (
                            f"The earnings observation for {symbol} is current, but its stored "
                            f"date {row.next_earnings_date.isoformat()} has already passed."
                        )
                    elif stored_next is None:
                        payload["available"] = True
                        payload["reasons"].extend(
                            ["no_upcoming_earnings_date", "date_confirmation_unrecorded"]
                        )
                        summary = (
                            f"The earnings observation for {symbol} is current and reports no "
                            "upcoming date."
                        )
                    else:
                        payload["next_earnings_date"] = stored_next.isoformat()
                        payload["available"] = True
                        payload["reasons"].append("date_confirmation_unrecorded")
                        summary = (
                            f"The earnings observation for {symbol} is current; the next stored "
                            f"date is {stored_next.isoformat()}, unconfirmed."
                        )

        return payload, summary

    def _earnings_lookup(self, args: EarningsLookupArgs) -> ToolEnvelope:
        """Read one stored earnings observation; never fetch, never guess.

        The freshness verdict comes from ``app.services.yahoo_earnings_calendar``
        - the same module the scanners use. This handler only names *which*
        side of the window was missed; it re-derives no threshold.

        Contract notes (kept from the temporary gateway, deviations named):

        * ``available`` answers "is there a usable observation", not "is a date
          known": a fresh observation that knows of no upcoming date is
          ``available=True`` with
          ``reasons=["no_upcoming_earnings_date", "date_confirmation_unrecorded"]``.
        * ``date_confirmation`` stays ``unknown``: ``stock_fundamentals`` stores
          no confirmation proof, so neither ``confirmed`` nor ``estimated`` can
          be claimed.
        * Deviations from the gateway: a malformed symbol and an unreadable
          database are ``isError`` responses here (``invalid_arguments`` /
          ``database_unavailable``) instead of a success payload, because a
          consumer must not read a filled-in envelope off a failed lookup.
        """

        now = self._now()
        try:
            with self._session_scope() as db:
                row = (
                    db.query(StockFundamental)
                    .filter(StockFundamental.symbol == args.symbol)
                    .first()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed on every driver error
            logger.warning("earnings lookup failed for %s: %s", args.symbol, type(exc).__name__)
            raise ToolSourceUnavailable(
                "database_unavailable",
                "The stored earnings observation could not be read.",
            ) from exc

        payload, summary = self._build_earnings_observation(args.symbol, row, now)

        fact_keys = (
            "symbol",
            "freshness_status",
            "date_confirmation",
            "available",
            "event_calendar_as_of_date",
            "next_earnings_date",
            "observation_age_days",
        )
        facts = self._facts(
            {key: payload[key] for key in fact_keys if payload.get(key) is not None},
            _EARNINGS_SOURCE,
        )

        next_actions: list[str] = []
        if payload["freshness_status"] == "stale":
            next_actions.append(
                "Refresh the fundamentals snapshot before treating this date as evidence."
            )
        elif payload["freshness_status"] == "invalid":
            next_actions.append("Inspect the stored event-calendar observation for this symbol.")
        elif not payload["available"]:
            next_actions.append("No usable observation is stored for this symbol.")

        return self._envelope(
            summary,
            facts=facts,
            citations=[
                self._citation(
                    "stock_fundamentals",
                    "stored event-calendar observation",
                    f"symbol={args.symbol}",
                    payload["event_calendar_as_of_date"],
                )
            ],
            next_actions=next_actions,
            freshness=self._freshness(
                None,
                generated_at=now,
                earnings_calendar=_EARNINGS_SOURCE,
                fundamentals="stock_fundamentals",
            ),
            **payload,
        )

    def _market_overview(self, args: MarketOverviewArgs) -> ToolEnvelope:
        selected_as_of = args.as_of_date
        with self._uow_scope() as uow:
            db = uow.session
            if args.market is None:
                selected_run = resolve_latest_published_run(uow, as_of_date=selected_as_of)
            else:
                resolved = resolve_published_run_for_market(
                    uow, args.market, as_of_date=selected_as_of
                )
                selected_run = resolved.run if resolved is not None else None
            previous_run = (
                previous_published_run_for_market(uow, selected_run)
                if selected_run is not None
                else None
            )
            breadth_run = self._breadth_run(
                uow, selected_run, args.market or feature_run_market(selected_run)
            )
            breadth = self._latest_breadth(
                db, selected_as_of or getattr(breadth_run, "as_of_date", None)
            )
            alerts = self._recent_alerts(db, limit=5)
            tasks = self._task_rows(db)

        comparison = None
        if selected_run is not None and previous_run is not None:
            comparison = self._compare_runs_payload(previous_run.id, selected_run.id, limit=5)

        top_candidates: list[dict[str, Any]] = []
        if selected_run is not None:
            with self._uow_scope() as uow:
                page = uow.feature_store.query_run_as_scan_results(
                    selected_run.id,
                    QuerySpec(page=PageSpec(page=1, per_page=5)),
                    include_sparklines=False,
                    include_setup_payload=False,
                )
                top_candidates = [self._candidate_record(item) for item in page.items]

        failed_tasks = [
            task
            for task in tasks
            if (task.get("last_run") or {}).get("status") == "failed"
        ]
        summary_parts: list[str] = []
        next_actions: list[str] = []
        facts: list[ToolFact] = []
        citations: list[ToolCitation] = []

        if selected_run is None:
            summary_parts.append("No published feature run is available.")
            next_actions.append("Publish a feature run before using market_overview.")
        else:
            summary_parts.append(
                f"Published feature run {selected_run.id} is available for {selected_run.as_of_date.isoformat()}."
            )
            facts.extend(
                [
                    self._fact("latest_run_id", selected_run.id, "feature_runs", selected_run.as_of_date),
                    self._fact("latest_run_status", _status_value(selected_run.status), "feature_runs", selected_run.as_of_date),
                ]
            )
            citations.append(
                self._citation(
                    "feature_run",
                    f"Feature run {selected_run.id}",
                    f"feature_runs:{selected_run.id}",
                    selected_run.as_of_date,
                )
            )
            if comparison is not None:
                diff_summary = comparison["summary"]
                summary_parts.append(
                    f"Versus run {comparison['run_a']['id']}, the latest run added {len(comparison['added'])} symbols, removed {len(comparison['removed'])}, and recorded {len(comparison['movers'])} movers."
                )
                facts.append(
                    self._fact(
                        "avg_score_change",
                        diff_summary["avg_score_change"],
                        "feature_run_compare",
                        selected_run.as_of_date,
                    )
                )

        if breadth is None:
            summary_parts.append("No breadth snapshot is available for the requested date.")
            next_actions.append("Calculate market breadth to complete the market overview.")
        else:
            summary_parts.append(f"Breadth data is available for {breadth.date.isoformat()}.")
            facts.extend(
                [
                    self._fact("breadth_up_4pct", breadth.stocks_up_4pct, "market_breadth", breadth.date),
                    self._fact("breadth_down_4pct", breadth.stocks_down_4pct, "market_breadth", breadth.date),
                ]
            )
            citations.append(
                self._citation(
                    "market_breadth",
                    f"Breadth snapshot {breadth.date.isoformat()}",
                    f"market_breadth:{breadth.date.isoformat()}",
                    breadth.date,
                )
            )

        unavailable = {}
        if alerts is None:  # economic authority: not a measured zero
            summary_parts.append("Theme alerts are unavailable under economic Theme authority.")
            unavailable["theme_alerts"] = "not_defined_for_economic_taxonomy"
            alerts = []
        else:
            summary_parts.append(f"{len(alerts)} recent unread theme alerts are in scope.")
            facts.append(self._fact("unread_theme_alerts", len(alerts), "theme_alerts"))
        if alerts:
            next_actions.append("Review unread theme alerts for new or accelerating themes.")
            citations.extend(
                [
                    self._citation(
                        "theme_alert",
                        alert["title"],
                        f"theme_alerts:{alert['id']}",
                        alert["triggered_at"][:10] if alert.get("triggered_at") else None,
                    )
                    for alert in alerts[:3]
                ]
            )

        summary_parts.append(f"{len(failed_tasks)} scheduled tasks most recently failed.")
        facts.append(self._fact("failed_scheduled_tasks", len(failed_tasks), "task_execution_history"))
        if failed_tasks:
            next_actions.append("Investigate failed scheduled tasks before trusting stale market state.")
            citations.extend(
                [
                    self._citation(
                        "scheduled_task",
                        task["display_name"],
                        f"scheduled_tasks:{task['name']}",
                        (self._last_run(task).get("started_at") or "")[:10] or None,
                    )
                    for task in failed_tasks[:3]
                ]
            )

        return self._envelope(
            " ".join(summary_parts),
            facts=facts,
            citations=citations,
            next_actions=next_actions,
            freshness=self._freshness(
                as_of_date=(selected_run.as_of_date if selected_run is not None else selected_as_of),
                feature_run=selected_run.published_at.isoformat() if selected_run and selected_run.published_at else None,
                market_breadth=breadth.date.isoformat() if breadth is not None else None,
                theme_alerts=alerts[0]["triggered_at"] if alerts else None,
                task_execution_history=self._last_run(failed_tasks[0]).get("started_at") if failed_tasks else None,
            ),
            runs={
                "selected": self._run_record(selected_run),
                "previous": self._run_record(previous_run),
                "comparison": comparison,
            },
            breadth=self._breadth_record(breadth),
            alerts=alerts,
            tasks=failed_tasks or tasks[:_MARKET_OVERVIEW_TASK_LIMIT],
            top_candidates=top_candidates,
            **({"unavailable": unavailable} if unavailable else {}),
        )

    def _compare_feature_runs(self, args: CompareFeatureRunsArgs) -> ToolEnvelope:
        with self._uow_scope() as uow:
            run_a, run_b = self._resolve_compare_runs(uow, args)
        if run_a is None or run_b is None:
            return self._envelope(
                "Two published feature runs are required for comparison.",
                facts=[],
                citations=[],
                next_actions=["Publish another feature run or provide explicit run_a and run_b values."],
                freshness=self._freshness(),
                runs={"requested": {"run_a": args.run_a, "run_b": args.run_b, "market": args.market}},
            )

        comparison = self._compare_runs_payload(run_a.id, run_b.id, args.limit)
        return self._envelope(
            f"Compared published runs {run_a.id} ({run_a.as_of_date.isoformat()}) and {run_b.id} ({run_b.as_of_date.isoformat()}): {len(comparison['added'])} added, {len(comparison['removed'])} removed, {len(comparison['movers'])} movers.",
            facts=[
                self._fact("run_a_id", run_a.id, "feature_runs", run_a.as_of_date),
                self._fact("run_b_id", run_b.id, "feature_runs", run_b.as_of_date),
                self._fact("upgraded_count", comparison["summary"]["upgraded_count"], "feature_run_compare", run_b.as_of_date),
                self._fact("downgraded_count", comparison["summary"]["downgraded_count"], "feature_run_compare", run_b.as_of_date),
            ],
            citations=[
                self._citation("feature_run", f"Feature run {run_a.id}", f"feature_runs:{run_a.id}", run_a.as_of_date),
                self._citation("feature_run", f"Feature run {run_b.id}", f"feature_runs:{run_b.id}", run_b.as_of_date),
            ],
            next_actions=[],
            freshness=self._freshness(
                as_of_date=run_b.as_of_date,
                feature_run_compare=run_b.as_of_date.isoformat(),
            ),
            runs={
                "run_a": comparison["run_a"],
                "run_b": comparison["run_b"],
            },
            added=comparison["added"],
            removed=comparison["removed"],
            movers=comparison["movers"],
            summary_stats=comparison["summary"],
        )

    def _find_candidates(self, args: FindCandidatesArgs) -> ToolEnvelope:
        market = args.market
        with self._uow_scope() as uow:
            db = uow.session
            latest_run = (
                self._published_candidate_market_run(db, market)
                if market is not None else resolve_latest_published_run(uow)
            )
            if latest_run is None:
                return self._envelope(
                    "No published feature run is available for candidate search.",
                    facts=[],
                    citations=[],
                    next_actions=["Publish a feature run before using find_candidates."],
                    freshness=self._freshness(),
                    symbols=[],
                )

            watchlist_scope = None
            if args.universe and args.universe.lower() not in {"all", "latest_published"}:
                watchlist_scope = self._resolve_named(db, UserWatchlist, args.universe)
                if watchlist_scope is None:
                    return self._envelope(
                        f"Universe scope {args.universe!r} was not found as a watchlist.",
                        facts=[],
                        citations=[],
                        next_actions=["Use 'all' or pass the name of an existing watchlist."],
                        freshness=self._freshness(as_of_date=latest_run.as_of_date),
                        symbols=[],
                    )

            preset = None
            if args.preset is not None:
                preset = self._resolve_named(db, FilterPreset, args.preset)
                if preset is None:
                    return self._envelope(
                        f"Filter preset {args.preset!r} was not found.",
                        facts=[],
                        citations=[],
                        next_actions=["Use list_presets to see available saved filter presets."],
                        freshness=self._freshness(as_of_date=latest_run.as_of_date),
                        symbols=[],
                    )

        profile = StrategyProfileService().get_profile(args.profile) if args.profile else None
        expression = self._candidate_expression(args.filters, preset, profile, today=latest_run.as_of_date)
        # A caller who sets either sort key owns the sort; otherwise a preset's stored sort applies.
        caller_sorts = bool({"sort_field", "sort_order"} & args.filters.model_fields_set)
        preset_sort = self._preset_sort(preset) if preset is not None and not caller_sorts else None
        sort = preset_sort or SortSpec(field=args.filters.sort_field, order=SortOrder(args.filters.sort_order))
        if watchlist_scope is not None:
            symbols = self._find_candidates_for_watchlist(
                latest_run.id, watchlist_scope.id, expression, sort, args.limit
            )
        else:
            symbols = self._find_candidates_for_run(latest_run.id, expression, sort, args.limit)

        scope_label = (
            watchlist_scope.name if watchlist_scope is not None
            else f"published {market} market run" if market is not None
            else "latest published run"
        )
        run_record = self._market_run_record(latest_run, market)
        scope = {"type": "watchlist" if watchlist_scope is not None else "published_run", "value": scope_label}
        if market is not None:
            scope["market"] = market
        next_actions: list[str] = []
        if not symbols:
            next_actions.append("Broaden the filter thresholds or use a wider universe scope.")
        citations = [
            self._citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date),
        ]
        # preset and profile appear only when requested, so the default response keeps its shape.
        requested: dict[str, Any] = {}
        if preset is not None:
            citations.append(self._citation("filter_preset", preset.name, f"filter_presets:{preset.id}"))
            requested["preset"] = {
                "id": preset.id,
                "name": preset.name,
                "sort_by": preset.sort_by,
                "sort_order": preset.sort_order,
                "sort_applied": preset_sort is not None,
            }
        if profile is not None:
            requested["profile"] = profile_summary(profile)

        return self._envelope(
            f"Found {len(symbols)} candidates in {scope_label}.",
            facts=[
                self._fact("candidate_count", len(symbols), "feature_runs", latest_run.as_of_date),
                self._fact("run_id", latest_run.id, "feature_runs", latest_run.as_of_date),
            ],
            citations=citations,
            next_actions=next_actions,
            freshness=self._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
            run=run_record,
            scope=scope,
            symbols=symbols,
            **requested,
        )

    def _find_setups(self, args: FindSetupsArgs) -> ToolEnvelope:
        market = args.market
        with self._uow_scope() as uow:
            run = (
                self._published_candidate_market_run(uow.session, market)
                if market is not None else resolve_latest_published_run(uow)
            )
        if run is None:
            return self._envelope(
                "No published feature run is available for setup search.",
                facts=[],
                citations=[],
                next_actions=["Publish a feature run before using find_setups."],
                freshness=self._freshness(),
                setups=[],
            )

        spec = FilterSpec()
        if args.ready_only:
            spec.add_boolean("se_setup_ready", True)
        if args.pattern is not None:
            spec.add_categorical("se_pattern_primary", (args.pattern,))
        if args.exclude_extended:
            spec.add_boolean("se_extended_from_pivot", False)
        for field_name, value in (
            ("se_in_early_zone", args.in_early_zone),
            ("se_rs_line_new_high", args.rs_line_new_high),
            ("se_rs_line_blue_dot", args.rs_line_blue_dot),
            ("se_bb_squeeze", args.bb_squeeze),
        ):
            if value is not None:
                spec.add_boolean(field_name, value)
        spec.add_range("se_setup_score", min_value=args.min_setup_score)
        spec.add_range("se_readiness_score", min_value=args.min_readiness_score)
        spec.add_range("se_distance_to_pivot_pct", max_value=args.max_distance_to_pivot_pct)
        setups = self._find_candidates_for_run(
            run.id,
            filter_spec_to_expression(spec),
            SortSpec(field=args.sort_field, order=SortOrder(args.sort_order)),
            args.limit,
            fields=SETUP_FIELDS,
        )

        scope_label = f"published {market} market run" if market is not None else "latest published run"
        scope = {"type": "published_run", "value": scope_label}
        if market is not None:
            scope["market"] = market
        return self._envelope(
            f"Found {len(setups)} setups in {scope_label}.",
            facts=[
                self._fact("setup_count", len(setups), "feature_runs", run.as_of_date),
                self._fact("run_id", run.id, "feature_runs", run.as_of_date),
            ],
            citations=[
                self._citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date),
            ],
            next_actions=(
                ["Use explain_symbol with depth='full' for a setup's pivot and pattern evidence."]
                if setups
                else ["Relax ready_only, the pattern or the score and pivot bounds."]
            ),
            freshness=self._freshness(
                as_of_date=run.as_of_date,
                feature_run=run.published_at.isoformat() if run.published_at else None,
            ),
            run=self._market_run_record(run, market),
            scope=scope,
            setups=setups,
        )

    def _list_presets(self, args: ListPresetsArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            rows = db.query(FilterPreset).order_by(FilterPreset.position.asc(), FilterPreset.name.asc()).all()

        presets = [self._preset_record(row) for row in rows]
        profiles = [profile_summary(profile) for profile in StrategyProfileService().list_profiles().profiles]
        unreadable = [preset["name"] for preset in presets if preset["filters_invalid"]]
        next_actions = [
            "Pass a preset name or id, a profile, or both to find_candidates."
            if presets
            else "Save a filter preset on the scan page, or pass a profile to find_candidates."
        ]
        if unreadable:
            next_actions.append(
                f"Re-save {', '.join(unreadable)} on the scan page: find_candidates cannot read the stored filters."
            )
        return self._envelope(
            f"{len(presets)} saved filter presets and {len(profiles)} strategy profiles.",
            facts=[
                self._fact("preset_count", len(presets), "filter_presets"),
                self._fact("strategy_profile_count", len(profiles), "strategy_profiles"),
            ],
            citations=[
                self._citation("filter_preset", preset["name"], f"filter_presets:{preset['id']}")
                for preset in presets[:5]
            ],
            next_actions=next_actions,
            freshness=self._freshness(filter_presets="current"),
            filter_presets=presets,
            strategy_profiles=profiles,
        )

    @staticmethod
    def _preset_record(row: FilterPreset) -> dict[str, Any]:
        """A preset with only the filters it sets; an unreadable row is flagged, not fatal."""
        try:
            filters, _expression = _read_preset(row.filters)
            active, invalid = _active_filters(filters), False
        except (TypeError, ValueError):
            active, invalid = {}, True
        return {
            "id": row.id,
            "name": row.name,
            "description": row.description,
            "sort_by": row.sort_by,
            "sort_order": row.sort_order,
            "position": row.position,
            "active_filters": active,
            "filters_invalid": invalid,
        }

    def _explain_symbol(self, args: ExplainSymbolArgs) -> ToolEnvelope:
        """Build the explanation for one symbol from its market's published run.

        Only the market and global pointers qualify: explain_symbol reports a
        missing publication rather than reading an unpointed run.
        """
        explain_use_case = ExplainStockUseCase()
        with self._uow_scope() as uow:
            resolved = resolve_published_run_for_symbol(
                uow, args.symbol, allow_published_scan=False
            )
            latest_run = resolved.run if resolved is not None else None
            if latest_run is None:
                return self._envelope(
                    "No published feature run is available for symbol explanation.",
                    facts=[],
                    citations=[],
                    next_actions=["Publish a feature run before using explain_symbol."],
                    freshness=self._freshness(),
                    symbol=args.symbol,
                )

            row = uow.feature_store.get_row_by_symbol(latest_run.id, args.symbol)
            scan_item = uow.feature_store.get_by_symbol_for_run(
                latest_run.id,
                args.symbol,
                include_sparklines=False,
                include_setup_payload=True,
            )
            if row is None:
                return self._envelope(
                    f"{args.symbol} is not present in the latest published feature run.",
                    facts=[self._fact("symbol", args.symbol, "feature_runs", latest_run.as_of_date)],
                    citations=[self._citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date)],
                    next_actions=["Try a symbol that exists in the latest published run."],
                    freshness=self._freshness(as_of_date=latest_run.as_of_date),
                    symbol=args.symbol,
                )
            if scan_item is None:
                return self._envelope(
                    f"{args.symbol} could not be mapped from the latest published feature run.",
                    facts=[self._fact("symbol", args.symbol, "feature_runs", latest_run.as_of_date)],
                    citations=[self._citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date)],
                    next_actions=["Inspect the stored feature row for missing detail fields."],
                    freshness=self._freshness(as_of_date=latest_run.as_of_date),
                    symbol=args.symbol,
                )

            explanation_item = explain_use_case._build_item_from_feature_row(row)
            explanation = self._build_stock_explanation(explain_use_case, explanation_item)
            explanation_payload = ExplainResponse.from_domain(explanation).model_dump(mode="json")
            peers = []
            setup_payload = None
            if args.depth == "full":
                group_name = scan_item.extended_fields.get("ibd_industry_group")
                if group_name:
                    peers = [
                        self._candidate_record(peer)
                        for peer in uow.feature_store.get_peers_by_industry_for_run(latest_run.id, group_name)
                        if peer.symbol != args.symbol
                    ][:5]
                setup_payload = uow.feature_store.get_setup_payload_for_run(latest_run.id, args.symbol)

        composite_score = explanation.composite_score
        if composite_score is None:
            summary = (
                f"{args.symbol} is rated {explanation.rating} in published run {latest_run.id} "
                "with no composite score yet."
            )
        else:
            summary = (
                f"{args.symbol} is rated {explanation.rating} in published run {latest_run.id} "
                f"with composite score {round(composite_score, 2)}."
            )
        if scan_item.extended_fields.get("stage") is not None:
            summary += f" It is currently classified as stage {scan_item.extended_fields['stage']}."

        return self._envelope(
            summary,
            facts=[
                self._fact("symbol", args.symbol, "feature_runs", latest_run.as_of_date),
                self._fact(
                    "composite_score",
                    round(composite_score, 2) if composite_score is not None else None,
                    "feature_runs",
                    latest_run.as_of_date,
                ),
                self._fact("rating", explanation.rating, "feature_runs", latest_run.as_of_date),
            ],
            citations=[
                self._citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date),
            ],
            next_actions=[] if explanation_payload["screener_explanations"] else ["Inspect the stored screener payload for missing breakdowns."],
            freshness=self._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
            symbol=args.symbol,
            depth=args.depth,
            run=self._run_record(latest_run),
            result=self._candidate_record(scan_item),
            explanation=explanation_payload,
            peers=peers,
            setup_payload=setup_payload if args.depth == "full" else None,
        )

    def _list_watchlists(self, args: ListWatchlistsArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            item_counts = dict(
                db.query(WatchlistItem.watchlist_id, func.count(WatchlistItem.id))
                .group_by(WatchlistItem.watchlist_id)
                .all()
            )
            rows = db.query(UserWatchlist).order_by(UserWatchlist.position.asc(), UserWatchlist.name.asc()).all()

        watchlists = [
            {
                "id": row.id,
                "name": row.name,
                "description": row.description,
                "color": row.color,
                "position": row.position,
                "include_in_daily_scan": row.include_in_daily_scan,
                "item_count": item_counts.get(row.id, 0),
                "updated_at": row.updated_at.isoformat() if row.updated_at else None,
            }
            for row in rows
        ]
        total_items = sum(row["item_count"] for row in watchlists)
        return self._envelope(
            f"{len(watchlists)} watchlists hold {total_items} symbols.",
            facts=[
                self._fact("watchlist_count", len(watchlists), "user_watchlists"),
                self._fact("total_watchlist_items", total_items, "watchlist_items"),
            ],
            citations=[
                self._citation("watchlist", row["name"], f"user_watchlists:{row['id']}")
                for row in watchlists[:5]
            ],
            next_actions=[
                "Use watchlist_snapshot with a watchlist name to inspect its current ratings and missing symbols."
                if watchlists
                else "Create a watchlist in StockScreenClaude before using watchlist_snapshot."
            ],
            freshness=self._freshness(user_watchlists="current"),
            watchlists=watchlists,
        )

    def _watchlist_snapshot(self, args: WatchlistSnapshotArgs) -> ToolEnvelope:
        """Rate each symbol in its own market's published run."""
        with self._uow_scope() as uow:
            db = uow.session
            watchlist = self._resolve_named(db, UserWatchlist, args.watchlist)
            if watchlist is None:
                return self._envelope(
                    f"Watchlist {args.watchlist!r} was not found.",
                    facts=[],
                    citations=[],
                    next_actions=["Create the watchlist in StockScreenClaude before requesting a snapshot."],
                    freshness=self._freshness(),
                    watchlist=None,
                )

            watchlist_items = (
                db.query(WatchlistItem)
                .filter(WatchlistItem.watchlist_id == watchlist.id)
                .order_by(WatchlistItem.position.asc(), WatchlistItem.symbol.asc())
                .all()
            )
            symbols = [item.symbol for item in watchlist_items]
            listed_markets = dict(
                db.query(StockUniverse.symbol, StockUniverse.market)
                .filter(StockUniverse.active_filter(), StockUniverse.symbol.in_(symbols))
                .all()
            )
            market_of = {symbol: (listed_markets.get(symbol) or "").strip().upper() for symbol in symbols}
            run_by_market = {}
            for market in sorted(set(market_of.values()) - {""} or {""}):
                resolved = resolve_published_run_for_market(uow, market)
                if resolved is not None:
                    run_by_market[market] = resolved.run
            if not run_by_market:
                return self._envelope(
                    f"Watchlist {watchlist.name} has {len(watchlist_items)} symbols, but there is no published feature run to snapshot against.",
                    facts=[self._fact("watchlist_size", len(watchlist_items), "user_watchlists")],
                    citations=[self._citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}")],
                    next_actions=["Publish a feature run before requesting a watchlist snapshot."],
                    freshness=self._freshness(),
                    watchlist={"id": watchlist.id, "name": watchlist.name, "symbols": symbols},
                    items=[],
                    missing_symbols=[],
                )

            # The run most symbols resolve to leads; the newest breaks a tie.
            symbols_per_run = Counter(
                run_by_market[market].id for market in market_of.values() if market in run_by_market
            )
            latest_run = max(
                run_by_market.values(),
                key=lambda run: (symbols_per_run[run.id], run.as_of_date, run.id),
            )
            present = []
            missing_symbols = []
            for symbol in symbols:
                # A symbol outside the active universe has no market; the leading run rates it.
                run = run_by_market.get(market_of[symbol]) if market_of[symbol] else latest_run
                candidate = (
                    uow.feature_store.get_by_symbol_for_run(
                        run.id,
                        symbol,
                        include_sparklines=False,
                        include_setup_payload=False,
                    )
                    if run is not None
                    else None
                )
                if candidate is None:
                    missing_symbols.append(symbol)
                else:
                    present.append(candidate)

        other_runs = sorted(
            {run.id: run for run in run_by_market.values() if run.id != latest_run.id}.values(),
            key=lambda run: run.id,
        )
        run_label = (
            f"published runs {', '.join(str(run.id) for run in [latest_run, *other_runs])}"
            if other_runs
            else f"published run {latest_run.id}"
        )
        multi_run = (
            {"runs_by_market": {market: self._run_record(run) for market, run in sorted(run_by_market.items())}}
            if other_runs
            else {}
        )

        present_items = [self._candidate_record(candidate) for candidate in present]
        strongest = [
            self._candidate_record(candidate)
            for candidate in sorted(
                present,
                key=lambda row: (self._is_core_scored(row), row.composite_score or -1),
                reverse=True,
            )[:3]
        ]
        next_actions: list[str] = []
        if missing_symbols:
            next_actions.append("Review symbols missing from the latest published feature run.")

        return self._envelope(
            f"Watchlist {watchlist.name} has {len(watchlist_items)} symbols; {len(present_items)} are present in {run_label} and {len(missing_symbols)} are missing.",
            facts=[
                self._fact("watchlist_id", watchlist.id, "user_watchlists"),
                self._fact("watchlist_size", len(watchlist_items), "user_watchlists"),
                self._fact("present_in_latest_run", len(present_items), "feature_runs", latest_run.as_of_date),
            ],
            citations=[
                self._citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}"),
                *(
                    self._citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date)
                    for run in [latest_run, *other_runs]
                ),
            ],
            next_actions=next_actions,
            freshness=self._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
            watchlist={"id": watchlist.id, "name": watchlist.name},
            items=present_items,
            strongest=strongest,
            missing_symbols=missing_symbols,
            run=self._run_record(latest_run),
            **multi_run,
        )

    def _theme_state(self, args: ThemeStateArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            economic = EconomicThemeReader(db)
            if economic.source_name == "economic":
                return self._economic_theme_state(economic, args)
            if args.theme_name:
                theme = self._resolve_theme(db, args.theme_name)
                if theme is None:
                    return self._envelope(
                        f"No active theme matched {args.theme_name!r}.",
                        facts=[],
                        citations=[],
                        next_actions=["Use a broader theme name or omit theme_name to inspect the ranked theme snapshot."],
                        freshness=self._freshness(),
                        themes=[],
                    )

                metrics = (
                    db.query(ThemeMetrics)
                    .filter(ThemeMetrics.theme_cluster_id == theme.id)
                    .order_by(ThemeMetrics.date.desc())
                    .first()
                )
                constituents = (
                    db.query(ThemeConstituent)
                    .filter(ThemeConstituent.theme_cluster_id == theme.id, ThemeConstituent.is_active == True)
                    .order_by(desc(ThemeConstituent.confidence), desc(ThemeConstituent.mention_count))
                    .limit(args.limit)
                    .all()
                )
                alerts = (
                    db.query(ThemeAlert)
                    .filter(ThemeAlert.theme_cluster_id == theme.id, ThemeAlert.is_dismissed == False)
                    .order_by(ThemeAlert.triggered_at.desc())
                    .limit(args.limit)
                    .all()
                )

                theme_payload = self._theme_record(theme, metrics)
                return self._envelope(
                    f"Theme {theme.display_name} has {len(constituents)} active constituents and {len(alerts)} active alerts.",
                    facts=[
                        self._fact("theme_cluster_id", theme.id, "theme_clusters"),
                        self._fact("active_constituents", len(constituents), "theme_constituents"),
                        self._fact("active_alerts", len(alerts), "theme_alerts"),
                    ],
                    citations=[
                        self._citation("theme_cluster", theme.display_name, f"theme_clusters:{theme.id}", theme.last_seen_at.date() if theme.last_seen_at else None),
                    ],
                    next_actions=[] if alerts else ["Review the theme's latest metrics and constituent quality for new alert opportunities."],
                    freshness=self._freshness(
                        as_of_date=metrics.date if metrics is not None else None,
                        theme_metrics=metrics.date.isoformat() if metrics is not None else None,
                        theme_alerts=alerts[0].triggered_at.isoformat() if alerts else None,
                    ),
                    theme=theme_payload,
                    constituents=[self._theme_constituent_record(row) for row in constituents],
                    alerts=[self._alert_record(row) for row in alerts],
                )

            latest_metrics_date = db.query(func.max(ThemeMetrics.date)).scalar()
            ranked_themes = []
            if latest_metrics_date is not None:
                ranked_rows = (
                    db.query(ThemeCluster, ThemeMetrics)
                    .join(ThemeMetrics, ThemeMetrics.theme_cluster_id == ThemeCluster.id)
                    .filter(ThemeMetrics.date == latest_metrics_date, ThemeCluster.is_active == True)
                    .order_by(ThemeMetrics.rank.asc().nullslast(), desc(ThemeMetrics.momentum_score))
                    .limit(args.limit)
                    .all()
                )
                ranked_themes = [self._theme_record(theme, metrics) for theme, metrics in ranked_rows]

            alerts = self._recent_alerts(db, limit=min(args.limit, 10))

        return self._envelope(
            f"Theme snapshot includes {len(ranked_themes)} ranked themes and {len(alerts)} unread alerts.",
            facts=[
                self._fact("ranked_themes", len(ranked_themes), "theme_metrics", latest_metrics_date),
                self._fact("unread_alerts", len(alerts), "theme_alerts", latest_metrics_date),
            ],
            citations=[],
            next_actions=[] if ranked_themes else ["Run the theme pipeline to populate current theme metrics."],
            freshness=self._freshness(
                as_of_date=latest_metrics_date,
                theme_metrics=latest_metrics_date.isoformat() if latest_metrics_date is not None else None,
                theme_alerts=alerts[0]["triggered_at"] if alerts else None,
            ),
            themes=ranked_themes,
            alerts=alerts,
        )

    def _economic_theme_state(
        self, reader: EconomicThemeReader, args: ThemeStateArgs
    ) -> ToolEnvelope:
        catalog = reader.read_current_catalog()
        if args.theme_name:
            theme = reader.find_theme(args.theme_name)
            if theme is None:
                return self._envelope(
                    f"No published Economic Theme matched {args.theme_name!r}.",
                    facts=[],
                    citations=[],
                    next_actions=[
                        "Use a broader theme name or omit theme_name to inspect the published generation."
                    ],
                    freshness=self._freshness(),
                    themes=[],
                )
            theme_id = str(theme["economic_theme_id"])
            listed = distinct_constituents(theme, "exposure_kind")
            stocks = len({row.get("security_id") for row in listed})
            constituents = listed[: args.limit]
            return self._envelope(
                f"Economic Theme {theme['display_name']} has {stocks} published constituents.",
                facts=[
                    self._fact("economic_theme_id", theme_id, "economic_themes"),
                    self._fact(
                        "published_constituents",
                        stocks,
                        "reader_snapshot_bundles",
                    ),
                ],
                citations=[
                    self._citation(
                        "economic_theme",
                        theme["display_name"],
                        f"economic_themes:{theme_id}",
                    )
                ],
                next_actions=[],
                freshness=self._freshness(
                    theme_generation=catalog["generation_id"],
                    theme_published_at=catalog["generation"].get("published_at"),
                ),
                theme=theme,
                constituents=constituents,
                alerts=[],
                unavailable={"theme_alerts": "not_defined_for_economic_taxonomy"},
            )

        ranked_themes = reader.ranked_themes(limit=args.limit)
        return self._envelope(
            f"Published Economic Theme generation includes {len(ranked_themes)} ranked themes; legacy alerts are unavailable.",
            facts=[
                self._fact(
                    "ranked_themes", len(ranked_themes), "reader_snapshot_bundles"
                ),
                self._fact(
                    "generation_id", catalog["generation_id"], "serving_generations"
                ),
            ],
            citations=[],
            next_actions=(
                []
                if ranked_themes
                else ["Publish an Economic Theme generation with calculated metrics."]
            ),
            freshness=self._freshness(
                theme_generation=catalog["generation_id"],
                theme_published_at=catalog["generation"].get("published_at"),
            ),
            themes=ranked_themes,
            alerts=[],
            unavailable={"theme_alerts": "not_defined_for_economic_taxonomy"},
        )

    def _task_status(self, args: TaskStatusArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            task_rows = self._task_rows(db)

        if args.task_name:
            task_rows = [row for row in task_rows if row["name"] == args.task_name]
            if not task_rows:
                return self._envelope(
                    f"Task {args.task_name!r} is not registered.",
                    facts=[],
                    citations=[],
                    next_actions=[f"Use one of: {', '.join(sorted(SCHEDULED_TASKS))}"],
                    freshness=self._freshness(),
                    tasks=[],
                )

        failed = [task for task in task_rows if self._last_run(task).get("status") == "failed"]
        running = [task for task in task_rows if self._last_run(task).get("status") == "running"]
        return self._envelope(
            f"{len(task_rows)} scheduled tasks tracked; {len(failed)} recently failed and {len(running)} are currently running.",
            facts=[
                self._fact("tracked_tasks", len(task_rows), "scheduled_tasks"),
                self._fact("failed_tasks", len(failed), "task_execution_history"),
                self._fact("running_tasks", len(running), "task_execution_history"),
            ],
            citations=[
                self._citation("scheduled_task", task["display_name"], f"scheduled_tasks:{task['name']}")
                for task in task_rows[:3]
            ],
            next_actions=(["Inspect the failed task records before relying on stale outputs."] if failed else []),
            freshness=self._freshness(
                task_execution_history=self._last_run(task_rows[0]).get("started_at") if task_rows else None,
            ),
            tasks=task_rows,
        )

    def _watchlist_add(self, args: WatchlistAddArgs) -> ToolEnvelope:
        writes_enabled = bool(getattr(self._settings, "mcp_watchlist_writes_enabled", False))
        with self._session_scope() as db:
            watchlist = self._resolve_named(db, UserWatchlist, args.watchlist)
            if watchlist is None:
                return self._envelope(
                    f"Watchlist {args.watchlist!r} was not found.",
                    facts=[],
                    citations=[],
                    next_actions=["Create the watchlist in StockScreenClaude before adding symbols."],
                    freshness=self._freshness(),
                    watchlist=None,
                    added=[],
                    skipped=args.symbols,
                    writes_enabled=writes_enabled,
                )

            if not writes_enabled:
                return self._envelope(
                    "Watchlist writes are disabled for this MCP server.",
                    facts=[self._fact("writes_enabled", False, "settings")],
                    citations=[self._citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}")],
                    next_actions=["Set MCP_WATCHLIST_WRITES_ENABLED=true to allow watchlist_add."],
                    freshness=self._freshness(),
                    watchlist={"id": watchlist.id, "name": watchlist.name},
                    added=[],
                    skipped=args.symbols,
                    writes_enabled=False,
                )

            watchlist = lock_watchlist(db, watchlist.id) or watchlist
            existing_items = (
                db.query(WatchlistItem)
                .filter(WatchlistItem.watchlist_id == watchlist.id)
                .order_by(WatchlistItem.position.asc())
                .all()
            )
            watchlist_id = watchlist.id
            watchlist_name = watchlist.name
            existing_symbols = {item.symbol for item in existing_items}
            max_position = max((item.position for item in existing_items), default=-1)
            # Same rule as the REST endpoints: only active-universe symbols.
            name_map = {
                row.symbol: row.name
                for row in db.query(StockUniverse)
                .filter(
                    StockUniverse.active_filter(),
                    StockUniverse.symbol.in_(args.symbols),
                )
                .all()
            }
            skipped = [symbol for symbol in args.symbols if symbol in existing_symbols]
            invalid = [
                symbol
                for symbol in args.symbols
                if symbol not in existing_symbols and symbol not in name_map
            ]
            addable = [
                symbol
                for symbol in args.symbols
                if symbol not in existing_symbols and symbol in name_map
            ]
            # A WatchlistCapacityError is a ValueError, which call_tool reports.
            check_watchlist_capacity(len(existing_items), len(addable))

            added: list[dict[str, Any]] = []
            for symbol in addable:
                max_position += 1
                item = WatchlistItem(
                    watchlist_id=watchlist_id,
                    symbol=symbol,
                    display_name=name_map.get(symbol),
                    notes=args.reason,
                    position=max_position,
                )
                db.add(item)
                added.append({"symbol": symbol, "display_name": name_map.get(symbol), "reason": args.reason})
            db.commit()

        next_actions = []
        if skipped:
            next_actions.append("Review skipped symbols that were already present in the watchlist.")
        if invalid:
            next_actions.append("Check the invalid symbols; they are not in the active stock universe.")

        return self._envelope(
            f"Added {len(added)} symbols to watchlist {watchlist_name}; {len(skipped)} symbols were skipped"
            f" and {len(invalid)} were invalid.",
            facts=[
                self._fact("writes_enabled", True, "settings"),
                self._fact("added_count", len(added), "user_watchlists"),
                self._fact("skipped_count", len(skipped), "user_watchlists"),
                self._fact("invalid_count", len(invalid), "stock_universe"),
            ],
            citations=[self._citation("watchlist", watchlist_name, f"user_watchlists:{watchlist_id}")],
            next_actions=next_actions,
            freshness=self._freshness(),
            watchlist={"id": watchlist_id, "name": watchlist_name},
            added=added,
            skipped=skipped,
            invalid=invalid,
            writes_enabled=True,
        )

    def _group_rankings(self, args: GroupRankingsArgs) -> ToolEnvelope:
        market = args.market or "US"
        with self._session_scope() as db:
            service = get_group_rank_service()
            rankings = service.get_current_rankings(db, limit=args.limit, market=market)
            movers = service.get_rank_movers(
                db, period=args.period, limit=min(args.limit, 10), market=market
            )

        if not rankings:
            return self._envelope(
                f"No {market} IBD group ranking data is available.",
                facts=[],
                citations=[],
                next_actions=[f"Run a {market} group ranking calculation before using group_rankings."],
                freshness=self._freshness(),
                market=market,
                rankings=[],
                movers={"gainers": [], "losers": []},
            )

        ranking_date_str = rankings[0].get("date")
        ranking_date = date.fromisoformat(ranking_date_str) if ranking_date_str else None
        rank_change_key = f"rank_change_{args.period}"
        top_rankings = [
            {
                "industry_group": r["industry_group"],
                "rank": r["rank"],
                "avg_rs_rating": r.get("avg_rs_rating"),
                "num_stocks": r.get("num_stocks"),
                "top_symbol": r.get("top_symbol"),
                "rank_change": r.get(rank_change_key),
            }
            for r in rankings
        ]

        return self._envelope(
            f"Top {len(top_rankings)} {market} IBD group rankings as of {ranking_date}. "
            f"Showing {args.period} movers ({len(movers.get('gainers', []))} gainers, {len(movers.get('losers', []))} losers).",
            facts=[
                self._fact("market", market, "ibd_group_ranks", ranking_date),
                self._fact("ranking_date", str(ranking_date), "ibd_group_ranks"),
                self._fact("returned_groups", len(rankings), "ibd_group_ranks"),
                self._fact("top_group", rankings[0]["industry_group"], "ibd_group_ranks", ranking_date),
            ],
            citations=[
                self._citation(
                    "ibd_group_ranks",
                    f"{market} Group Rankings",
                    f"ibd_group_ranks:{market}:{ranking_date}",
                    ranking_date,
                )
            ],
            next_actions=[
                "Use find_candidates with industry_group filter to drill into a top-ranked group.",
                "Use explain_symbol for the top_symbol in a leading group.",
            ],
            freshness=self._freshness(as_of_date=ranking_date, ibd_group_ranks=ranking_date_str or ""),
            market=market,
            rankings=top_rankings,
            movers={
                "period": movers.get("period", args.period),
                "gainers": movers.get("gainers", []),
                "losers": movers.get("losers", []),
            },
        )

    def _search_stocks(self, args: SearchStocksArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            rows = StockUniverse.search(db, args.query, market=args.market).limit(args.limit).all()

        matches = [
            {
                "symbol": row.symbol,
                "name": row.name,
                "market": row.market,
                "exchange": row.exchange,
                "sector": row.sector,
                "industry": row.industry,
                "market_cap": row.market_cap,
                "currency": row.currency,
            }
            for row in rows
        ]
        where = f" in {args.market}" if args.market else ""
        return self._envelope(
            f"Found {len(matches)} active stocks matching {args.query!r}{where}.",
            facts=[self._fact("match_count", len(matches), "stock_universe")],
            citations=[
                self._citation("stock_universe", match["symbol"], f"stock_universe:{match['symbol']}")
                for match in matches[:5]
            ],
            next_actions=(
                ["Use stock_snapshot or explain_symbol with a returned symbol."]
                if matches
                else ["Try a shorter ticker or company-name fragment, or omit market."]
            ),
            freshness=self._freshness(stock_universe="current"),
            query=args.query,
            market=args.market,
            matches=matches,
        )

    def _stock_lookup(self, args: StockLookupArgs) -> ToolEnvelope:
        with self._uow_scope() as uow:
            stock = (
                uow.session.query(StockUniverse)
                .filter(StockUniverse.symbol == args.symbol, StockUniverse.is_active.is_(True))
                .first()
            )
            if stock is None:
                return self._envelope(
                    f"Symbol {args.symbol!r} was not found in the active stock universe.",
                    facts=[],
                    citations=[],
                    next_actions=["Verify the ticker symbol or check if it was delisted."],
                    freshness=self._freshness(),
                    stock=None,
                    technicals=None,
                )
            resolved = (
                resolve_published_run_for_symbol(uow, args.symbol, market=stock.market)
                if args.include_technicals
                else None
            )
            run = resolved.run if resolved is not None else None
            row = (
                uow.feature_store.get_by_symbol_for_run(
                    run.id,
                    args.symbol,
                    include_sparklines=False,
                    include_setup_payload=False,
                )
                if run is not None
                else None
            )

        stock_info = {
            "symbol": stock.symbol,
            "name": stock.name,
            "sector": stock.sector,
            "industry": stock.industry,
            "market_cap": stock.market_cap,
            "exchange": stock.exchange,
        }

        technicals = None
        if row is not None:
            extended = getattr(row, "extended_fields", {}) or {}
            technicals = {
                "run_id": run.id,
                "as_of_date": run.as_of_date.isoformat(),
                "run_source": resolved.source,
                "composite_score": row.composite_score,
                "overall_rating": row.rating,
                "rs_rating": extended.get("rs_rating"),
                "stage": extended.get("stage"),
                "current_price": row.current_price,
            }

        run_date = run.as_of_date if run is not None else None
        facts = [
            self._fact("symbol", stock.symbol, "stock_universe"),
            self._fact("name", stock.name, "stock_universe"),
            self._fact("sector", stock.sector, "stock_universe"),
        ]
        citations = [self._citation("stock_universe", stock.symbol, f"stock_universe:{stock.symbol}")]
        if technicals:
            facts.append(self._fact("composite_score", technicals["composite_score"], "feature_runs", run_date))

        return self._envelope(
            f"{stock.symbol} ({stock.name}) — {stock.sector} / {stock.industry}."
            + (f" Score {technicals['composite_score']}, RS {technicals['rs_rating']}, Stage {technicals['stage']}." if technicals else ""),
            facts=facts,
            citations=citations,
            next_actions=["Use explain_symbol for a detailed breakdown." if technicals else "Run a feature snapshot to get technicals."],
            freshness=self._freshness(
                as_of_date=run_date,
                stock_universe="current",
                **({"feature_run": run_date.isoformat()} if run_date else {}),
            ),
            stock=stock_info,
            technicals=technicals,
        )

    def _stock_snapshot(self, args: StockSnapshotArgs) -> ToolEnvelope:
        earnings_payload: dict[str, Any] | None = None
        explanation_payload: dict[str, Any] | None = None
        with self._uow_scope() as uow:
            db = uow.session
            stock = (
                db.query(StockUniverse)
                .filter(StockUniverse.symbol == args.symbol, StockUniverse.is_active.is_(True))
                .first()
            )
            if stock is None:
                return self._envelope(
                    f"Symbol {args.symbol!r} was not found in the active stock universe.",
                    facts=[],
                    citations=[],
                    next_actions=["Verify the ticker symbol or check if it was delisted."],
                    freshness=self._freshness(),
                    stock=None,
                    technicals=None,
                    themes=[],
                    watchlists=[],
                    breadth=None,
                    **({"earnings": None} if args.include_earnings else {}),
                    **({"explanation": None} if args.include_explanation else {}),
                )
            resolved = resolve_published_run_for_symbol(uow, args.symbol, market=stock.market)
            run = resolved.run if resolved is not None else None
            row = (
                uow.feature_store.get_by_symbol_for_run(
                    run.id,
                    args.symbol,
                    include_sparklines=False,
                    include_setup_payload=False,
                )
                if run is not None
                else None
            )
            if args.include_explanation and run is not None:
                feature_row = uow.feature_store.get_row_by_symbol(run.id, args.symbol)
                if feature_row is not None:
                    explain_use_case = ExplainStockUseCase()
                    explanation_item = explain_use_case._build_item_from_feature_row(feature_row)
                    explanation_obj = self._build_stock_explanation(explain_use_case, explanation_item)
                    explanation_payload = ExplainResponse.from_domain(explanation_obj).model_dump(mode="json")
            if args.include_earnings:
                try:
                    fundamental_row = (
                        db.query(StockFundamental)
                        .filter(StockFundamental.symbol == args.symbol)
                        .first()
                    )
                except Exception as exc:  # noqa: BLE001 - fail closed on every driver error
                    logger.warning("earnings lookup failed for %s: %s", args.symbol, type(exc).__name__)
                    raise ToolSourceUnavailable(
                        "database_unavailable",
                        "The stored earnings observation could not be read.",
                    ) from exc
                earnings_payload, _ = self._build_earnings_observation(
                    args.symbol, fundamental_row, self._now()
                )
            breadth_run = self._breadth_run(uow, run, stock.market)
            breadth = self._latest_breadth(db, getattr(breadth_run, "as_of_date", None))
            watchlists = (
                db.query(UserWatchlist)
                .join(WatchlistItem, WatchlistItem.watchlist_id == UserWatchlist.id)
                .filter(WatchlistItem.symbol == args.symbol)
                .order_by(UserWatchlist.position.asc())
                .all()
            )
            economic = EconomicThemeReader(db)
            if economic.source_name == "economic":
                themes = economic.theme_summaries_for_symbol(args.symbol)
                has_theme_metrics = any(
                    row.get("momentum_score") is not None for row in themes
                )
            else:
                constituent_base_query = (
                    db.query(ThemeConstituent, ThemeCluster)
                    .join(
                        ThemeCluster,
                        ThemeCluster.id == ThemeConstituent.theme_cluster_id,
                    )
                    .filter(
                        ThemeConstituent.symbol == args.symbol,
                        ThemeConstituent.is_active.is_(True),
                        ThemeCluster.is_active.is_(True),
                    )
                    .order_by(ThemeCluster.display_name.asc())
                )
                if run is not None:
                    constituent_rows = (
                        constituent_base_query.add_entity(ThemeMetrics)
                        .outerjoin(
                            ThemeMetrics,
                            (ThemeMetrics.theme_cluster_id == ThemeCluster.id)
                            & (ThemeMetrics.date == run.as_of_date),
                        )
                        .all()
                    )
                else:
                    constituent_rows = [
                        (constituent, cluster, None)
                        for constituent, cluster in constituent_base_query.all()
                    ]
                themes = [
                    {
                        "display_name": cluster.display_name,
                        "canonical_key": cluster.canonical_key,
                        "category": cluster.category,
                        "lifecycle_state": cluster.lifecycle_state,
                        "confidence": constituent.confidence,
                        "mention_count": constituent.mention_count,
                        "momentum_score": getattr(metrics, "momentum_score", None),
                        "status": getattr(metrics, "status", None),
                    }
                    for constituent, cluster, metrics in constituent_rows
                ]
                has_theme_metrics = any(
                    metrics is not None for _, _, metrics in constituent_rows
                )

        technicals = None
        if row is not None:
            technicals = self._candidate_record(row)
            technicals["run_id"] = run.id
            technicals["as_of_date"] = run.as_of_date.isoformat()
            technicals["run_source"] = resolved.source

        breadth_record = self._breadth_record(breadth)
        watchlist_rows = [{"id": row.id, "name": row.name} for row in watchlists]
        run_date = run.as_of_date if run is not None else None

        facts = [
            self._fact("symbol", stock.symbol, "stock_universe"),
            self._fact("sector", stock.sector, "stock_universe"),
            self._fact("theme_count", len(themes), "theme_clusters", run_date),
            self._fact("watchlist_count", len(watchlist_rows), "user_watchlists"),
        ]
        if technicals is not None:
            facts.append(self._fact("composite_score", technicals.get("composite_score"), "feature_runs", run_date))
        citations = [self._citation("stock_universe", stock.symbol, f"stock_universe:{stock.symbol}")]
        citations.extend(
            self._citation(
                "economic_themes" if theme.get("theme_id") else "theme_clusters",
                theme["display_name"],
                (
                    f"economic_themes:{theme['theme_id']}"
                    if theme.get("theme_id")
                    else f"theme_clusters:{theme['canonical_key']}"
                ),
                run_date,
            )
            for theme in themes[:3]
        )
        if breadth is not None:
            citations.append(self._citation("market_breadth", "Breadth", f"market_breadth:{breadth.date.isoformat()}", breadth.date))
        if args.include_explanation and explanation_payload is not None and run is not None:
            citations.append(
                self._citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date)
            )
        if args.include_earnings and earnings_payload is not None:
            citations.append(
                self._citation(
                    "stock_fundamentals",
                    "stored event-calendar observation",
                    f"symbol={args.symbol}",
                    earnings_payload["event_calendar_as_of_date"],
                )
            )

        summary = (
            f"{stock.symbol} ({stock.name}) is tracked in {len(watchlist_rows)} watchlist(s) and {len(themes)} active theme(s)."
        )
        if technicals is not None:
            summary += (
                f" Latest published run {run.id} scored it {technicals.get('composite_score')} "
                f"with RS {technicals.get('rs_rating')} and stage {technicals.get('stage')}."
            )
        if breadth is not None:
            summary += f" Latest breadth 5-day ratio is {breadth.ratio_5day} on {breadth.date.isoformat()}."

        return self._envelope(
            summary,
            facts=facts,
            citations=citations,
            next_actions=[
                (
                    "Use explain_symbol with depth='full' for setup detail and peers."
                    if args.include_explanation
                    else "Use explain_symbol for setup detail and peers."
                ),
                "Use theme_state to inspect any linked themes in more detail." if themes else "Use find_candidates to compare against other leadership names.",
            ],
            freshness=self._freshness(
                as_of_date=run_date,
                stock_universe="current",
                **{
                    key: value
                    for key, value in {
                        "feature_run": run_date.isoformat() if run_date else None,
                        "market_breadth": breadth.date.isoformat() if breadth is not None else None,
                        "theme_metrics": run_date.isoformat() if has_theme_metrics and run_date else None,
                        "earnings_calendar": _EARNINGS_SOURCE if args.include_earnings else None,
                        "fundamentals": "stock_fundamentals" if args.include_earnings else None,
                    }.items()
                    if value is not None
                },
            ),
            stock={
                "symbol": stock.symbol,
                "name": stock.name,
                "sector": stock.sector,
                "industry": stock.industry,
                "market_cap": stock.market_cap,
                "exchange": stock.exchange,
            },
            technicals=technicals,
            themes=themes,
            watchlists=watchlist_rows,
            breadth=breadth_record,
            **({"earnings": earnings_payload} if args.include_earnings else {}),
            **({"explanation": explanation_payload} if args.include_explanation else {}),
        )

    def _breadth_snapshot(self, args: BreadthSnapshotArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            rows = (
                breadth_query(db, market="US")
                .order_by(desc(MarketBreadth.date))
                .limit(args.days)
                .all()
            )

        if not rows:
            return self._envelope(
                "No market breadth data is available.",
                facts=[],
                citations=[],
                next_actions=["Run a breadth calculation to populate breadth data."],
                freshness=self._freshness(),
                snapshots=[],
            )

        snapshots = [self._breadth_record(row) for row in rows]
        latest = rows[0]

        return self._envelope(
            f"Market breadth for the last {len(snapshots)} trading days. "
            f"Latest ({latest.date.isoformat()}): {latest.stocks_up_4pct} up 4%+, {latest.stocks_down_4pct} down 4%+, "
            f"5-day ratio {latest.ratio_5day}.",
            facts=[
                self._fact("latest_date", latest.date.isoformat(), "market_breadth", latest.date),
                self._fact("days_returned", len(snapshots), "market_breadth"),
                self._fact("latest_ratio_5day", latest.ratio_5day, "market_breadth", latest.date),
            ],
            citations=[self._citation("market_breadth", "Breadth Data", f"market_breadth:{latest.date.isoformat()}", latest.date)],
            next_actions=[
                "Use market_overview for a fuller picture including feature runs and alerts.",
            ],
            freshness=self._freshness(as_of_date=latest.date, market_breadth=str(latest.date)),
            snapshots=snapshots,
        )

    def _daily_digest(self, args: DailyDigestArgs) -> ToolEnvelope:
        from app.services.digest_service import DigestService

        with self._session_scope() as db:
            service = DigestService()
            digest = service.get_daily_digest(db, as_of_date=args.as_of_date, profile=args.profile)

        digest_date = date.fromisoformat(digest.as_of_date) if digest.as_of_date else None

        return self._envelope(
            f"Daily digest as of {digest.as_of_date}. "
            f"Market stance: {digest.market.stance}. "
            f"{len(digest.leaders)} leaders, {len(digest.risks)} risk notes.",
            facts=[
                self._fact("as_of_date", digest.as_of_date, "digest"),
                self._fact("market_stance", digest.market.stance, "digest", digest_date),
                self._fact("leader_count", len(digest.leaders), "digest", digest_date),
            ],
            citations=[self._citation("digest", "Daily Digest", f"digest:{digest.as_of_date}", digest_date)],
            next_actions=[
                "Use find_candidates to drill into the leaders list.",
                "Use theme_state for deeper theme analysis.",
            ],
            freshness=self._freshness(
                as_of_date=digest_date,
                digest=digest.as_of_date or "",
                **{k: v for k, v in {
                    "feature_run": digest.freshness.latest_feature_as_of_date,
                    "market_breadth": digest.freshness.latest_breadth_date,
                    "theme_metrics": digest.freshness.latest_theme_metrics_date,
                }.items() if v is not None},
            ),
            digest=digest.model_dump(mode="json"),
            # Only when requested, so the default response keeps its shape.
            **({"profile": args.profile} if args.profile is not None else {}),
        )

    def _rs_line_summary(self, args: RsLineSummaryArgs) -> ToolEnvelope:
        with self._session_scope() as db:
            # Read retained market metadata regardless of active status so an inactive
            # non-US symbol (e.g. 0700.HK) never falls back to US/SPY.
            raw_market = (
                db.query(StockUniverse.market)
                .filter(StockUniverse.symbol == args.symbol)
                .scalar()
            )
        market = str(raw_market or "").strip().upper() or None
        if market is None:
            return self._envelope(
                f"The {args.period} RS line for {args.symbol} is unavailable: the symbol's market "
                f"could not be established from stock_universe.",
                facts=[self._fact("available", False, "stock_universe")],
                citations=[],
                next_actions=["Use search_stocks to confirm the symbol exists in stock_universe."],
                freshness=self._freshness(stock_prices=None),
                available=False,
                symbol=args.symbol,
                market=None,
                benchmark_symbol=None,
                period=args.period,
                price=None,
                rs_line=None,
                blue_dots={"count": 0, "latest_date": None, "recent_dates": []},
                recent_points=[],
            )
        # Every supported period (3mo..2y) reads the 2y cache, which both Redis and DB serve.
        cache_period = "2y"
        stock_df = (self._price_cache or get_price_cache()).get_cached_only(args.symbol, period=cache_period)
        benchmark_symbol, benchmark_df = self._cached_benchmark(market, cache_period)
        summary = None
        if stock_df is not None and not stock_df.empty and benchmark_df is not None:
            summary = _summarize_rs_line(stock_df["Close"], benchmark_df["Close"], PERIOD_DAYS[args.period])

        identity = {"symbol": args.symbol, "market": market, "benchmark_symbol": benchmark_symbol, "period": args.period}
        if summary is None:
            return self._envelope(
                f"The {args.period} RS line for {args.symbol} is unavailable: the price cache holds no "
                f"aligned history for it and {benchmark_symbol}.",
                facts=[self._fact("available", False, "stock_prices")],
                citations=[],
                next_actions=[
                    "Refresh the price cache for this market after the close, then retry.",
                    "Use stock_snapshot for the stored RS rating.",
                ],
                freshness=self._freshness(stock_prices=None),
                available=False,
                **identity,
                price=None,
                rs_line=None,
                blue_dots={"count": 0, "latest_date": None, "recent_dates": []},
                recent_points=[],
            )

        rs, price, blue = summary["rs_line"], summary["price"], summary["blue_dots"]
        as_of = date.fromisoformat(summary["as_of_date"])
        position = "at its period high" if rs["at_period_high"] else f"{-rs['distance_from_high_pct']}% below its period high"
        return self._envelope(
            f"{args.symbol} RS line vs {benchmark_symbol} ({args.period}, since {summary['start_date']}): "
            f"{rs['period_change_pct']:+}%, {position}; price {price['period_return_pct']:+}%; {blue['count']} blue dots.",
            facts=[
                self._fact("available", True, "stock_prices", as_of),
                self._fact("rs_line_period_change_pct", rs["period_change_pct"], "stock_prices", as_of),
                self._fact("rs_line_at_period_high", rs["at_period_high"], "stock_prices", as_of),
                self._fact("price_period_return_pct", price["period_return_pct"], "stock_prices", as_of),
                self._fact("blue_dot_count", blue["count"], "stock_prices", as_of),
            ],
            citations=[
                self._citation("stock_prices", symbol, f"stock_prices:{symbol}", as_of)
                for symbol in (args.symbol, benchmark_symbol)
            ],
            next_actions=["Use explain_symbol with depth='full' to see whether the setup confirms the RS lead."],
            freshness=self._freshness(as_of_date=as_of, stock_prices=summary["as_of_date"]),
            available=True,
            **identity,
            **summary,
        )

    def _cached_benchmark(self, market: str, period: str) -> tuple[str, pd.DataFrame | None]:
        """The first benchmark candidate with cached bars, read from Redis, then the database.

        BenchmarkCacheService.get_benchmark_data fetches from Yahoo when the cache is
        cold or stale, so only its cache readers run here: an MCP read never fetches.
        """
        benchmark = self._benchmark_cache or get_benchmark_cache()
        candidates = benchmark.get_benchmark_candidates(market)
        for symbol in candidates:
            for load in (benchmark.load_benchmark_from_redis, benchmark.load_benchmark_from_database):
                frame = load(symbol, period, market)
                if frame is not None and not frame.empty:
                    return symbol, frame
        return candidates[0], None

    def _options_analytics(self, args: OptionsAnalyticsArgs) -> ToolEnvelope:
        """Read the published US options run, as the /options-analytics API does."""
        mode = "command_center" if args.symbol is None else "symbol"
        try:
            with self._session_scope() as db:
                queries = self._options_queries(db)
                if args.symbol is None:
                    run = queries.get_published_command_center("US")
                    body = (
                        None if run is None
                        else OptionsCommandCenterResponse.from_run(run, stale=queries.is_stale(run, "US")).model_dump(mode="json")
                    )
                else:
                    result = queries.get_published_symbol_detail(args.symbol, "US")
                    body = (
                        None if result is None
                        else OptionsSymbolDetailResponse.from_result(
                            result, stale=queries.is_stale(result.run, "US")
                        ).model_dump(mode="json")
                    )
        except SQLAlchemyError as exc:
            raise ToolSourceUnavailable(
                "options_analytics_unavailable", "The options analytics store could not be read."
            ) from exc

        subject = "the US options command center" if args.symbol is None else f"US options analytics for {args.symbol}"
        identity = {"mode": mode, "market": "US", **({} if args.symbol is None else {"symbol": args.symbol})}
        if body is None:
            return self._envelope(
                f"No published run holds {subject}.",
                facts=[self._fact("available", False, "options_analytics_runs")],
                citations=[],
                next_actions=[
                    "Check task_status for daily-us-options-analytics; options analytics cover tracked US symbols only."
                ],
                freshness=self._freshness(options_analytics=None),
                available=False,
                **identity,
                **({"command_center": None} if args.symbol is None else {"detail": None}),
            )

        as_of = date.fromisoformat(body["source_as_of_date"])
        extra: dict[str, Any]
        if args.symbol is None:
            total = len(body["items"])
            body["items"] = body["items"][: args.limit]
            extra = {"command_center": body, "total_items": total, "truncated": total > args.limit}
            count = f"{len(body['items'])} of {total} symbols"
        else:
            extra = {"detail": body}
            count = f"{len(body['strike_points'])} strike points"
        stale = " It is stale: a newer equity run exists." if body["stale"] else ""
        return self._envelope(
            f"Published options run {body['run_id']} ({as_of.isoformat()}) holds {subject}: {count}.{stale}",
            facts=[
                self._fact("available", True, "options_analytics_runs", as_of),
                self._fact("run_id", body["run_id"], "options_analytics_runs", as_of),
                self._fact("stale", body["stale"], "options_analytics_runs", as_of),
                self._fact("coverage", body["coverage"], "options_analytics_runs", as_of),
            ],
            citations=[
                self._citation(
                    "options_analytics_runs", f"Options run {body['run_id']}",
                    f"options_analytics_runs:{body['run_id']}", as_of,
                )
            ],
            next_actions=(
                ["Call options_analytics with a symbol for its strike points and history."]
                if args.symbol is None
                else ["Use stock_snapshot for the symbol's equity rating."]
            ),
            freshness=self._freshness(as_of_date=as_of, options_analytics=body["published_at"]),
            available=True,
            **identity,
            **extra,
        )

    def _candidate_expression(
        self,
        filters: CandidateFilters,
        preset: FilterPreset | None,
        profile: StrategyProfileDetail | None,
        *,
        today: date,
    ) -> FilterExpression:
        """Layer preset, profile and explicit filters into one canonical expression.

        Precedence runs explicit filters > profile minimums > preset filters. A
        layer that sets a field replaces every condition earlier layers put on that
        field, so an explicit max_price drops the preset's whole price range.
        """
        preset_conditions: tuple[FilterCondition, ...] = ()
        preset_groups: tuple[FilterGroup, ...] = ()
        preset_group_join = MatchOperator.ANY
        if preset is not None:
            try:
                _filters, preset_expression = _read_preset(preset.filters, today=today)
            except (TypeError, ValueError) as exc:
                raise ToolSourceUnavailable(
                    "invalid_stored_data",
                    f"Filter preset {preset.name!r} has stored filters this server cannot read.",
                ) from exc
            preset_conditions = preset_expression.required_conditions
            preset_groups = preset_expression.groups
            preset_group_join = preset_expression.group_join
        profile_conditions = (
            tuple(
                RangeFilter(PROFILE_THRESHOLDS[name][1], minimum, None)
                for name, minimum in profile_summary(profile)["filter_defaults"].items()
                if minimum is not None
            )
            if profile is not None
            else ()
        )
        explicit_conditions = filter_spec_to_expression(self._build_filter_spec(filters)).required_conditions

        conditions: tuple[FilterCondition, ...] = ()
        for layer in (preset_conditions, profile_conditions, explicit_conditions):
            owned = {_FIELD_OVERRIDE_ALIAS.get(condition.field, condition.field) for condition in layer}
            conditions = (
                *(c for c in conditions if _FIELD_OVERRIDE_ALIAS.get(c.field, c.field) not in owned),
                *layer,
            )
        return FilterExpression(
            required_conditions=conditions,
            group_join=preset_group_join,
            groups=preset_groups,
        )

    @staticmethod
    def _preset_sort(preset: FilterPreset) -> SortSpec | None:
        """The preset's stored sort, or None when it names no sortable field."""
        order = str(preset.sort_order or "").strip().lower()
        if preset.sort_by in SORT_FIELDS and order in ("asc", "desc"):
            return SortSpec(field=preset.sort_by, order=SortOrder(order))
        return None

    def _find_candidates_for_run(
        self,
        run_id: int,
        expression: FilterExpression,
        sort: SortSpec,
        limit: int,
        *,
        fields: frozenset[str] = CANDIDATE_FIELDS,
    ) -> list[dict[str, Any]]:
        with self._uow_scope() as uow:
            page = uow.feature_store.query_run_as_scan_results(
                run_id,
                QuerySpec(expression=expression, sort=sort, page=PageSpec(page=1, per_page=limit)),
                include_sparklines=False,
                include_setup_payload=False,
            )
            return [self._candidate_record(item, fields) for item in page.items]

    def _find_candidates_for_watchlist(
        self, run_id: int, watchlist_id: int, expression: FilterExpression, sort: SortSpec, limit: int
    ) -> list[dict[str, Any]]:
        """Filter and sort a watchlist's rows with the expression the run query compiles to SQL."""
        with self._session_scope() as db:
            symbols = [
                row.symbol
                for row in db.query(WatchlistItem)
                .filter(WatchlistItem.watchlist_id == watchlist_id)
                .order_by(WatchlistItem.position.asc())
                .all()
            ]

        with self._uow_scope() as uow:
            items = []
            for symbol in symbols:
                item = uow.feature_store.get_by_symbol_for_run(
                    run_id,
                    symbol,
                    include_sparklines=False,
                    include_setup_payload=False,
                )
                if item is not None and evaluate_expression(scan_result_values(item), expression):
                    items.append(item)

        descending = sort.order == SortOrder.DESC
        tiered = descending and sort.field == "composite_score"

        def sort_key(item: Any) -> tuple[bool, bool, Any]:
            value = scan_result_values(item).get(sort.field)
            # A missing value sorts last either way, as the run query's NULLS LAST does.
            return (tiered and self._is_core_scored(item), (value is not None) == descending, value)

        items.sort(key=sort_key, reverse=descending)
        return [self._candidate_record(item) for item in items[:limit]]

    def _build_filter_spec(self, filters: CandidateFilters) -> FilterSpec:
        spec = FilterSpec()
        spec.add_range("composite_score", min_value=filters.min_score)
        spec.add_range("rs_rating", min_value=filters.min_rs_rating)
        spec.add_range("eps_growth_qq", min_value=filters.min_eps_growth_qq)
        spec.add_range("sales_growth_qq", min_value=filters.min_sales_growth_qq)
        spec.add_range("market_cap", min_value=filters.min_market_cap, max_value=filters.max_market_cap)
        spec.add_range("price", min_value=filters.min_price, max_value=filters.max_price)
        spec.add_range("volume", min_value=filters.min_volume)
        if filters.stage is not None:
            spec.add_range("stage", min_value=filters.stage, max_value=filters.stage)
        ratings = self._rating_values(filters.rating)
        if ratings:
            spec.add_categorical("rating", ratings)
        if filters.sector:
            spec.add_text_search("gics_sector", filters.sector)
        if filters.industry_group:
            spec.add_text_search("ibd_industry_group", filters.industry_group)
        if filters.text_query:
            spec.add_text_search("symbol", filters.text_query)
        return spec

    @staticmethod
    def _is_core_scored(item: Any) -> bool:
        fields = item.extended_fields
        return is_core_scored(fields.get("minervini_score"), fields.get("canslim_score"))

    def _build_stock_explanation(self, use_case: ExplainStockUseCase, item: Any) -> Any:
        return use_case.build_explanation_from_item(item)

    def _compare_runs_payload(self, run_a_id: int, run_b_id: int, limit: int) -> dict[str, Any]:
        result = CompareFeatureRunsUseCase().execute(
            SqlUnitOfWork(self._session_factory),
            CompareRunsQuery(run_a=run_a_id, run_b=run_b_id, limit=limit),
        )
        return {
            "run_a": {"id": result.run_a_id, "as_of_date": result.run_a_date.isoformat()},
            "run_b": {"id": result.run_b_id, "as_of_date": result.run_b_date.isoformat()},
            "summary": {
                "total_common": result.summary.total_common,
                "upgraded_count": result.summary.upgraded_count,
                "downgraded_count": result.summary.downgraded_count,
                "avg_score_change": result.summary.avg_score_change,
            },
            "added": [self._symbol_entry_record(entry) for entry in result.added],
            "removed": [self._symbol_entry_record(entry) for entry in result.removed],
            "movers": [self._symbol_delta_record(entry) for entry in result.movers],
        }

    def _resolve_compare_runs(self, uow: SqlUnitOfWork, args: CompareFeatureRunsArgs) -> tuple[Any, Any]:
        """Pick the pair to diff; a defaulted side is never another market's run."""
        db = uow.session
        if args.run_a is not None and args.run_b is not None:
            run_a, run_b = db.get(FeatureRun, args.run_a), db.get(FeatureRun, args.run_b)
            if args.market is not None:
                for run in (run_a, run_b):
                    if run is not None and not run_applies_to_market(run, args.market):
                        return None, None
            return run_a, run_b

        explicit_id = args.run_a if args.run_a is not None else args.run_b
        if explicit_id is not None:
            explicit = db.get(FeatureRun, explicit_id)
            if explicit is None:
                return None, None
            if args.market is not None:
                if not run_applies_to_market(explicit, args.market):
                    return None, None
                resolved = resolve_published_run_for_market(uow, args.market)
                latest = resolved.run if resolved is not None else None
            else:
                latest = latest_published_run_for_same_universe(uow, explicit)
            if latest is None:
                return None, None
            other = latest if latest.id != explicit.id else previous_published_run_for_market(uow, explicit)
            return (explicit, other) if args.run_a is not None else (other, explicit)

        if args.market is None:
            latest = resolve_latest_published_run(uow)
        else:
            resolved = resolve_published_run_for_market(uow, args.market)
            latest = resolved.run if resolved is not None else None
        if latest is None:
            return None, None
        return previous_published_run_for_market(uow, latest), latest

    def _published_candidate_market_run(self, db: Session, market: str) -> FeatureRun:
        """Read only the canonical market publication; never substitute another run."""
        with self._uow_scope() as uow:
            try:
                published = uow.feature_runs.get_latest_published(
                    pointer_key=f"latest_published_market:{market}"
                )
            except ValueError as exc:
                # RunStatus/RunType reject stored values outside the enum. The
                # request was valid, the row is not: report stored-data damage
                # instead of letting the generic ValueError branch call it an
                # argument error.
                raise StoredFeatureRunInvalid(
                    f"Stored run for market {market} has an unknown status or run type"
                ) from exc
        if published is None or published.status != RunStatus.PUBLISHED:
            raise CandidateMarketRunUnavailable("Requested market has no valid published pointer")
        run = db.get(FeatureRun, published.id)
        if run is None or run.status != "published":
            raise CandidateMarketRunUnavailable("Requested market publication is unavailable")
        config = run.config_json
        if not isinstance(config, dict) or config.get("universe_type") != "market":
            raise CandidateMarketRunUnavailable("Market publication lacks a verified market universe")
        universe = config.get("universe")
        if universe is not None and not isinstance(universe, dict):
            raise CandidateMarketRunUnavailable("Market publication has invalid universe metadata")
        # One definition of "which market a run belongs to": the run-metadata
        # helper normalizes ``universe.market`` and is the evidence that makes
        # the run verifiable. A flat ``market`` key alone does not identify the
        # universe, so it can only contradict, never substitute.
        run_market = feature_run_market(run)
        flat_market = config.get("market")
        normalized_flat = (
            flat_market.strip().upper() if isinstance(flat_market, str) else flat_market
        )
        if run_market != market or (
            normalized_flat is not None and normalized_flat != market
        ):
            raise CandidateMarketRunUnavailable("Stored publication market is missing or inconsistent")
        return run

    def _breadth_run(self, uow: SqlUnitOfWork, run: Any, market: str | None) -> Any:
        """The run that dates breadth. Breadth is US-only, so another market's run date does not apply."""
        if (market or "US").strip().upper() == "US":
            return run
        try:
            resolved = resolve_published_run_for_market(uow, "US")
        except StoredFeatureRunInvalid:
            # Breadth is context here; a damaged US run must not fail another market's answer.
            logger.warning("US feature run is unreadable; breadth uses the latest snapshot", exc_info=True)
            return None
        return resolved.run if resolved is not None else None

    def _latest_breadth(self, db: Session, as_of_date: date | None) -> MarketBreadth | None:
        # Market copilot is US-scoped today.
        return latest_breadth(db, market="US", as_of_date=as_of_date)

    def _recent_alerts(self, db: Session, limit: int) -> list[dict[str, Any]] | None:
        """Unread legacy alerts, or None under economic authority, where they are unavailable."""
        if EconomicThemeReader(db).source_name == "economic":
            return None  # legacy-only, as /themes/alerts in economic mode (#475)
        rows = (
            db.query(ThemeAlert)
            .filter(ThemeAlert.is_dismissed == False, ThemeAlert.is_read == False)
            .order_by(ThemeAlert.triggered_at.desc())
            .limit(limit)
            .all()
        )
        return [self._alert_record(row) for row in rows]

    def _resolve_named(self, db: Session, model: type[Any], name_or_id: str) -> Any:
        """Find a watchlist or preset row by id, exact name (any case), then literal substring."""
        needle = name_or_id.strip()
        query = db.query(model)
        if needle.isdigit():
            row = query.filter(model.id == int(needle)).first()
            if row is not None:
                return row
        exact = query.filter(func.lower(model.name) == needle.lower()).first()
        if exact is not None:
            return exact
        escaped = self._escape_like_pattern(needle)
        return (
            query.filter(model.name.ilike(f"%{escaped}%", escape="\\"))
            .order_by(model.position.asc())
            .first()
        )

    def _resolve_theme(self, db: Session, theme_name: str) -> ThemeCluster | None:
        exact = (
            db.query(ThemeCluster)
            .filter(ThemeCluster.is_active == True, func.lower(ThemeCluster.display_name) == theme_name.lower())
            .first()
        )
        if exact is not None:
            return exact
        escaped = self._escape_like_pattern(theme_name)
        return (
            db.query(ThemeCluster)
            .filter(ThemeCluster.is_active == True, ThemeCluster.display_name.ilike(f"%{escaped}%", escape="\\"))
            .order_by(ThemeCluster.last_seen_at.desc().nullslast(), ThemeCluster.id.desc())
            .first()
        )

    def _task_rows(self, db: Session) -> list[dict[str, Any]]:
        rows = get_task_registry_service().get_all_scheduled_tasks(db)
        rows.sort(key=lambda row: row["name"])
        return rows

    def _last_run(self, task: dict[str, Any]) -> dict[str, Any]:
        return task.get("last_run") or {}

    def _candidate_record(self, item: Any, fields: frozenset[str] = CANDIDATE_FIELDS) -> dict[str, Any]:
        """Project one scan result into the flat MCP candidate record.

        The record is a projection of ``ScanResultItem`` - the same model the
        HTTP API, the UI and the static export use - so a new fact reaches every
        surface from one field definition. Nothing is recomputed here: the
        schema only reads the persisted ``extended_fields``.
        """
        record = ScanResultItem.from_domain(
            item,
            include_setup_payload=False,
        ).model_dump(mode="json", include=fields)
        if record["composite_score"] is not None:
            record["composite_score"] = round(record["composite_score"], 2)
        return record

    def _theme_record(self, theme: ThemeCluster, metrics: ThemeMetrics | None) -> dict[str, Any]:
        return {
            "id": theme.id,
            "display_name": theme.display_name,
            "canonical_key": theme.canonical_key,
            "category": theme.category,
            "lifecycle_state": theme.lifecycle_state,
            "is_emerging": theme.is_emerging,
            "is_validated": theme.is_validated,
            "last_seen_at": theme.last_seen_at.isoformat() if theme.last_seen_at else None,
            "metrics": None if metrics is None else {
                "date": metrics.date.isoformat(),
                "rank": metrics.rank,
                "momentum_score": metrics.momentum_score,
                "mentions_7d": metrics.mentions_7d,
                "basket_rs_vs_spy": metrics.basket_rs_vs_spy,
                "avg_rs_rating": metrics.avg_rs_rating,
                "status": metrics.status,
            },
        }

    def _theme_constituent_record(self, row: ThemeConstituent) -> dict[str, Any]:
        return {
            "symbol": row.symbol,
            "confidence": row.confidence,
            "mention_count": row.mention_count,
            "source": row.source,
            "is_active": row.is_active,
        }

    def _alert_record(self, row: ThemeAlert) -> dict[str, Any]:
        return {
            "id": row.id,
            "theme_cluster_id": row.theme_cluster_id,
            "alert_type": row.alert_type,
            "title": row.title,
            "description": row.description,
            "severity": row.severity,
            "related_tickers": row.related_tickers or [],
            "metrics": row.metrics or {},
            "triggered_at": row.triggered_at.isoformat() if row.triggered_at else None,
            "is_read": row.is_read,
        }

    def _breadth_record(self, row: MarketBreadth | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "date": row.date.isoformat(),
            "stocks_up_4pct": row.stocks_up_4pct,
            "stocks_down_4pct": row.stocks_down_4pct,
            "ratio_5day": row.ratio_5day,
            "ratio_10day": row.ratio_10day,
            "total_stocks_scanned": row.total_stocks_scanned,
        }

    def _run_record(self, run: FeatureRun | None) -> dict[str, Any] | None:
        if run is None:
            return None
        return {
            "id": run.id,
            "as_of_date": run.as_of_date.isoformat(),
            "status": _status_value(run.status),
            "published_at": run.published_at.isoformat() if run.published_at else None,
            "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        }

    def _market_run_record(self, run: FeatureRun, market: str | None) -> dict[str, Any]:
        """The run record, plus its market provenance when an explicit market selected it."""
        record = self._run_record(run)
        if market is not None:
            # _published_candidate_market_run verified the stored metadata against this market.
            record.update(market=market, universe_type="market", pointer_key=f"latest_published_market:{market}")
        return record

    def _symbol_entry_record(self, entry: Any) -> dict[str, Any]:
        return {
            "symbol": entry.symbol,
            "score": entry.score,
            "rating": entry.rating,
        }

    def _symbol_delta_record(self, delta: Any) -> dict[str, Any]:
        return {
            "symbol": delta.symbol,
            "score_a": delta.score_a,
            "score_b": delta.score_b,
            "score_delta": delta.score_delta,
            "rating_a": delta.rating_a,
            "rating_b": delta.rating_b,
        }

    def _session_scope(self):
        return self._session_factory()

    def _uow_scope(self) -> SqlUnitOfWork:
        return SqlUnitOfWork(self._session_factory)

    def _tool_error(
        self,
        message: str,
        *,
        code: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            }
        }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, separators=(",", ":"), sort_keys=True),
                }
            ],
            "structuredContent": payload,
            "isError": True,
        }

    def _envelope(
        self,
        summary: str,
        *,
        facts: list[ToolFact],
        citations: list[ToolCitation],
        next_actions: list[str],
        freshness: ToolFreshness,
        **extra: Any,
    ) -> ToolEnvelope:
        return ToolEnvelope(
            summary=summary,
            facts=facts,
            citations=citations,
            next_actions=next_actions,
            freshness=freshness,
            **extra,
        )

    def _facts(
        self,
        values: dict[str, Any],
        source: str,
        *,
        as_of: date | None = None,
        key_dates: dict[str, date] | None = None,
    ) -> list[ToolFact]:
        """Build one fact per value, keeping the dictionary's order."""
        return [
            self._fact(key, value, source, (key_dates or {}).get(key, as_of))
            for key, value in values.items()
        ]

    def _fact(self, key: str, value: Any, source: str, as_of: date | None = None) -> ToolFact:
        return ToolFact(
            key=key,
            value=value,
            source=source,
            as_of=as_of.isoformat() if isinstance(as_of, date) else None,
        )

    def _citation(
        self,
        source: str,
        label: str,
        reference: str,
        as_of: date | datetime | str | None = None,
    ) -> ToolCitation:
        return ToolCitation(
            source=source,
            label=label,
            reference=reference,
            as_of=self._as_of_string(as_of),
        )

    def _freshness(
        self,
        as_of_date: date | None = None,
        *,
        generated_at: datetime | None = None,
        **sources: str | None,
    ) -> ToolFreshness:
        return ToolFreshness(
            generated_at=(generated_at or datetime.now(UTC)).isoformat(),
            as_of_date=as_of_date.isoformat() if isinstance(as_of_date, date) else None,
            sources=sources,
        )

    def _as_of_string(self, value: date | datetime | str | None) -> str | None:
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, str):
            candidate = value[:10]
            try:
                return date.fromisoformat(candidate).isoformat()
            except ValueError:
                return None
        return None

    def _rating_values(self, rating: str | list[str] | None) -> tuple[str, ...]:
        if rating is None:
            return ()
        if isinstance(rating, str):
            return (rating,)
        return tuple(rating)

    def _escape_like_pattern(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

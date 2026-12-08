"""Hermes Market Copilot tool adapters exposed over MCP.

``MarketCopilotService`` registers the tools, validates and dispatches each call,
and holds the context the handlers in ``tools/`` share: sessions, the clock and
the canonical calendar.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from types import MappingProxyType
from typing import Any, Callable, Mapping

from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.domain.markets.symbol_suffixes import market_symbol_suffix_registry
from app.infra.db.uow import SqlUnitOfWork
from app.services.watchlist_capacity import WatchlistCapacityError
from app.utils.market_hours import to_eastern_date
from app.wiring.bootstrap import (
    get_group_rank_service,
    get_market_calendar_service,
    get_options_analytics_queries,
)

from .models import (
    BreadthSnapshotArgs,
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
    ToolEnvelope,
    ToolFreshness,
    WatchlistAddArgs,
    WatchlistSnapshotArgs,
)
from .run_resolver import MarketRunUnavailable, StoredFeatureRunInvalid
from .tools import calendar_earnings, market, screening, stock, themes, watchlists
from .tools.envelope import InvalidToolArguments, ToolSourceUnavailable
from .tools.presets import PROFILE_THRESHOLDS, profile_summary
from .tools.projection import CANDIDATE_FIELDS, SETUP_FIELDS, candidate_record

__all__ = [
    "CANDIDATE_FIELDS",
    "InvalidToolArguments",
    "MarketCopilotService",
    "PROFILE_THRESHOLDS",
    "READ_ONLY_ANNOTATIONS",
    "SETUP_FIELDS",
    "ToolSourceUnavailable",
    "ToolSpec",
    "WRITE_ANNOTATIONS",
    "profile_summary",
]


logger = logging.getLogger(__name__)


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
                        "reasons. Missing or stale facts are named, never filled in. "
                        "stock_snapshot with include_earnings folds the same observation into its "
                        "combined view."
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
            # Arguments parsed above, so a schema rejection here is a stored
            # row: the caller's request was fine, the persisted data is not.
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
        except MarketRunUnavailable as exc:
            return self._tool_error(
                "Requested candidate market publication is unavailable",
                code="market_run_unavailable",
                details={"message": str(exc)},
            )
        except (InvalidToolArguments, WatchlistCapacityError) as exc:
            # Only errors raised for the caller's input. Any other ValueError
            # (a stored date that will not parse, say) is internal and falls
            # through to tool_execution_failed below.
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
        except Exception:
            # The cause can carry driver text or a connection string; it goes
            # to the log, never to the MCP client.
            logger.exception("Unhandled MCP tool failure for %s", name)
            return self._tool_error(
                f"{name} failed due to an internal error.",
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
    # Context the tool handlers share: clock, calendar and sessions
    # ------------------------------------------------------------------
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

    def _earnings_reference_date(self, symbol: str, now: datetime) -> tuple[date, str]:
        """Calendar date the earnings freshness is measured against.

        Returns the date and the basis it came from: ``market`` when the
        symbol's own market answered, ``eastern`` for a plain US ticker, and
        ``eastern_fallback`` when a suffixed symbol's calendar was unavailable
        and the Eastern date had to stand in. The basis travels to the caller so
        a successful answer cannot be mistaken for market-local evidence.
        """
        symbol_market = market_symbol_suffix_registry.market_for_symbol(symbol)
        if symbol_market is None:
            return to_eastern_date(now), "eastern"
        try:
            market_date = self._calendar().market_now(symbol_market, now=now).date()
        except Exception as exc:  # noqa: BLE001 - the read must stay available
            logger.warning(
                "market date for %s (%s) unavailable, using the Eastern date: %s",
                symbol,
                symbol_market,
                type(exc).__name__,
            )
            return to_eastern_date(now), "eastern_fallback"
        return market_date, "market"

    def _now(self) -> datetime:
        current = self._now_provider()
        return current if current.tzinfo is not None else current.replace(tzinfo=UTC)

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

    def _freshness(
        self,
        as_of_date: date | None = None,
        *,
        generated_at: datetime | None = None,
        **sources: str | None,
    ) -> ToolFreshness:
        return ToolFreshness(
            generated_at=(generated_at or self._now()).isoformat(),
            as_of_date=as_of_date.isoformat() if isinstance(as_of_date, date) else None,
            sources=sources,
        )

    _candidate_record = staticmethod(candidate_record)

    # Handlers stay methods: tests/helpers/legacy_theme_read_gate.py finds each tool's
    # entry point as a method of this class.
    def _market_overview(self, args):
        return market.market_overview(self, args)

    def _compare_feature_runs(self, args):
        return market.compare_feature_runs(self, args)

    def _find_candidates(self, args):
        return screening.find_candidates(self, args)

    def _find_setups(self, args):
        return screening.find_setups(self, args)

    def _list_presets(self, args):
        return screening.list_presets(self, args)

    def _explain_symbol(self, args):
        return stock.explain_symbol(self, args)

    def _list_watchlists(self, args):
        return watchlists.list_watchlists(self, args)

    def _watchlist_snapshot(self, args):
        return watchlists.watchlist_snapshot(self, args)

    def _theme_state(self, args):
        return themes.theme_state(self, args)

    def _task_status(self, args):
        return market.task_status(self, args)

    def _watchlist_add(self, args):
        return watchlists.watchlist_add(self, args)

    def _group_rankings(self, args):
        return market.group_rankings(self, args, get_group_rank_service())

    def _search_stocks(self, args):
        return stock.search_stocks(self, args)

    def _stock_lookup(self, args):
        return stock.stock_lookup(self, args)

    def _stock_snapshot(self, args):
        return stock.stock_snapshot(self, args)

    def _breadth_snapshot(self, args):
        return market.breadth_snapshot(self, args)

    def _market_calendar_status(self, args):
        return calendar_earnings.market_calendar_status(self, args)

    def _earnings_lookup(self, args):
        return calendar_earnings.earnings_lookup(self, args)

    def _rs_line_summary(self, args):
        return stock.rs_line_summary(self, args)

    def _options_analytics(self, args):
        return market.options_analytics(self, args)

    def _daily_digest(self, args):
        return market.daily_digest(self, args)

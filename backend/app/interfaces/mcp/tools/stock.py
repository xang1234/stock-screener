"""Single-symbol tools: search, lookup, snapshot, explanation and RS line."""

from __future__ import annotations

import logging
from datetime import date
from typing import TYPE_CHECKING, Any

import pandas as pd

from app.api.v1._price_history import PERIOD_DAYS
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.schemas.scanning import ExplainResponse
from app.use_cases.scanning.explain_stock import ExplainStockUseCase
from app.wiring.bootstrap import get_benchmark_cache, get_price_cache

from ..models import (
    ExplainSymbolArgs,
    RsLineSummaryArgs,
    SearchStocksArgs,
    StockLookupArgs,
    StockSnapshotArgs,
    ToolEnvelope,
)
from ..run_resolver import resolve_published_run_for_symbol
from .calendar_earnings import EARNINGS_SOURCE, build_earnings_observation
from .envelope import ToolSourceUnavailable, citation, envelope, fact
from .market import breadth_dating_run, latest_us_breadth
from .projection import candidate_record, market_breadth_record, run_record
from .rs_line import summarize_rs_line
from .themes import symbol_themes


if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


logger = logging.getLogger(__name__)


def search_stocks(copilot: MarketCopilotService, args: SearchStocksArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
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
    return envelope(
        f"Found {len(matches)} active stocks matching {args.query!r}{where}.",
        facts=[fact("match_count", len(matches), "stock_universe")],
        citations=[
            citation("stock_universe", match["symbol"], f"stock_universe:{match['symbol']}")
            for match in matches[:5]
        ],
        next_actions=(
            ["Use stock_snapshot or explain_symbol with a returned symbol."]
            if matches
            else ["Try a shorter ticker or company-name fragment, or omit market."]
        ),
        freshness=copilot._freshness(stock_universe="current"),
        query=args.query,
        market=args.market,
        matches=matches,
    )


def stock_lookup(copilot: MarketCopilotService, args: StockLookupArgs) -> ToolEnvelope:
    with copilot._uow_scope() as uow:
        stock = (
            uow.session.query(StockUniverse)
            .filter(StockUniverse.symbol == args.symbol, StockUniverse.is_active.is_(True))
            .first()
        )
        if stock is None:
            return envelope(
                f"Symbol {args.symbol!r} was not found in the active stock universe.",
                facts=[],
                citations=[],
                next_actions=["Verify the ticker symbol or check if it was delisted."],
                freshness=copilot._freshness(),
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
        fact("symbol", stock.symbol, "stock_universe"),
        fact("name", stock.name, "stock_universe"),
        fact("sector", stock.sector, "stock_universe"),
    ]
    citations = [citation("stock_universe", stock.symbol, f"stock_universe:{stock.symbol}")]
    if technicals:
        facts.append(fact("composite_score", technicals["composite_score"], "feature_runs", run_date))

    return envelope(
        f"{stock.symbol} ({stock.name}) — {stock.sector} / {stock.industry}."
        + (f" Score {technicals['composite_score']}, RS {technicals['rs_rating']}, Stage {technicals['stage']}." if technicals else ""),
        facts=facts,
        citations=citations,
        next_actions=["Use explain_symbol for a detailed breakdown." if technicals else "Run a feature snapshot to get technicals."],
        freshness=copilot._freshness(
            as_of_date=run_date,
            stock_universe="current",
            **({"feature_run": run_date.isoformat()} if run_date else {}),
        ),
        stock=stock_info,
        technicals=technicals,
    )


def stock_snapshot(copilot: MarketCopilotService, args: StockSnapshotArgs) -> ToolEnvelope:
    earnings_payload: dict[str, Any] | None = None
    explanation_payload: dict[str, Any] | None = None
    with copilot._uow_scope() as uow:
        db = uow.session
        stock = (
            db.query(StockUniverse)
            .filter(StockUniverse.symbol == args.symbol, StockUniverse.is_active.is_(True))
            .first()
        )
        if stock is None:
            return envelope(
                f"Symbol {args.symbol!r} was not found in the active stock universe.",
                facts=[],
                citations=[],
                next_actions=["Verify the ticker symbol or check if it was delisted."],
                freshness=copilot._freshness(),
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
        detail = (
            uow.feature_store.get_row_and_item_for_run(run.id, args.symbol)
            if run is not None
            else None
        )
        feature_row, row = detail if detail is not None else (None, None)
        if args.include_explanation and feature_row is not None:
            explain_use_case = ExplainStockUseCase()
            explanation_item = explain_use_case._build_item_from_feature_row(feature_row)
            explanation_obj = explain_use_case.build_explanation_from_item(explanation_item)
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
            earnings_payload, _ = build_earnings_observation(
                copilot, args.symbol, fundamental_row, copilot._now()
            )
        breadth_run = breadth_dating_run(uow, run, stock.market)
        breadth = latest_us_breadth(db, getattr(breadth_run, "as_of_date", None))
        watchlists = (
            db.query(UserWatchlist)
            .join(WatchlistItem, WatchlistItem.watchlist_id == UserWatchlist.id)
            .filter(WatchlistItem.symbol == args.symbol)
            .order_by(UserWatchlist.position.asc())
            .all()
        )
        themes, has_theme_metrics = symbol_themes(db, args.symbol, run)

    technicals = None
    if row is not None:
        technicals = candidate_record(row)
        technicals["run_id"] = run.id
        technicals["as_of_date"] = run.as_of_date.isoformat()
        technicals["run_source"] = resolved.source

    breadth_record = market_breadth_record(breadth)
    watchlist_rows = [{"id": row.id, "name": row.name} for row in watchlists]
    run_date = run.as_of_date if run is not None else None

    facts = [
        fact("symbol", stock.symbol, "stock_universe"),
        fact("sector", stock.sector, "stock_universe"),
        fact("theme_count", len(themes), "theme_clusters", run_date),
        fact("watchlist_count", len(watchlist_rows), "user_watchlists"),
    ]
    if technicals is not None:
        facts.append(fact("composite_score", technicals.get("composite_score"), "feature_runs", run_date))
    citations = [citation("stock_universe", stock.symbol, f"stock_universe:{stock.symbol}")]
    citations.extend(
        citation(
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
        citations.append(citation("market_breadth", "Breadth", f"market_breadth:{breadth.date.isoformat()}", breadth.date))
    if args.include_explanation and explanation_payload is not None and run is not None:
        citations.append(
            citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date)
        )
    if args.include_earnings and earnings_payload is not None:
        citations.append(
            citation(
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

    return envelope(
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
        freshness=copilot._freshness(
            as_of_date=run_date,
            stock_universe="current",
            **{
                key: value
                for key, value in {
                    "feature_run": run_date.isoformat() if run_date else None,
                    "market_breadth": breadth.date.isoformat() if breadth is not None else None,
                    "theme_metrics": run_date.isoformat() if has_theme_metrics and run_date else None,
                    "earnings_calendar": EARNINGS_SOURCE if args.include_earnings else None,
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


def explain_symbol(copilot: MarketCopilotService, args: ExplainSymbolArgs) -> ToolEnvelope:
    """Build the explanation for one symbol from its market's published run.

    Only the market and global pointers qualify: explain_symbol reports a
    missing publication rather than reading an unpointed run.
    """
    explain_use_case = ExplainStockUseCase()
    with copilot._uow_scope() as uow:
        resolved = resolve_published_run_for_symbol(
            uow, args.symbol, allow_published_scan=False
        )
        latest_run = resolved.run if resolved is not None else None
        if latest_run is None:
            return envelope(
                "No published feature run is available for symbol explanation.",
                facts=[],
                citations=[],
                next_actions=["Publish a feature run before using explain_symbol."],
                freshness=copilot._freshness(),
                symbol=args.symbol,
            )

        detail = uow.feature_store.get_row_and_item_for_run(latest_run.id, args.symbol)
        if detail is None:
            return envelope(
                f"{args.symbol} is not present in the latest published feature run.",
                facts=[fact("symbol", args.symbol, "feature_runs", latest_run.as_of_date)],
                citations=[citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date)],
                next_actions=["Try a symbol that exists in the latest published run."],
                freshness=copilot._freshness(as_of_date=latest_run.as_of_date),
                symbol=args.symbol,
            )
        row, scan_item = detail

        explanation_item = explain_use_case._build_item_from_feature_row(row)
        explanation = explain_use_case.build_explanation_from_item(explanation_item)
        explanation_payload = ExplainResponse.from_domain(explanation).model_dump(mode="json")
        peers = []
        setup_payload = None
        if args.depth == "full":
            group_name = scan_item.extended_fields.get("ibd_industry_group")
            if group_name:
                peers = [
                    candidate_record(peer)
                    for peer in uow.feature_store.get_peers_by_industry_for_run(
                        latest_run.id, group_name, limit=5, exclude_symbol=args.symbol
                    )
                ]
            setup_payload = {
                "se_explain": scan_item.extended_fields.get("se_explain"),
                "se_candidates": scan_item.extended_fields.get("se_candidates"),
            }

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

    return envelope(
        summary,
        facts=[
            fact("symbol", args.symbol, "feature_runs", latest_run.as_of_date),
            fact(
                "composite_score",
                round(composite_score, 2) if composite_score is not None else None,
                "feature_runs",
                latest_run.as_of_date,
            ),
            fact("rating", explanation.rating, "feature_runs", latest_run.as_of_date),
        ],
        citations=[
            citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date),
        ],
        next_actions=[] if explanation_payload["screener_explanations"] else ["Inspect the stored screener payload for missing breakdowns."],
        freshness=copilot._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
        symbol=args.symbol,
        depth=args.depth,
        run=run_record(latest_run),
        result=candidate_record(scan_item),
        explanation=explanation_payload,
        peers=peers,
        setup_payload=setup_payload if args.depth == "full" else None,
    )


def rs_line_summary(copilot: MarketCopilotService, args: RsLineSummaryArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        # Read retained market metadata regardless of active status so an inactive
        # non-US symbol (e.g. 0700.HK) never falls back to US/SPY.
        raw_market = (
            db.query(StockUniverse.market)
            .filter(StockUniverse.symbol == args.symbol)
            .scalar()
        )
    market = str(raw_market or "").strip().upper() or None
    if market is None:
        return envelope(
            f"The {args.period} RS line for {args.symbol} is unavailable: the symbol's market "
            f"could not be established from stock_universe.",
            facts=[fact("available", False, "stock_universe")],
            citations=[],
            next_actions=["Use search_stocks to confirm the symbol exists in stock_universe."],
            freshness=copilot._freshness(stock_prices=None),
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
    stock_df = (copilot._price_cache or get_price_cache()).get_cached_only(args.symbol, period=cache_period)
    benchmark_symbol, benchmark_df = _cached_benchmark(copilot, market, cache_period)
    summary = None
    if stock_df is not None and not stock_df.empty and benchmark_df is not None:
        summary = summarize_rs_line(stock_df["Close"], benchmark_df["Close"], PERIOD_DAYS[args.period])

    identity = {"symbol": args.symbol, "market": market, "benchmark_symbol": benchmark_symbol, "period": args.period}
    if summary is None:
        return envelope(
            f"The {args.period} RS line for {args.symbol} is unavailable: the price cache holds no "
            f"aligned history for it and {benchmark_symbol}.",
            facts=[fact("available", False, "stock_prices")],
            citations=[],
            next_actions=[
                "Refresh the price cache for this market after the close, then retry.",
                "Use stock_snapshot for the stored RS rating.",
            ],
            freshness=copilot._freshness(stock_prices=None),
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
    return envelope(
        f"{args.symbol} RS line vs {benchmark_symbol} ({args.period}, since {summary['start_date']}): "
        f"{rs['period_change_pct']:+}%, {position}; price {price['period_return_pct']:+}%; {blue['count']} blue dots.",
        facts=[
            fact("available", True, "stock_prices", as_of),
            fact("rs_line_period_change_pct", rs["period_change_pct"], "stock_prices", as_of),
            fact("rs_line_at_period_high", rs["at_period_high"], "stock_prices", as_of),
            fact("price_period_return_pct", price["period_return_pct"], "stock_prices", as_of),
            fact("blue_dot_count", blue["count"], "stock_prices", as_of),
        ],
        citations=[
            citation("stock_prices", symbol, f"stock_prices:{symbol}", as_of)
            for symbol in (args.symbol, benchmark_symbol)
        ],
        next_actions=["Use explain_symbol with depth='full' to see whether the setup confirms the RS lead."],
        freshness=copilot._freshness(as_of_date=as_of, stock_prices=summary["as_of_date"]),
        available=True,
        **identity,
        **summary,
    )


def _cached_benchmark(
    copilot: MarketCopilotService, market: str, period: str
) -> tuple[str, pd.DataFrame | None]:
    """The first benchmark candidate with cached bars, read from Redis, then the database.

    BenchmarkCacheService.get_benchmark_data fetches from Yahoo when the cache is
    cold or stale, so only its cache readers run here: an MCP read never fetches.
    """
    benchmark = copilot._benchmark_cache or get_benchmark_cache()
    candidates = benchmark.get_benchmark_candidates(market)
    for symbol in candidates:
        for load in (benchmark.load_benchmark_from_redis, benchmark.load_benchmark_from_database):
            frame = load(symbol, period, market)
            if frame is not None and not frame.empty:
                return symbol, frame
    return candidates[0], None

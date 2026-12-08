"""Watchlist reads and the one MCP write, watchlist_add."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from sqlalchemy import func

from app.models.stock_universe import StockUniverse
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.services.watchlist_capacity import check_watchlist_capacity, lock_watchlist

from ..models import ListWatchlistsArgs, ToolEnvelope, WatchlistAddArgs, WatchlistSnapshotArgs
from ..run_resolver import resolve_published_run_for_market
from .envelope import citation, envelope, fact
from .lookup import resolve_named
from .projection import candidate_record, is_core_scored_item, run_record


if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


def list_watchlists(copilot: MarketCopilotService, args: ListWatchlistsArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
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
    return envelope(
        f"{len(watchlists)} watchlists hold {total_items} symbols.",
        facts=[
            fact("watchlist_count", len(watchlists), "user_watchlists"),
            fact("total_watchlist_items", total_items, "watchlist_items"),
        ],
        citations=[
            citation("watchlist", row["name"], f"user_watchlists:{row['id']}")
            for row in watchlists[:5]
        ],
        next_actions=[
            "Use watchlist_snapshot with a watchlist name to inspect its current ratings and missing symbols."
            if watchlists
            else "Create a watchlist in StockScreenClaude before using watchlist_snapshot."
        ],
        freshness=copilot._freshness(user_watchlists="current"),
        watchlists=watchlists,
    )


def watchlist_snapshot(copilot: MarketCopilotService, args: WatchlistSnapshotArgs) -> ToolEnvelope:
    """Rate each symbol in its own market's published run."""
    with copilot._uow_scope() as uow:
        db = uow.session
        watchlist = resolve_named(db, UserWatchlist, args.watchlist)
        if watchlist is None:
            return envelope(
                f"Watchlist {args.watchlist!r} was not found.",
                facts=[],
                citations=[],
                next_actions=["Create the watchlist in StockScreenClaude before requesting a snapshot."],
                freshness=copilot._freshness(),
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
            return envelope(
                f"Watchlist {watchlist.name} has {len(watchlist_items)} symbols, but there is no published feature run to snapshot against.",
                facts=[fact("watchlist_size", len(watchlist_items), "user_watchlists")],
                citations=[citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}")],
                next_actions=["Publish a feature run before requesting a watchlist snapshot."],
                freshness=copilot._freshness(),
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
        symbols_by_run: dict[int, list[str]] = {}
        for symbol, market in market_of.items():
            # A symbol outside the active universe has no market; the leading run rates it.
            run = run_by_market.get(market) if market else latest_run
            if run is not None:
                symbols_by_run.setdefault(run.id, []).append(symbol)
        found: dict[str, Any] = {}
        for run_id, run_symbols in symbols_by_run.items():
            found.update(uow.feature_store.get_by_symbols_for_run(run_id, run_symbols))
        present = [found[symbol] for symbol in symbols if symbol in found]
        missing_symbols = [symbol for symbol in symbols if symbol not in found]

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
        {"runs_by_market": {market: run_record(run) for market, run in sorted(run_by_market.items())}}
        if other_runs
        else {}
    )

    present_items = [candidate_record(candidate) for candidate in present]
    strongest = [
        candidate_record(candidate)
        for candidate in sorted(
            present,
            key=lambda row: (is_core_scored_item(row), row.composite_score or -1),
            reverse=True,
        )[:3]
    ]
    next_actions: list[str] = []
    if missing_symbols:
        next_actions.append("Review symbols missing from the latest published feature run.")

    return envelope(
        f"Watchlist {watchlist.name} has {len(watchlist_items)} symbols; {len(present_items)} are present in {run_label} and {len(missing_symbols)} are missing.",
        facts=[
            fact("watchlist_id", watchlist.id, "user_watchlists"),
            fact("watchlist_size", len(watchlist_items), "user_watchlists"),
            fact("present_in_latest_run", len(present_items), "feature_runs", latest_run.as_of_date),
        ],
        citations=[
            citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}"),
            *(
                citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date)
                for run in [latest_run, *other_runs]
            ),
        ],
        next_actions=next_actions,
        freshness=copilot._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
        watchlist={"id": watchlist.id, "name": watchlist.name},
        items=present_items,
        strongest=strongest,
        missing_symbols=missing_symbols,
        run=run_record(latest_run),
        **multi_run,
    )


def watchlist_add(copilot: MarketCopilotService, args: WatchlistAddArgs) -> ToolEnvelope:
    writes_enabled = bool(getattr(copilot._settings, "mcp_watchlist_writes_enabled", False))
    with copilot._session_scope() as db:
        watchlist = resolve_named(db, UserWatchlist, args.watchlist)
        if watchlist is None:
            return envelope(
                f"Watchlist {args.watchlist!r} was not found.",
                facts=[],
                citations=[],
                next_actions=["Create the watchlist in StockScreenClaude before adding symbols."],
                freshness=copilot._freshness(),
                watchlist=None,
                added=[],
                skipped=args.symbols,
                writes_enabled=writes_enabled,
            )

        if not writes_enabled:
            return envelope(
                "Watchlist writes are disabled for this MCP server.",
                facts=[fact("writes_enabled", False, "settings")],
                citations=[citation("watchlist", watchlist.name, f"user_watchlists:{watchlist.id}")],
                next_actions=["Set MCP_WATCHLIST_WRITES_ENABLED=true to allow watchlist_add."],
                freshness=copilot._freshness(),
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
        # call_tool reports a WatchlistCapacityError as invalid_arguments.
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

    return envelope(
        f"Added {len(added)} symbols to watchlist {watchlist_name}; {len(skipped)} symbols were skipped"
        f" and {len(invalid)} were invalid.",
        facts=[
            fact("writes_enabled", True, "settings"),
            fact("added_count", len(added), "user_watchlists"),
            fact("skipped_count", len(skipped), "user_watchlists"),
            fact("invalid_count", len(invalid), "stock_universe"),
        ],
        citations=[citation("watchlist", watchlist_name, f"user_watchlists:{watchlist_id}")],
        next_actions=next_actions,
        freshness=copilot._freshness(),
        watchlist={"id": watchlist_id, "name": watchlist_name},
        added=added,
        skipped=skipped,
        invalid=invalid,
        writes_enabled=True,
    )

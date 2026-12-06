"""
API endpoints for Market Scan feature.
Handles CRUD operations for market scan watchlists and the aggregated
Daily Snapshot payload.
"""
from typing import Any, List

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session
from sqlalchemy import func

from ...database import get_db
from ...domain.markets.catalog import get_market_catalog
from ...domain.markets.key_markets import key_market_watchlist_defaults
from ...models.market_scan import ScanWatchlist
from ...schemas.market_scan import (
    DailySnapshotResponse,
    WatchlistSymbolCreate,
    WatchlistSymbolUpdate,
    WatchlistSymbolResponse,
    WatchlistResponse,
    ReorderRequest,
)
from ...services.daily_snapshot_service import (
    build_daily_snapshot_payload,
    daily_snapshot_cache_key,
    derived_outputs_version,
    get_or_build_daily_snapshot,
    latest_completed_scan,
    serialize_daily_snapshot_payload,
)
from ...wiring.bootstrap import get_get_scan_results_use_case, get_uow
from ._etag import etag_json_response

router = APIRouter()

_market_catalog = get_market_catalog()

# Default symbols for the US Key Markets watchlist.
DEFAULT_KEY_MARKETS = key_market_watchlist_defaults("US")


# The handler returns a raw Response so the cached JSON string is served
# byte-for-byte (the ETag hashes those exact bytes); response_model documents
# the contract in OpenAPI, and the payload is validated against it on the
# cache-miss path below.
@router.get("/daily-snapshot", response_model=DailySnapshotResponse)
def get_daily_snapshot(
    request: Request,
    market: str = Query("US", description="Market code (e.g. US, HK, JP, TW)"),
    uow: Any = Depends(get_uow),
    use_case: Any = Depends(get_get_scan_results_use_case),
):
    """Aggregated Daily Snapshot payload for one market in a single request.

    Replaces the per-section fan-out (watchlist + per-symbol history + scan
    bootstrap + scan results + group rankings) with one cached payload.
    Served with an ETag; clients sending ``If-None-Match`` get a 304.
    """
    code = str(market or "US").strip().upper()
    if code not in _market_catalog.supported_market_codes():
        supported = ", ".join(_market_catalog.supported_market_codes())
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported market '{market}'. Expected one of: {supported}.",
        )

    # One session for the whole request: the cache key's reads and every
    # section of a build share it, so the feature store probes the scan's run
    # once instead of once per section.
    with uow:
        db = uow.session
        # Keyed on the latest scan run and the late breadth/exposure outputs:
        # publishing either switches the key, so cached snapshots invalidate
        # immediately (TTL is just a backstop).
        scan = latest_completed_scan(db, code)
        cache_key = daily_snapshot_cache_key(
            code,
            scan.scan_id if scan else None,
            derived_outputs=derived_outputs_version(db, code),
        )

        def build_payload_json() -> str:
            payload = build_daily_snapshot_payload(
                db,
                market=code,
                market_display_name=_market_catalog.get(code).label,
                scan=scan,
                uow=uow,
                scan_results_use_case=use_case,
            )
            DailySnapshotResponse.model_validate(payload)
            return serialize_daily_snapshot_payload(payload)

        payload_json, etag = get_or_build_daily_snapshot(cache_key, build_payload_json)
    return etag_json_response(
        request, payload_json, etag, cache_control="private, max-age=60"
    )


@router.get("/watchlist/{list_name}", response_model=WatchlistResponse)
def get_watchlist(
    list_name: str,
    db: Session = Depends(get_db)
):
    """
    Get all symbols in a watchlist, ordered by position.
    Auto-seeds default symbols for 'key_markets' list if empty.
    """
    symbols = db.query(ScanWatchlist).filter(
        ScanWatchlist.list_name == list_name
    ).order_by(ScanWatchlist.position).all()

    # Seed defaults if list is empty and is key_markets
    if not symbols and list_name == "key_markets":
        for idx, item in enumerate(DEFAULT_KEY_MARKETS):
            new_symbol = ScanWatchlist(
                list_name=list_name,
                symbol=item["symbol"],
                display_name=item["display_name"],
                position=idx
            )
            db.add(new_symbol)
        db.commit()

        # Re-fetch after seeding
        symbols = db.query(ScanWatchlist).filter(
            ScanWatchlist.list_name == list_name
        ).order_by(ScanWatchlist.position).all()

    return WatchlistResponse(
        list_name=list_name,
        symbols=[WatchlistSymbolResponse.model_validate(s) for s in symbols],
        total=len(symbols)
    )


@router.post("/watchlist/{list_name}", response_model=WatchlistSymbolResponse)
def add_symbol(
    list_name: str,
    symbol_data: WatchlistSymbolCreate,
    db: Session = Depends(get_db)
):
    """
    Add a symbol to a watchlist.
    """
    # Check if symbol already exists in this list
    existing = db.query(ScanWatchlist).filter(
        ScanWatchlist.list_name == list_name,
        ScanWatchlist.symbol == symbol_data.symbol
    ).first()

    if existing:
        raise HTTPException(status_code=400, detail="Symbol already in watchlist")

    # Get max position
    max_pos = db.query(func.max(ScanWatchlist.position)).filter(
        ScanWatchlist.list_name == list_name
    ).scalar()
    max_pos = max_pos if max_pos is not None else -1

    new_symbol = ScanWatchlist(
        list_name=list_name,
        symbol=symbol_data.symbol,
        display_name=symbol_data.display_name,
        notes=symbol_data.notes,
        position=symbol_data.position if symbol_data.position is not None else max_pos + 1
    )
    db.add(new_symbol)
    db.commit()
    db.refresh(new_symbol)

    return WatchlistSymbolResponse.model_validate(new_symbol)


# Declared before PUT /watchlist/{list_name}/{symbol_id}: FastAPI matches routes
# in order, and that route would otherwise take "reorder" as an id and answer 422.
@router.put("/watchlist/{list_name}/reorder")
def reorder_symbols(
    list_name: str,
    reorder_data: ReorderRequest,
    db: Session = Depends(get_db)
):
    """
    Reorder symbols in a watchlist.
    Accepts an array of symbol IDs in the desired order.
    """
    for idx, symbol_id in enumerate(reorder_data.symbol_ids):
        symbol = db.query(ScanWatchlist).filter(
            ScanWatchlist.id == symbol_id,
            ScanWatchlist.list_name == list_name
        ).first()
        if symbol:
            symbol.position = idx

    db.commit()

    return {"status": "reordered", "count": len(reorder_data.symbol_ids)}


@router.put("/watchlist/{list_name}/{symbol_id}", response_model=WatchlistSymbolResponse)
def update_symbol(
    list_name: str,
    symbol_id: int,
    symbol_data: WatchlistSymbolUpdate,
    db: Session = Depends(get_db)
):
    """
    Update a symbol's metadata or position.
    """
    symbol = db.query(ScanWatchlist).filter(
        ScanWatchlist.id == symbol_id,
        ScanWatchlist.list_name == list_name
    ).first()

    if not symbol:
        raise HTTPException(status_code=404, detail="Symbol not found")

    if symbol_data.display_name is not None:
        symbol.display_name = symbol_data.display_name
    if symbol_data.notes is not None:
        symbol.notes = symbol_data.notes
    if symbol_data.position is not None:
        symbol.position = symbol_data.position

    db.commit()
    db.refresh(symbol)

    return WatchlistSymbolResponse.model_validate(symbol)


@router.delete("/watchlist/{list_name}/{symbol_id}")
def remove_symbol(
    list_name: str,
    symbol_id: int,
    db: Session = Depends(get_db)
):
    """
    Remove a symbol from a watchlist.
    """
    symbol = db.query(ScanWatchlist).filter(
        ScanWatchlist.id == symbol_id,
        ScanWatchlist.list_name == list_name
    ).first()

    if not symbol:
        raise HTTPException(status_code=404, detail="Symbol not found")

    deleted_symbol = symbol.symbol
    db.delete(symbol)
    db.commit()

    return {"status": "deleted", "symbol": deleted_symbol}

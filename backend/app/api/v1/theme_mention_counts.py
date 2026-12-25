"""Optional AssetFeed mention counts for the US tickers of a theme."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.stock_universe import StockUniverse
from app.services import assetfeed_mentions

router = APIRouter()


@router.get("/status")
def get_status():
    return {"enabled": assetfeed_mentions.is_enabled(), "days": assetfeed_mentions.days()}


@router.get("")
def get_mention_counts(
    symbols: Annotated[str, Query(min_length=1, max_length=6000)],
    db: Annotated[Session, Depends(get_db)],
):
    if not assetfeed_mentions.is_enabled():
        return {"enabled": False, "tickers": [], "omitted": [], "error": None}

    requested = list(dict.fromkeys(s.strip().upper() for s in symbols.split(",") if s.strip()))
    us = {
        row.symbol
        for row in db.query(StockUniverse.symbol).filter(
            StockUniverse.symbol.in_(requested), StockUniverse.market == "US"
        )
    }
    # AssetFeed can take seconds to answer; do not hold a pooled connection meanwhile.
    db.close()
    result = assetfeed_mentions.lookup([symbol for symbol in requested if symbol in us])
    return {"enabled": True, **result}

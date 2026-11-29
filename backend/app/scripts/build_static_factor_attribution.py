"""Fit the US Minervini top-10 picks on Fama-French factors for the US market artifact.

Picks are the committed replay seed plus the market history Release's picks list, which
the site records after each publish. The fit is the Backtest page's: the same counting,
the same calendar-time portfolio and the same models.

Runs as its own process after the export, so a crash, a Ken French outage or a timeout
cannot lose the market. Anything short of success leaves manifest.market.json as it was,
which advertises nothing.

Mid-session: reads stock_prices only and never past the export's as_of_date, so it cannot
see a partial bar and cannot reach a price provider. Ken French is downloaded each run.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas.validation import ValidationSourceKind
from app.scripts.build_static_scoreboard import StockPriceTable, write_atomic
from app.scripts.market_history import read_picks, read_seed
from app.scripts.scoreboard_ledger import format_timestamp
from app.services import factor_returns_service
from app.services.factor_attribution_service import ATTRIBUTION_HORIZONS, fit_portfolio, portfolio_returns
from app.services.market_calendar_service import MarketCalendarService
from app.services.static_market_artifact_contract import (
    STATIC_FACTOR_ATTRIBUTION_SCHEMA_VERSION,
    STATIC_MARKET_METADATA_FILENAME,
    read_static_market_manifest,
)
from app.services.validation_service import EXTENSION_LOOKBEHIND, CachedPriceSource, RawValidationEvent

MARKET = "US"
# ponytail: the build's stock_prices hold the 730-day price bundle, so picks start late enough
# that their 50 sessions before entry fit inside it, as the Backtest page's do in its five
# years. Ceiling: older picks drop out of the fit; a longer one needs a longer bundle.
PRICE_WINDOW = timedelta(days=730)
PICK_WINDOW = PRICE_WINDOW - EXTENSION_LOOKBEHIND


def load_picks(published: Path | None) -> dict[str, dict[str, Any]]:
    """The seed plus the published list; the seed wins on its dates. None means the Release
    has no list. A list that is missing, empty or cut short raises, so a failed download can
    never fit the seed alone."""
    if published is None:
        print("::warning::No published factor picks; fitting the committed seed only.", flush=True)
        return read_seed()
    return {**read_picks(published.read_bytes()), **read_seed()}


def build_factor_attribution(
    picks: dict[str, dict[str, Any]],
    *,
    as_of_date: date,
    prices: CachedPriceSource,
    calendar: MarketCalendarService,
    factors: pd.DataFrame,
    generated_at: datetime,
) -> dict[str, Any]:
    cutoff = as_of_date - PICK_WINDOW
    # Picks before the cutoff only suppress overlapping later ones, as on the Backtest page.
    events = [
        RawValidationEvent(symbol, ValidationSourceKind.REPLAY_PICK, f"replay:{MARKET}:{day}", day, {})
        for day, record in ((date.fromisoformat(key), value) for key, value in picks.items())
        if cutoff - EXTENSION_LOOKBEHIND <= day <= as_of_date
        for symbol in record["symbols"]
    ]
    first = min((event.event_at for event in events), default=as_of_date)
    sessions = calendar.trading_days(MARKET, first - EXTENSION_LOOKBEHIND, as_of_date)
    frames = prices.get_many_cached_only(sorted({event.symbol for event in events}))
    horizons = {
        str(horizon): fit_portfolio(
            portfolio_returns(events, sessions, frames, horizon=horizon, cutoff=cutoff, through=as_of_date),
            factors,
        ).model_dump(mode="json")
        for horizon in ATTRIBUTION_HORIZONS
    }
    counted = [day for day in picks if cutoff <= date.fromisoformat(day) <= as_of_date]
    return {
        "schema_version": STATIC_FACTOR_ATTRIBUTION_SCHEMA_VERSION,
        "market": MARKET,
        "as_of_date": as_of_date.isoformat(),
        "generated_at": format_timestamp(generated_at),
        "picks_since": min(counted, default=None),
        # Shown on the page, so a list that stopped growing is visible.
        "picks_through": max(counted, default=None),
        "horizons": horizons,
    }


def write_factor_attribution(
    *,
    market_dir: Path,
    published_picks: Path | None,
    db: Session,
    calendar: MarketCalendarService,
    factors: pd.DataFrame,
    now: datetime,
) -> dict[str, Any]:
    """Write and advertise the asset."""
    manifest_path = market_dir / STATIC_MARKET_METADATA_FILENAME
    manifest = read_static_market_manifest(manifest_path, expected_market=MARKET)
    entry = manifest["entry"]
    as_of_date = date.fromisoformat(entry["as_of_date"])
    payload = build_factor_attribution(
        load_picks(published_picks),
        as_of_date=as_of_date,
        prices=StockPriceTable(db, start=as_of_date - PRICE_WINDOW, through=as_of_date, include_adj_close=True),
        calendar=calendar,
        factors=factors,
        generated_at=now,
    )
    write_atomic(
        market_dir / "factor_attribution.json", json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    )
    entry["assets"]["factor_attribution"] = {"path": f"markets/{MARKET.lower()}/factor_attribution.json"}
    write_atomic(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for horizon, result in payload["horizons"].items():
        print(f"{MARKET} factor attribution at {horizon} sessions: {result['status']}, {result['fit_days']} fit days", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-dir", required=True, type=Path)
    parser.add_argument("--picks", type=Path, help="The downloaded factor-picks-v1.jsonl.gz; omit when the Release has none")
    args = parser.parse_args(argv)
    factors = factor_returns_service.read_ken_french(MARKET)
    with SessionLocal() as db:
        write_factor_attribution(
            market_dir=args.market_dir,
            published_picks=args.picks,
            db=db,
            calendar=MarketCalendarService(),
            factors=factors,
            now=datetime.now(timezone.utc),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

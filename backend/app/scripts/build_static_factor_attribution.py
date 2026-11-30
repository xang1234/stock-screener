"""Fit a market's Minervini top-10 picks on its factors for the market artifact.

Picks are the committed replay seed plus the market history Release's picks list, which
the site records after each publish. The fit is the Backtest page's: the same counting,
the same calendar-time portfolio and the same models. FACTOR_MARKETS names what each
market is regressed on: Ken French's factors for US, the local market for the others.

Runs as its own process after the export, so a crash, a factor outage or a timeout
cannot lose the market. Anything short of success leaves manifest.market.json as it was,
which advertises nothing.

Mid-session: reads stock_prices only and never past the export's as_of_date, so it cannot
see a partial bar and cannot reach a price provider. Ken French is downloaded each run; a
local market's benchmark comes from the same stock_prices and can end before the picks do.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.schemas.validation import ValidationSourceKind
from app.scripts.build_static_scoreboard import StockPriceTable, write_atomic
from app.scripts.factor_markets import FACTOR_MARKETS, LocalCapm, describe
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

# ponytail: the build's stock_prices hold the 730-day price bundle, so picks start late enough
# that their 50 sessions before entry fit inside it, as the Backtest page's do in its five
# years. Ceiling: older picks drop out of the fit; a longer one needs a longer bundle.
PRICE_WINDOW = timedelta(days=730)
PICK_WINDOW = PRICE_WINDOW - EXTENSION_LOOKBEHIND


MAX_BENCHMARK_DAILY_MOVE = 0.5


class MissingBenchmark(RuntimeError):
    """The local market's benchmark has no adjusted close to regress on."""


class MissingPicks(RuntimeError):
    """The Release has no picks list and the market has no committed seed."""


def load_picks(market: str, published: Path | None) -> dict[str, dict[str, Any]]:
    """The seed plus the published list; the seed wins on its dates. None means the Release
    has no list. A list that is missing, empty or cut short raises, so a failed download can
    never fit the seed alone."""
    if published is None:
        if not (seed := read_seed(market)):
            raise MissingPicks(f"{market} has no published factor picks and no committed seed")
        print(f"::warning::No published {market} factor picks; fitting the committed seed only.", flush=True)
        return seed
    return {**read_picks(published.read_bytes()), **read_seed(market)}


def local_market_factors(prices: CachedPriceSource, benchmark: str, sessions: list[date]) -> pd.DataFrame:
    """``benchmark``'s close-to-close return with dividends as ``mkt_rf`` on each session that
    has its bar and the one before. A non-finite or non-positive close is a missing bar, as on
    the portfolio side. Sessions with no return are left out, so the last row is the
    benchmark's last day and fit_portfolio counts the portfolio days after it."""
    frame = prices.get_many_cached_only([benchmark]).get(benchmark)
    closes = (frame["Adj Close"] if frame is not None else pd.Series(dtype=float)).astype(float)
    closes = closes.reindex(pd.DatetimeIndex(sessions))
    market = closes.where(np.isfinite(closes) & (closes > 0)).pct_change(fill_method=None)
    # A broad-market ETF never moves this far in a session; the worst real index day on record
    # (HSI, 1987-10-26) was -33%. A bigger move is a provider glitch, such as Yahoo adjusting
    # 1306.T's 2026-03-30 10:1 split twice (-90%, then +948%), so it is left out.
    market = market[market.abs() <= MAX_BENCHMARK_DAILY_MOVE]
    if market.empty:
        raise MissingBenchmark(f"{benchmark} has no adjusted closes in stock_prices through {sessions[-1]}")
    # ponytail: rf=0 biases alpha by about (1-beta)*rf, measured <=0.5 pt/yr on US against an
    # alpha SE of 12-21 pt/yr. A per-market risk-free rate is the upgrade.
    return pd.DataFrame({"mkt_rf": market, "rf": 0.0})


def market_factors(
    market: str, prices: CachedPriceSource, calendar: MarketCalendarService, as_of_date: date
) -> pd.DataFrame:
    """The daily factors FACTOR_MARKETS names for ``market``, with ``rf``."""
    source = FACTOR_MARKETS[market]
    if isinstance(source, LocalCapm):
        sessions = calendar.trading_days(market, as_of_date - PRICE_WINDOW, as_of_date)
        return local_market_factors(prices, source.benchmark, sessions)
    return factor_returns_service.read_ken_french(market)


def build_factor_attribution(
    picks: dict[str, dict[str, Any]],
    *,
    market: str,
    as_of_date: date,
    prices: CachedPriceSource,
    calendar: MarketCalendarService,
    factors: pd.DataFrame,
    generated_at: datetime,
) -> dict[str, Any]:
    source = FACTOR_MARKETS[market]
    cutoff = as_of_date - PICK_WINDOW
    # Picks before the cutoff only suppress overlapping later ones, as on the Backtest page.
    events = [
        RawValidationEvent(symbol, ValidationSourceKind.REPLAY_PICK, f"replay:{market}:{day}", day, {})
        for day, record in ((date.fromisoformat(key), value) for key, value in picks.items())
        if cutoff - EXTENSION_LOOKBEHIND <= day <= as_of_date
        for symbol in record["symbols"]
    ]
    first = min((event.event_at for event in events), default=as_of_date)
    sessions = calendar.trading_days(market, first - EXTENSION_LOOKBEHIND, as_of_date)
    frames = prices.get_many_cached_only(sorted({event.symbol for event in events}))
    horizons = {
        str(horizon): fit_portfolio(
            portfolio_returns(events, sessions, frames, horizon=horizon, cutoff=cutoff, through=as_of_date),
            factors,
            source.models,
        ).model_dump(mode="json")
        for horizon in ATTRIBUTION_HORIZONS
    }
    counted = [day for day in picks if cutoff <= date.fromisoformat(day) <= as_of_date]
    return {
        "schema_version": STATIC_FACTOR_ATTRIBUTION_SCHEMA_VERSION,
        "market": market,
        "as_of_date": as_of_date.isoformat(),
        "generated_at": format_timestamp(generated_at),
        "factors": describe(source),
        "picks_since": min(counted, default=None),
        # Shown on the page, so a list that stopped growing is visible.
        "picks_through": max(counted, default=None),
        # The page says which counted picks were replayed rather than recorded by the site.
        "replayed_through": max((day for day in counted if picks[day]["origin"] == "replay"), default=None),
        "horizons": horizons,
    }


def write_factor_attribution(
    *,
    market: str,
    market_dir: Path,
    published_picks: Path | None,
    db: Session,
    calendar: MarketCalendarService,
    now: datetime,
) -> dict[str, Any]:
    """Write and advertise the asset."""
    manifest_path = market_dir / STATIC_MARKET_METADATA_FILENAME
    manifest = read_static_market_manifest(manifest_path, expected_market=market)
    entry = manifest["entry"]
    as_of_date = date.fromisoformat(entry["as_of_date"])
    picks = load_picks(market, published_picks)
    prices = StockPriceTable(db, start=as_of_date - PRICE_WINDOW, through=as_of_date, include_adj_close=True)
    payload = build_factor_attribution(
        picks,
        market=market,
        as_of_date=as_of_date,
        prices=prices,
        calendar=calendar,
        factors=market_factors(market, prices, calendar, as_of_date),
        generated_at=now,
    )
    write_atomic(
        market_dir / "factor_attribution.json", json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
    )
    entry["assets"]["factor_attribution"] = {"path": f"markets/{market.lower()}/factor_attribution.json"}
    write_atomic(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for horizon, result in payload["horizons"].items():
        print(f"{market} factor attribution at {horizon} sessions: {result['status']}, {result['fit_days']} fit days", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", required=True, choices=sorted(FACTOR_MARKETS))
    parser.add_argument("--market-dir", required=True, type=Path)
    parser.add_argument("--picks", type=Path, help="The downloaded factor-picks-v1.jsonl.gz; omit when the Release has none")
    args = parser.parse_args(argv)
    with SessionLocal() as db:
        try:
            write_factor_attribution(
                market=args.market,
                market_dir=args.market_dir,
                published_picks=args.picks,
                db=db,
                calendar=MarketCalendarService(),
                now=datetime.now(timezone.utc),
            )
        except (MissingBenchmark, MissingPicks) as exc:
            print(f"::warning::{exc}; {args.market} publishes without factor attribution.", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

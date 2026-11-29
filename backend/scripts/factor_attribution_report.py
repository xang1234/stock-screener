"""Factor attribution of the replay picks against Ken French US daily factors.

Holds every replay pick counted at one validation horizon from its entry session's close to
its exit session's close (the last completed session while its window is open), averages
the held picks' daily returns into a calendar-time portfolio, and regresses its excess
return on each model in FACTOR_MODELS. Picks come from the five years the price cache
keeps. A significant alpha that survives momentum and size is skill; one that vanishes was
factor exposure.

Mid-session: it reads cached prices through the market's last completed session only, so
today's partial bar is never used, and it triggers no price fetch (cache-only reads). The
cut-off is fixed at start, so a close during the run changes nothing. It reads the factors
the weekly task stores, or the Ken French files in --factors-dir, and writes nothing.

Usage:
    python scripts/factor_attribution_report.py --horizon 20 --factors-dir ~/ken-french
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.analysis.factor_attribution import FACTOR_MODELS  # noqa: E402
from app.database import SessionLocal  # noqa: E402
from app.schemas.validation import FactorAttributionStatus, ValidationSourceKind  # noqa: E402
from app.services.factor_attribution_service import factor_attribution  # noqa: E402
from app.services.factor_returns_service import read_ken_french  # noqa: E402
from app.services.validation_service import HORIZONS  # noqa: E402

FACTOR_NAMES = tuple(dict.fromkeys(name for names in FACTOR_MODELS.values() for name in names))
# A one-session hold enters and exits on one close, so it earns no close-to-close return.
ATTRIBUTION_HORIZONS = tuple(horizon for horizon in HORIZONS if horizon > 1)


def print_report(report: dict) -> None:
    print(
        f"Replay picks, {report['market']}, {report['horizon']}-session holds"
        f" (market open during run: {'yes' if report['market_open_during_run'] else 'no'})"
    )
    print(
        f"Portfolio {report['start']}..{report['end']}: {report['n_days']} days,"
        f" {report['avg_holdings']} holdings/day on average"
    )
    print(
        f"Ken French factors through {report['factors_through']}:"
        f" {report['days_after_factors']} portfolio days after it dropped"
    )
    print()
    print(
        f"{'model':<9}{'days':>5}{'alpha %/yr':>12}{'alpha t':>9}"
        + "".join(f"{name:>15}" for name in FACTOR_NAMES)
        + f"{'R2':>7}"
    )
    for fit in report["fits"]:
        loadings = "".join(
            f"{fit['loadings'][name]:>8.2f} ({fit['t_stats'][name]:>4.1f})"
            if name in fit["loadings"]
            else " " * 15
            for name in FACTOR_NAMES
        )
        print(
            f"{fit['model']:<9}{fit['n_days']:>5}{fit['alpha_annualized_pct']:>12.1f}"
            f"{fit['alpha_t']:>9.2f}{loadings}{fit['r_squared']:>7.2f}"
        )
    print(f"\nEach cell is loading (Newey-West t, {report['fits'][0]['hac_lags']} lags).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", default="US")
    parser.add_argument("--horizon", type=int, default=20, choices=ATTRIBUTION_HORIZONS)
    parser.add_argument("--factors-dir", type=Path, help="folder with the three Ken French CSVs or zips")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args()
    market = args.market.strip().upper()
    if market != "US":
        parser.error(f"only US factors are wired up; {market} needs regional Ken French files")

    logging.basicConfig(level=logging.WARNING)
    from app.wiring.bootstrap import (
        get_market_calendar_service,
        get_price_cache,
        initialize_process_runtime_services,
    )

    initialize_process_runtime_services()
    calendar = get_market_calendar_service()
    factors = read_ken_french(market, args.factors_dir) if args.factors_dir else None
    db = SessionLocal()
    try:
        market_open = calendar.is_market_open(market)
        attribution = factor_attribution(
            db,
            calendar,
            get_price_cache(),
            source_kind=ValidationSourceKind.REPLAY_PICK,
            market=market,
            horizon=args.horizon,
            factors=factors,
        )
    finally:
        db.close()
    if attribution.status != FactorAttributionStatus.OK:
        print(
            f"No {market} attribution at the {args.horizon}-session horizon:"
            f" {attribution.status.value} ({attribution.n_days} portfolio days,"
            f" factors through {attribution.factors_through})."
        )
        return 1

    report = {
        "market": market,
        "horizon": args.horizon,
        "market_open_during_run": market_open,
        **attribution.model_dump(mode="json"),
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

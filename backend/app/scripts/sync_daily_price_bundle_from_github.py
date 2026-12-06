"""Sync the latest daily GitHub price bundle into the local runtime database."""

from __future__ import annotations

import argparse

from app.database import SessionLocal
from app.scripts._runtime import prepare_runtime
from app.services.daily_price_bundle_service import DailyPriceBundleService
from app.wiring.bootstrap import get_daily_price_bundle_service, get_price_cache


NON_FATAL_SYNC_STATUSES = {"success", "up_to_date", "live_only", "missing_manifest"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--market",
        required=True,
        choices=list(DailyPriceBundleService.DAILY_PRICE_SUPPORTED_MARKETS),
        help="Market code to sync from the GitHub daily price release.",
    )
    parser.add_argument(
        "--warm-redis-symbols",
        type=int,
        default=None,
        help="Override the number of imported symbols to warm back into Redis immediately.",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="Import a stale GitHub bundle as a baseline before refreshing daily prices.",
    )
    parser.add_argument(
        "--reimport",
        action="store_true",
        help=(
            "Download and import the latest bundle even if its revision was already "
            "imported (repair). A stale bundle still needs --allow-stale."
        ),
    )
    args = parser.parse_args()

    prepare_runtime()
    service = get_daily_price_bundle_service()

    with SessionLocal() as db:
        result = service.sync_from_github(
            db,
            market=args.market,
            warm_redis_symbols=args.warm_redis_symbols,
            allow_stale=args.allow_stale,
            reimport=args.reimport,
            price_cache=get_price_cache(),
        )

    print("Daily GitHub price sync result:")
    for key, value in result.items():
        print(f"  - {key}: {value}")

    return 0 if result.get("status") in NON_FATAL_SYNC_STATUSES else 1


if __name__ == "__main__":
    raise SystemExit(main())

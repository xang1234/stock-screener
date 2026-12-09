"""Prune unreferenced feature runs, then optionally compact the rows that stay.

Dry run by default. Published runs feed validation (up to a year of them) and
historical lookups, so choose --keep-published against how far back those
should reach. --dedupe-setup-details drops the screener copy of the setup
payload from details_json rows written before the scan result assembler
stopped storing it; it runs before --backfill-table-details, which rewrites
the derived columns of rows written before the setup-payload and screener
breakdown strip or the typed hot columns. --compact-historical-details then
cuts details_json down to those table details on published runs older than
--keep-full-days that are neither their universe's newest nor referenced by a
pointer or scan; the weekly task does the same. VACUUM FULL holds an exclusive
lock on stock_feature_daily while it rewrites it, blocking every scan page,
and needs free disk about the size of the rows that stay.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import text

from app.database import SessionLocal, engine
from app.services.feature_run_retention import (
    backfill_compact_table_details,
    compact_historical_feature_details,
    dedupe_setup_details,
    prune_feature_runs,
)


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="report only (default)")
    mode.add_argument("--apply", action="store_true", help="delete, rewrite and commit")
    parser.add_argument(
        "--keep-published",
        type=_non_negative_int,
        default=14,
        metavar="N",
        help="newest published sessions to keep per universe (default 14)",
    )
    parser.add_argument(
        "--keep-failed-days",
        type=_non_negative_int,
        default=7,
        metavar="N",
        help="keep failed runs younger than N days (default 7)",
    )
    parser.add_argument(
        "--dedupe-setup-details",
        action="store_true",
        help="drop the screener copy of the setup payload from details_json in batches",
    )
    parser.add_argument(
        "--backfill-table-details",
        action="store_true",
        help="rewrite stale table_details_json and typed columns in batches",
    )
    parser.add_argument(
        "--compact-historical-details",
        action="store_true",
        help="cut details_json of cold published runs down to their table details in batches",
    )
    parser.add_argument(
        "--keep-full-days",
        type=_non_negative_int,
        default=14,
        metavar="N",
        help="keep full details on runs as of the last N days (default 14)",
    )
    parser.add_argument(
        "--vacuum-full",
        action="store_true",
        help="run VACUUM FULL ANALYZE stock_feature_daily after --apply",
    )
    args = parser.parse_args(argv)
    if args.vacuum_full and not args.apply:
        parser.error("--vacuum-full requires --apply")

    with SessionLocal() as session:
        report = prune_feature_runs(
            session,
            keep_published_per_universe=args.keep_published,
            keep_failed_days=args.keep_failed_days,
            dry_run=not args.apply,
        )
        if args.apply:
            session.commit()
        print(json.dumps(asdict(report), indent=2), flush=True)
        if args.dedupe_setup_details:
            rows = dedupe_setup_details(session, dry_run=not args.apply)
            print(f"setup details rows {'rewritten' if args.apply else 'duplicated'}: {rows}", flush=True)
        if args.backfill_table_details:
            rows = backfill_compact_table_details(session, dry_run=not args.apply)
            print(f"table details rows {'rewritten' if args.apply else 'stale'}: {rows}", flush=True)
        if args.compact_historical_details:
            rows = compact_historical_feature_details(
                session, keep_full_days=args.keep_full_days, dry_run=not args.apply
            )
            print(f"historical details rows {'compacted' if args.apply else 'to compact'}: {rows}", flush=True)

    if args.vacuum_full:
        with engine.execution_options(isolation_level="AUTOCOMMIT").connect() as connection:
            print("VACUUM FULL ANALYZE stock_feature_daily", flush=True)
            connection.execute(text("VACUUM FULL ANALYZE stock_feature_daily"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prune unreferenced social runs, then optionally compact the tables they lived in.

Dry run by default, and failed runs only. --keep-published also prunes the
oldest published runs beyond the newest N. --vacuum-full rewrites the social
run tables and scan_results; each VACUUM FULL holds an exclusive lock on its
table while it runs, blocking reads, and needs free disk about the size of the
rows that stay.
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
from app.services.social_run_retention import prune_social_runs

VACUUM_TABLES = (
    "social_signal_snapshots",
    "social_run_work",
    "social_signal_runs",
    "scan_results",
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
    mode.add_argument("--apply", action="store_true", help="delete and commit")
    parser.add_argument(
        "--keep-failed-days",
        type=_non_negative_int,
        default=7,
        metavar="N",
        help="keep failed runs younger than N days (default 7)",
    )
    parser.add_argument(
        "--keep-published",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help="also prune published runs beyond the newest N (default: keep all)",
    )
    parser.add_argument(
        "--vacuum-full",
        action="store_true",
        help=f"run VACUUM FULL ANALYZE on {', '.join(VACUUM_TABLES)} after --apply",
    )
    args = parser.parse_args(argv)
    if args.vacuum_full and not args.apply:
        parser.error("--vacuum-full requires --apply")

    with SessionLocal() as session:
        report = prune_social_runs(
            session,
            keep_failed_days=args.keep_failed_days,
            keep_published_runs=args.keep_published,
            dry_run=not args.apply,
        )
        if args.apply:
            session.commit()
        print(json.dumps(asdict(report), indent=2), flush=True)

    if args.vacuum_full:
        # VACUUM cannot run inside a transaction block.
        with engine.execution_options(isolation_level="AUTOCOMMIT").connect() as connection:
            for table in VACUUM_TABLES:
                print(f"VACUUM FULL ANALYZE {table}", flush=True)
                connection.execute(text(f"VACUUM FULL ANALYZE {table}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

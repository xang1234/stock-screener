"""Prune unreachable economic taxonomy storage, then optionally compact it.

Dry run by default. Pause celery-general and celery-beat before --apply:
an in-flight refresh fails when its unpublished artifacts are pruned, and
VACUUM FULL holds an exclusive lock on each table while it rewrites it.
--apply first copies every uncaptured publication into theme history and
refuses to prune while a capture fails, so it never drops a generation history
could still capture. Bundles that fail verification are recorded as history
gaps, then pruned; it refuses to prune if recording one fails.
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
from sqlalchemy.exc import SQLAlchemyError

from app.database import SessionLocal, engine
from app.services.economic_taxonomy_gc import prune_economic_storage
from app.services.theme_history import catch_up, record_gaps

# Largest expected reclaim first, so free disk grows before the later rewrites.
VACUUM_TABLES = (
    "economic_generation_input_manifests",
    "economic_interpretation_selections",
    "economic_reader_snapshot_entries",
    "economic_taxonomy_projection_events",
    "economic_taxonomy_projection_delivery_attempts",
    "economic_taxonomy_projection_delivery_events",
    "economic_theme_metrics",
    "economic_serving_generation_events",
    "economic_interpretation_sets",
    "economic_metrics_revisions",
    "economic_reader_snapshot_bundles",
    "economic_serving_generations",
)
# --orphans-only prunes only these, so it leaves the other tables unlocked.
ORPHAN_VACUUM_TABLES = (
    "economic_generation_input_manifests",
    "economic_interpretation_selections",
    "economic_interpretation_sets",
)


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="count rows to delete (default)"
    )
    mode.add_argument("--apply", action="store_true", help="delete and commit")
    parser.add_argument(
        "--orphans-only",
        action="store_true",
        help="keep every generation; prune only unreferenced sets and manifests",
    )
    parser.add_argument(
        "--keep-published",
        type=_non_negative_int,
        default=5,
        metavar="N",
        help="newest published generations to keep (default 5)",
    )
    parser.add_argument(
        "--vacuum-full",
        action="store_true",
        help="run VACUUM FULL ANALYZE on the pruned tables after --apply",
    )
    args = parser.parse_args(argv)
    if args.vacuum_full and not args.apply:
        parser.error("--vacuum-full requires --apply")

    history = None
    if args.apply and not args.orphans_only:
        # A generation pruned before history captures it is lost for good.
        # Loop on any progress: a concurrent catch-up may take a batch first.
        captured = 0
        while True:
            history = catch_up(SessionLocal, limit=500)
            captured += history["captured"]
            if not (history["captured"] or history.get("already_captured")):
                break
        history["captured"] = captured
        # Unverifiable bundles can never be captured; a failed capture can.
        failed = [
            row for row in history["unavailable"]
            if row["reason"].startswith("capture_failed")
        ]
        if failed:
            print(
                "refusing to prune: history capture failed for "
                + json.dumps(failed)
                + "; fix it and rerun",
                file=sys.stderr,
            )
            return 1
        try:
            record_gaps(SessionLocal, history["unavailable"])
        except (LookupError, SQLAlchemyError) as exc:
            print(
                f"refusing to prune: recording history gaps failed: {exc}; fix it and rerun",
                file=sys.stderr,
            )
            return 1

    with SessionLocal() as session:
        report = prune_economic_storage(
            session,
            keep_published_generations=args.keep_published,
            include_superseded=not args.orphans_only,
            dry_run=not args.apply,
        )
        if args.apply:
            session.commit()
    output = asdict(report)
    if history is not None:
        output["history"] = history
    print(json.dumps(output, indent=2), flush=True)

    if args.vacuum_full:
        with engine.execution_options(isolation_level="AUTOCOMMIT").connect() as connection:
            tables = ORPHAN_VACUUM_TABLES if args.orphans_only else VACUUM_TABLES
            for table in tables:
                print(f"VACUUM FULL ANALYZE {table}", flush=True)
                connection.execute(text(f"VACUUM FULL ANALYZE {table}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Catch up and audit point-in-time Economic Theme history.

    venv/bin/python -m app.scripts.theme_history catch-up [--limit 50]
    venv/bin/python -m app.scripts.theme_history gaps [--output gaps.json]

``catch-up`` copies published generations that history lacks, oldest first,
and is safe to rerun or interrupt. ``gaps`` only reads: it writes the gap
manifest, naming each uncaptured publication's reason after re-verifying its
bundle, each captured generation whose parent was never captured, and each
metric methodology change. Both print JSON. Invalid arguments exit 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="theme_history")
    commands = parser.add_subparsers(dest="command", required=True)
    catch_up_parser = commands.add_parser("catch-up")
    catch_up_parser.add_argument("--limit", type=int, default=50, choices=range(1, 501), metavar="1..500")
    gaps_parser = commands.add_parser("gaps")
    gaps_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    from app.database import SessionLocal
    from app.services.theme_history import catch_up, gap_manifest

    if args.command == "catch-up":
        result = catch_up(SessionLocal, limit=args.limit)
    else:
        with SessionLocal() as db:
            result = gap_manifest(db, verify=True)
    text = json.dumps(result, indent=2, sort_keys=True)
    if getattr(args, "output", None):
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

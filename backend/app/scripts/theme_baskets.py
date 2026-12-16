"""Compute the chained theme baskets of each enabled market.

    venv/bin/python -m app.scripts.theme_baskets [--market US ...]

Recomputes the latest sessions and writes only rows whose values changed, so
it is safe to rerun. Prints JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="theme_baskets")
    parser.add_argument("--market", action="append", type=str.upper)
    args = parser.parse_args(argv)

    from app.database import SessionLocal
    from app.services.theme_baskets import catch_up
    from app.wiring.bootstrap import initialize_process_runtime_services

    initialize_process_runtime_services(session_factory=SessionLocal)
    print(json.dumps(catch_up(SessionLocal, markets=args.market), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

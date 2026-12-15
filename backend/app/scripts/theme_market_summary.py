"""Store the per-market price summaries a published generation lacks.

    venv/bin/python -m app.scripts.theme_market_summary [--generation-id UUID]

Without ``--generation-id`` it fills the serving generation. Markets already
stored are kept as they are, so it is safe to rerun. Prints JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from uuid import UUID


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="theme_market_summary")
    parser.add_argument("--generation-id", type=UUID)
    args = parser.parse_args(argv)

    from app.database import SessionLocal
    from app.services.theme_market_summary import catch_up
    from app.wiring.bootstrap import initialize_process_runtime_services

    initialize_process_runtime_services(session_factory=SessionLocal)
    print(json.dumps(catch_up(SessionLocal, args.generation_id), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Refresh SEC 8-K events, SEC fails-to-deliver and FINRA short interest before a US static build.

Targets the best-ranked symbols of the latest published US feature run, else
the largest active US market caps. Sources whose credentials are unset are
skipped: SEC needs EXPOSURE_SEC_USER_AGENT (or SEC_EDGAR_USER_AGENT), FINRA
needs FINRA_CLIENT_ID and FINRA_CLIENT_SECRET. Prints a JSON summary.

    python scripts/sync_static_us_filings.py --limit 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.database import SessionLocal
from app.services.static_us_filings_context import (
    sync_static_us_filings_context,
    top_static_us_symbols,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=200, help="most symbols to refresh (default: 200)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with SessionLocal() as db:
        symbols = top_static_us_symbols(db, args.limit)
        summary = sync_static_us_filings_context(db, symbols, max_symbols=args.limit)
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

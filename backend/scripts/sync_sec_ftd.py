"""Download SEC fails-to-deliver files and store their rows in sec_ftd_history.

Each period names one half-month file as YYYYMM plus ``a`` (first half) or
``b`` (second half), the stem of SEC's ``cnsfails202611a.zip``. Re-running a
period overwrites its rows. Needs EXPOSURE_SEC_USER_AGENT (or
SEC_EDGAR_USER_AGENT) and spends the shared ``sec_edgar`` rate budget.

    python scripts/sync_sec_ftd.py 202611a 202611b --symbols AAPL MSFT
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from app.database import SessionLocal
from app.services.short_interest_service import sync_sec_ftd_period


def parse_period(value: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"(\d{4})(0[1-9]|1[0-2])([ab])", value.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError(f"expected YYYYMMa or YYYYMMb, got {value!r}")
    return int(match[1]), int(match[2]), match[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("periods", nargs="+", type=parse_period, metavar="YYYYMMa|b")
    parser.add_argument("--symbols", nargs="+", help="store only these symbols (default: every symbol in the file)")
    args = parser.parse_args(argv)
    symbols = set(args.symbols) if args.symbols else None
    with SessionLocal() as db:
        for year, month, half in args.periods:
            written = sync_sec_ftd_period(db, year, month, half, symbols=symbols)
            print(f"{year:04d}{month:02d}{half}: {written} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

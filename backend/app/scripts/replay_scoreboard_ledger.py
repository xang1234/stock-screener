"""Operator CLI: replay price-only screens into the scoreboard ledger's pre-ledger era.

``run`` appends one replayed day per completed session to a plain JSONL file and skips
the dates that file already holds, so an interrupted run resumes, and processes over
disjoint date ranges, each with its own file, can run side by side. ``merge`` puts
those days ahead of a downloaded ledger and keeps every existing line byte for byte.
Neither writes to the database or the Release; see docs/runbooks/scoreboard-ledger.md.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from app.scripts.replay_scan_picks import read_only_session_factory
from app.scripts.scoreboard_ledger import (
    MARKETS,
    AssetRead,
    AssetState,
    LedgerCorrupt,
    LedgerError,
    Origin,
    asset_name,
    canonical_line,
    load_ledger,
    parse_line,
    read_asset,
    write_ledger,
)
from app.services.scoreboard_replay_service import replay_days, replay_presets


def current_ledger(ledger_dir: Path, market: str) -> AssetRead:
    asset = read_asset(ledger_dir / asset_name(market), market)
    if asset.state is not AssetState.VALID:
        raise LedgerError(f"{market} ledger in {ledger_dir} is {asset.state.value}")
    return asset


def read_replay(path: Path) -> dict[date, str]:
    """Each replayed day's canonical line by date. Anything else in the file is an error."""
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise LedgerCorrupt(f"{path} ends in a partial line")
    lines: dict[date, str] = {}
    for line in text.split("\n")[:-1]:
        day = parse_line(line)
        if day.origin is not Origin.REPLAY:
            raise LedgerCorrupt(f"{path} holds a {day.origin.value} day, {day.as_of_date}")
        if day.as_of_date in lines:
            raise LedgerCorrupt(f"{path} holds {day.as_of_date} twice")
        lines[day.as_of_date] = line
    return lines


def screens(lines: Iterable[str]) -> set[frozenset[str]]:
    """Each distinct set of presets the lines hold."""
    return {frozenset(parse_line(line).presets) for line in lines}


def drop_partial_line(path: Path) -> None:
    """Cut an unfinished last line, as an interrupted write leaves, so the run redoes that date."""
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")
        print(f"::warning::Dropped a partial last line from {path}", flush=True)


def cmd_run(args: argparse.Namespace) -> int:
    first = min(current_ledger(args.ledger_dir, args.market).days, default=None)
    if first is not None and args.end >= first:
        raise LedgerError(f"--end {args.end} is not before the {args.market} ledger's first day, {first}")
    screeners = args.screeners.split(",")
    if args.out.exists():
        drop_partial_line(args.out)
    done = read_replay(args.out) if args.out.exists() else {}
    if screens(done.values()) - {replay_presets(screeners)}:
        raise LedgerError(f"{args.out} was replayed with other screeners than {args.screeners}")
    print(f"Replaying {args.market} {args.start} to {args.end} with {args.screeners}; {len(done)} dates already in {args.out}", flush=True)
    written = failed = 0
    with args.out.open("a", encoding="utf-8") as out:
        for session in replay_days(
            read_only_session_factory(),
            args.market,
            start=args.start,
            end=args.end,
            screeners=screeners,
            skip=set(done),
        ):
            outcome = (
                f"FAILED: {session.failure}"
                if session.day is None
                else f"{sum(len(match.symbols) for match in session.day.presets.values())} matches"
            )
            print(f"{session.as_of_date} scored={session.scored} errors={session.errors} {session.seconds:.1f}s {outcome}", flush=True)
            if session.day is None:
                failed += 1
                continue
            out.write(f"{canonical_line(session.day)}\n")
            out.flush()
            written += 1
    print(f"{args.market}: {written} sessions written, {failed} failed", flush=True)
    return 1 if failed else 0


def cmd_merge(args: argparse.Namespace) -> int:
    current = current_ledger(args.ledger_dir, args.market)
    first = min(current.days, default=None)
    replayed: dict[date, str] = {}
    for path in args.replay:
        for as_of, line in read_replay(path).items():
            if as_of in replayed:
                raise LedgerError(f"{as_of} is in more than one replay file")
            replayed[as_of] = line
    if len(screens(replayed.values())) > 1:
        raise LedgerError("the replay files hold different sets of screens")
    late = sorted(as_of for as_of in replayed if first is not None and as_of >= first)
    if late:
        raise LedgerError(f"replay dates from {late[0]} are not before the {args.market} ledger's first day, {first}")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / asset_name(args.market)
    # Every replay date precedes the first existing day, so this is date order.
    write_ledger(target, [*(replayed[as_of] for as_of in sorted(replayed)), *current.lines])
    days = load_ledger(target, args.market)
    print(f"{args.market}: {len(replayed)} replayed days ahead of {len(current.lines)} existing, {len(days)} in {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Append one replayed day per completed session to a JSONL file")
    run.add_argument("--market", required=True, type=str.upper, choices=MARKETS)
    run.add_argument("--start", required=True, type=date.fromisoformat)
    run.add_argument("--end", required=True, type=date.fromisoformat)
    run.add_argument("--screeners", required=True, choices=("minervini", "minervini,setup_engine"))
    run.add_argument("--ledger-dir", required=True, type=Path, help="Holds the downloaded current ledger")
    run.add_argument("--out", required=True, type=Path)
    run.set_defaults(run=cmd_run)

    merge = commands.add_parser("merge", help="Write the current ledger with replayed days ahead of it")
    merge.add_argument("--market", required=True, type=str.upper, choices=MARKETS)
    merge.add_argument("--ledger-dir", required=True, type=Path, help="Holds the downloaded current ledger")
    merge.add_argument("--replay", required=True, type=Path, nargs="+")
    merge.add_argument("--output", required=True, type=Path)
    merge.set_defaults(run=cmd_merge)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except LedgerError as exc:
        print(f"::error::{exc}", flush=True)
        return 1


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    sys.exit(main())

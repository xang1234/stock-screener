"""Immutable record of every session the static site published, one Release per market.

Past fundamentals, ratings and screen matches cannot be rebuilt later, and retained
artifacts expire. Each session is one asset that is never rewritten, so a crash or a
retry cannot damage history and the first publication of a session wins.

The Release of each market in FACTOR_MARKETS also holds the factor attribution's picks
list, which is derived: the market's committed seed of replayed picks, if it has one, then
each archived session's Minervini top 10. Every write fills each archived session the list
lacks, so a failed write heals on the next.

Stdlib only: the record-history job holds contents:write and installs nothing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime
from operator import itemgetter
from pathlib import Path
from typing import Any

from app.scripts.factor_markets import FACTOR_MARKETS
from app.scripts.scoreboard_ledger import (
    MARKETS,
    GhError,
    LedgerCorrupt,
    LedgerError,
    Origin,
    artifact_origin,
    check_publishable,
    default_branch_artifacts,
    download_artifact,
    format_timestamp,
    load_artifact_market,
    match_presets,
    parse_timestamp,
    release_asset_states,
    run_gh,
    site_markets,
    site_readers,
    upload_asset,
)

SCHEMA_VERSION = "market-history-v1"
INDEX_SCHEMA_VERSION = "market-history-index-v1"
INDEX_ASSET = "index.json"
RUNBOOK = "docs/runbooks/market-history.md"
_DEFINITION = re.compile(r"[0-9a-f]{16}")
# The docs' enum names uploaded and open, and a failed upload leaves starter, so
# anything but uploaded may be an empty file.
UPLOADED = "uploaded"
# What gh says when another run's --clobber deleted the index after this run listed
# it: before gh reads the Release, then after.
INDEX_GONE = ("no assets match the file pattern", "HTTP 404")
# stockscreen_mcp.data imports the MCP SDK, which this job cannot install.
HEAVY_FIELDS = frozenset({"price_sparkline_data", "rs_sparkline_data", "field_availability"})

PICKS_ASSET = "factor-picks-v1.jsonl.gz"
PICKS_DEFINITION = "minervini-top10-v1"
PICKS_PER_SESSION = 10
PICK_ORIGINS = ("replay", "archive")
# Holds factor_picks_seed_<m>.jsonl: the live replay's picks (backtest_replay_picks), frozen;
# the archive ranks every session after its last. A market without one has an empty seed.
PICKS_SEED_DIR = Path(__file__).resolve().parents[3] / "data"
# app.domain.universe.ingestion's, whose imports are not stdlib; a test keeps the two equal.
FUND_INDUSTRY_PREFIXES = ("Exchange Traded Fund", "Closed-End Fund")


def release_tag(market: str) -> str:
    return f"market-history-{market.lower()}-v1"


def session_asset(market: str, as_of_date: str) -> str:
    return f"{market.lower()}-{as_of_date}.json.gz"


def build_document(
    market: str,
    scan: dict[str, Any],
    rows: list[dict[str, Any]],
    evaluate_expression: Callable[..., bool],
) -> dict[str, Any]:
    """A session as the site published it, before publication is stamped on it."""
    screens = {preset["id"]: preset for preset in scan["preset_screens"]}
    columns = sorted({field for row in rows for field in row} - HEAVY_FIELDS | {"symbol"})
    return {
        "schema_version": SCHEMA_VERSION,
        "market": market,
        "as_of_date": scan["as_of_date"],
        "presets": {
            preset: {
                "name": screens[preset].get("name"),
                "definition": match.definition,
                "filter_expression": screens[preset]["filter_expression"],
                "symbols": list(match.symbols),
            }
            for preset, match in match_presets(scan, rows, evaluate_expression).items()
        },
        "columns": columns,
        "rows": [[row.get(column) for column in columns] for row in sorted(rows, key=itemgetter("symbol"))],
    }


def stamped(document: dict[str, Any], published_at: datetime, origin: Origin) -> dict[str, Any]:
    return {**document, "published_at": format_timestamp(published_at), "origin": origin.value}


def session_bytes(document: dict[str, Any]) -> bytes:
    text = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return gzip.compress(text.encode("utf-8"), mtime=0)


def check_document(document: dict[str, Any], market: str, published_at: datetime) -> None:
    """Refuse what the site cannot have published, since a session is never rewritten."""
    if market not in MARKETS:
        raise LedgerError(f"{market} is not a supported market")
    if document["schema_version"] != SCHEMA_VERSION:
        raise LedgerCorrupt(f"{market}.json is {document['schema_version']}, not {SCHEMA_VERSION}")
    if document["market"] != market:
        raise LedgerCorrupt(f"{market}.json holds {document['market']} rows")
    as_of_date = date.fromisoformat(document["as_of_date"])
    # fromisoformat also takes 20261106, which would name an asset the index cannot match.
    if as_of_date.isoformat() != document["as_of_date"]:
        raise LedgerCorrupt(f"{market}.json has as_of_date {document['as_of_date']}")
    if not document["rows"]:
        raise LedgerError(f"{market} {as_of_date} has zero rows")
    if not document["presets"]:
        raise LedgerError(f"{market} {as_of_date} has zero presets")
    columns, rows = document["columns"], document["rows"]
    if columns != sorted(set(columns)) or "symbol" not in columns or any(len(row) != len(columns) for row in rows):
        raise LedgerCorrupt(f"{market} {as_of_date} rows do not match its columns")
    symbols = [row[columns.index("symbol")] for row in rows]
    if symbols != sorted(set(symbols)):
        raise LedgerCorrupt(f"{market} {as_of_date} does not hold one row per symbol in symbol order")
    for preset, entry in document["presets"].items():
        matches = entry["symbols"]
        if (
            not _DEFINITION.fullmatch(entry["definition"])
            or not isinstance(entry["filter_expression"], dict)
            or matches != sorted(set(matches))
            or not set(symbols).issuperset(matches)
        ):
            raise LedgerCorrupt(f"{market} {as_of_date} preset {preset} is malformed")
    check_publishable(market, as_of_date, published_at)


def read_document(path: Path, published_at: datetime) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        check_document(document, path.stem, published_at)
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise LedgerCorrupt(f"{path.name}: {exc!r}") from exc
    return document


def session_dates(listing: dict[str, str], market: str) -> list[str]:
    pattern = re.compile(rf"{market.lower()}-(\d{{4}}-\d{{2}}-\d{{2}})\.json\.gz")
    return sorted(
        match[1] for name, state in listing.items() if state == UPLOADED and (match := pattern.fullmatch(name))
    )


def create_release(market: str) -> None:
    tag = release_tag(market)
    try:
        run_gh(
            "release",
            "create",
            tag,
            "--prerelease",
            "--latest=false",
            "--title",
            f"Market History {market}",
            "--notes",
            f"One immutable file per published session. See {RUNBOOK}.",
        )
    except GhError:
        # Another writer can create it between the listing and this call.
        if release_asset_states(tag) is None:
            raise


def stuck_asset(market: str, name: str, state: str) -> str:
    return (
        f"{market} {name} is {state}: an upload is running or died part way. If none is running, "
        f"gh release delete-asset {release_tag(market)} {name} --yes; see {RUNBOOK}"
    )


KEPT = "kept, another run uploaded it first"


def upload_session(path: Path, tag: str) -> str:
    try:
        upload_asset(path, tag, clobber=False)
    except GhError:
        # gh refuses a name that exists, which is how a concurrent backfill shows up here.
        if (release_asset_states(tag) or {}).get(path.name) != UPLOADED:
            raise
        return KEPT
    return "uploaded"


def upload_index(path: Path, tag: str) -> str:
    upload_asset(path, tag)
    return "uploaded"


def publish(path: Path, market: str, dry_run: Path | None, upload: Callable[[Path, str], str]) -> str:
    """Upload ``path``, or copy it under ``dry_run``; returns what happened, for the log."""
    if dry_run is None:
        return upload(path, release_tag(market))
    # Every market has an index.json, so one flat directory would overwrite them.
    directory = dry_run / market.lower()
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, directory)
    return f"written to {directory / path.name}, the Release is unchanged"


def index_bytes(market: str, sessions: list[str]) -> bytes:
    index = {"schema_version": INDEX_SCHEMA_VERSION, "market": market, "sessions": sessions}
    return json.dumps(index, separators=(",", ":")).encode("utf-8")


def published_index(market: str, directory: Path) -> bytes | None:
    """The index the Release holds, or None when it went missing after the listing."""
    try:
        run_gh("release", "download", release_tag(market), "--pattern", INDEX_ASSET, "--dir", str(directory))
    except GhError as exc:
        if not any(words in str(exc) for words in INDEX_GONE):
            raise
        return None
    return (directory / INDEX_ASSET).read_bytes()


def heal_index(market: str, listing: dict[str, str], dry_run: Path | None) -> None:
    # The index and the picks list are rewritten whatever their state, so only sessions need a person.
    for name, state in sorted(listing.items()):
        if state != UPLOADED and name not in (INDEX_ASSET, PICKS_ASSET):
            print(f"::warning::{stuck_asset(market, name, state)}", flush=True)
    sessions = session_dates(listing, market)
    wanted = index_bytes(market, sessions)
    with tempfile.TemporaryDirectory() as tmp:
        if listing.get(INDEX_ASSET) == UPLOADED and published_index(market, Path(tmp)) == wanted:
            return
        path = Path(tmp) / INDEX_ASSET
        path.write_bytes(wanted)
        outcome = publish(path, market, dry_run, upload_index)
    print(f"{market}: index of {len(sessions)} sessions {outcome}", flush=True)


def archive(market: str, documents: Iterable[dict[str, Any]], dry_run: Path | None) -> set[str]:
    """Add each session the Release lacks, then make the index match the listing. Returns
    the sessions this run wrote, which leaves out one another run uploaded first."""
    tag = release_tag(market)
    written: set[str] = set()
    listing = release_asset_states(tag)
    if listing is None:
        listing = {}
        if dry_run is None:
            create_release(market)
    for document in documents:
        as_of_date = document["as_of_date"]
        name = session_asset(market, as_of_date)
        state = listing.get(name)
        if state == UPLOADED:
            print(f"{market}: {as_of_date} is already archived, nothing to upload", flush=True)
            continue
        if state is not None:
            # ponytail: a person deletes it, so no job here ever holds a delete call on
            # history. Add an age-based delete if these turn up more than rarely.
            raise LedgerError(stuck_asset(market, name, state))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(session_bytes(document))
            outcome = publish(path, market, dry_run, upload_session)
        if outcome != KEPT:
            written.add(as_of_date)
        listing[name] = UPLOADED
        print(f"{market}: {as_of_date} ({document['origin']}) {outcome}", flush=True)
    if dry_run is not None:
        heal_index(market, listing, dry_run)
        return written
    # Listed again because a backfill runs for minutes and other runs or a person can
    # change the Release meanwhile. Only the fresh listing counts, so the index can miss
    # a session until the next run but never names one that is gone.
    fresh = release_asset_states(tag)
    if fresh is None:
        raise LedgerError(f"Release {tag} disappeared during the run; see {RUNBOOK}")
    heal_index(market, fresh, dry_run)
    return written


def ranked_picks(document: dict[str, Any]) -> list[str]:
    """The session's Minervini top 10 as the replay ranks it: template passers that are not
    funds, by score, ties by symbol."""
    columns = document["columns"]
    symbol, passes, score, industry = (
        columns.index(name) for name in ("symbol", "passes_template", "minervini_score", "gics_industry")
    )
    eligible = [
        row
        for row in document["rows"]
        if row[passes] is True
        and row[score] is not None
        and not (row[industry] or "").startswith(FUND_INDUSTRY_PREFIXES)
    ]
    eligible.sort(key=lambda row: (-row[score], row[symbol]))
    return [row[symbol] for row in eligible[:PICKS_PER_SESSION]]


def picks_line(record: dict[str, Any]) -> str:
    return json.dumps(
        {key: record[key] for key in ("as_of_date", "definition", "origin", "symbols")}, separators=(",", ":")
    )


def parse_picks(text: str) -> dict[str, dict[str, Any]]:
    """Each session's picks by as_of_date; refuses any line picks_line would not have written."""
    picks: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        try:
            record = json.loads(line)
            valid = (
                picks_line(record) == line
                and date.fromisoformat(record["as_of_date"]).isoformat() == record["as_of_date"]
                and record["definition"] == PICKS_DEFINITION
                and record["origin"] in PICK_ORIGINS
                and isinstance(record["symbols"], list)
                and len(record["symbols"]) <= PICKS_PER_SESSION
                and all(isinstance(symbol, str) for symbol in record["symbols"])
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise LedgerCorrupt(f"bad factor picks line: {exc!r}") from exc
        if not valid or record["as_of_date"] in picks:
            raise LedgerCorrupt(f"factor picks line is not canonical or repeats its date: {line[:120]}")
        picks[record["as_of_date"]] = record
    return picks


def read_picks(data: bytes) -> dict[str, dict[str, Any]]:
    """The picks a factor-picks-v1.jsonl.gz holds. gzip reads zero bytes as an empty list, so
    a list that is empty or does not end in a newline is refused as cut short."""
    try:
        text = gzip.decompress(data).decode("utf-8")
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as exc:
        raise LedgerCorrupt(f"{PICKS_ASSET} does not decompress: {exc!r}") from exc
    if not text.endswith("\n"):
        raise LedgerCorrupt(f"{PICKS_ASSET} is empty or cut short")
    return parse_picks(text)


def read_seed(market: str) -> dict[str, dict[str, Any]]:
    try:
        text = (PICKS_SEED_DIR / f"factor_picks_seed_{market.lower()}.jsonl").read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    return parse_picks(text)


def picks_bytes(picks: dict[str, dict[str, Any]]) -> bytes:
    text = "".join(f"{picks_line(picks[as_of_date])}\n" for as_of_date in sorted(picks))
    return gzip.compress(text.encode("utf-8"), mtime=0)


def published_picks(tag: str, listing: dict[str, str], directory: Path) -> bytes | None:
    """The bytes of the Release's picks list. None when it has none, also when another run's
    --clobber deleted it after the listing; b"" when it is not uploaded, since it may be empty."""
    state = listing.get(PICKS_ASSET)
    if state is None:
        return None
    if state != UPLOADED:
        return b""
    try:
        run_gh("release", "download", tag, "--pattern", PICKS_ASSET, "--dir", str(directory))
    except GhError as exc:
        if not any(words in str(exc) for words in INDEX_GONE):
            raise
        return None
    return (directory / PICKS_ASSET).read_bytes()


def archived_document(market: str, as_of_date: str, directory: Path) -> dict[str, Any]:
    tag, name = release_tag(market), session_asset(market, as_of_date)
    run_gh("release", "download", tag, "--pattern", name, "--dir", str(directory))
    return json.loads(gzip.decompress((directory / name).read_bytes()))


def sync_picks(
    market: str, dry_run: Path | None, *, rebuild: bool = False, recorded: dict[str, Any] | None = None
) -> int:
    """Give ``market``'s picks list a line for each archived session after the seed that it lacks;
    returns how many could not be ranked. ``rebuild`` starts from the seed alone, and
    ``recorded`` is the session this run archived, which a dry run's listing lacks.

    The same seed and archive always give the same bytes, and a list that already holds them
    is not uploaded again. A session that fails keeps its published line, or is left out for
    the next write to try again; ``rebuild`` uploads nothing rather than leave one out.
    """
    tag = release_tag(market)
    listing = release_asset_states(tag) or {}
    seed = read_seed(market)
    seed_through = max(seed, default="")
    on_hand = {recorded["as_of_date"]: recorded} if recorded else {}
    failed = 0
    unranked: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        held = published_picks(tag, listing, work)
        try:
            published = None if held is None else read_picks(held)
        except LedgerCorrupt as exc:
            print(f"::warning::{PICKS_ASSET} is damaged and is rebuilt: {exc}", flush=True)
            published = None
        # The seed wins on its own dates, so a damaged list cannot change a replayed one.
        picks = {**({} if rebuild else published or {}), **seed}
        for as_of_date in sorted(set(session_dates(listing, market)) | set(on_hand)):
            if as_of_date <= seed_through or as_of_date in picks:
                continue
            try:
                document = on_hand.get(as_of_date) or archived_document(market, as_of_date, work)
                # ponytail: a market with no seed downloads its pre-Stage-fix sessions again on
                # every write to learn their origin, a fixed 8-9 of about 1 MiB for JP and HK. A
                # seed past 2026-10-21 ends it; a list of skipped dates if more turn up.
                if document["origin"] == Origin.ARTIFACT_PRE_STAGE_FIX.value:
                    print(f"{market}: {as_of_date} predates the Stage fix and has no factor picks", flush=True)
                    continue
                symbols = ranked_picks(document)
            except (GhError, OSError, EOFError, zlib.error, KeyError, TypeError, ValueError) as exc:
                print(f"::warning::{market} {as_of_date} factor picks not ranked: {exc!r}", flush=True)
                failed += 1
                # A rebuild keeps the published line, and uploads nothing if there is none.
                if as_of_date in (published or {}):
                    picks[as_of_date] = published[as_of_date]
                elif rebuild:
                    unranked.append(as_of_date)
                continue
            picks[as_of_date] = {
                "as_of_date": as_of_date,
                "definition": PICKS_DEFINITION,
                "origin": "archive",
                "symbols": symbols,
            }
        if unranked:
            print(
                f"::error::{market} factor picks not uploaded: --rebuild could not rank {', '.join(unranked)}, "
                "which the published list lacks",
                flush=True,
            )
            return failed
        wanted = picks_bytes(picks)
        # Readers add the seed themselves, so a first list that only repeats it is not written,
        # and they refuse an empty one, which a market with no seed and no ranked session has.
        if not picks or wanted == held or (held is None and picks == seed):
            print(f"{market}: factor picks hold every archived session, nothing to upload", flush=True)
            return failed
        path = work / PICKS_ASSET
        path.write_bytes(wanted)
        outcome = publish(path, market, dry_run, upload_index)
    print(f"{market}: factor picks of {len(picks)} sessions through {max(picks)} {outcome}", flush=True)
    return failed


def record_picks(market: str, document: dict[str, Any] | None, dry_run: Path | None) -> None:
    """Add the archive's sessions to ``market``'s picks list, ranking ``document`` when this run
    archived it. A failure is reported but never fails the record, since the next write fills the gap."""
    try:
        sync_picks(market, dry_run, recorded=document)
    except (LedgerError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"::warning::{market} factor picks not updated: {exc}; the next record fills them", flush=True)


def cmd_extract(args: argparse.Namespace) -> int:
    load_market, evaluate_expression = site_readers()
    data_root, markets = site_markets(args.site_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    failed = False
    for market, entry in markets.items():
        try:
            data = load_market(data_root, entry)
            document = build_document(market, data["scan"], data["rows"], evaluate_expression)
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            print(f"::warning::{market} session not extracted: {exc!r}", flush=True)
            (args.output / f"{market}.failed").write_text(repr(exc), encoding="utf-8")
            failed = True
            continue
        (args.output / f"{market}.json").write_text(json.dumps(document), encoding="utf-8")
        print(
            f"{market}: {document['as_of_date']}, {len(document['rows'])} rows, "
            f"{len(document['columns'])} columns, {len(document['presets'])} presets"
        )
    return 1 if failed else 0


def cmd_record(args: argparse.Namespace) -> int:
    paths = sorted(args.days_dir.glob("*.json"))
    markers = sorted(args.days_dir.glob("*.failed"))
    if not paths and not markers:
        print(f"::error::No extracted sessions in {args.days_dir}.", flush=True)
        return 1
    failed = bool(markers)
    for path in paths:
        try:
            document = stamped(read_document(path, args.published_at), args.published_at, Origin.LIVE)
            written = archive(path.stem, [document], args.dry_run)
        except LedgerError as exc:
            print(f"::error::{path.stem}: {exc}", flush=True)
            failed = True
            continue
        if path.stem in FACTOR_MARKETS:
            # The first publication wins, so a session archived before is ranked from the archive.
            record_picks(path.stem, document if written else None, args.dry_run)
    for marker in markers:
        print(f"::error::{marker.stem}: session was not extracted: {marker.read_text(encoding='utf-8')}", flush=True)
    return 1 if failed else 0


def artifact_documents(market: str, artifacts: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Each usable artifact's session in the order given, lazily, so memory holds one at a time."""
    load_market, evaluate_expression = site_readers()
    usable = 0
    for artifact in artifacts:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "artifact.zip"
            # Outside the try: skipping on a transient failure would let a later,
            # different artifact take this date for good.
            download_artifact(artifact["id"], zip_path)
            try:
                data = load_artifact_market(zip_path, market, Path(tmp), load_market)
                created_at = parse_timestamp(artifact["created_at"])
                document = build_document(market, data["scan"], data["rows"], evaluate_expression)
                check_document(document, market, created_at)
            except (zipfile.BadZipFile, zlib.error, OSError, KeyError, TypeError, ValueError, AttributeError, LedgerError) as exc:
                print(f"::warning::Skipping artifact {artifact['id']}: {exc!r}", flush=True)
                continue
        usable += 1
        yield stamped(document, created_at, artifact_origin(created_at))
    if not usable:
        raise LedgerError(f"None of {len(artifacts)} retained {market} artifacts is usable")


def cmd_backfill(args: argparse.Namespace) -> int:
    artifacts = default_branch_artifacts(args.market)
    archive(args.market, artifact_documents(args.market, artifacts), args.dry_run)
    return 0


def cmd_factor_picks(args: argparse.Namespace) -> int:
    return 1 if sync_picks(args.market, args.dry_run, rebuild=args.rebuild) else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="Write what a built site publishes, one file per market")
    extract.add_argument("--site-dir", required=True, type=Path)
    extract.add_argument("--output", required=True, type=Path)
    extract.set_defaults(run=cmd_extract)

    dry_run = {"type": Path, "metavar": "DIR", "help": "Write the files to DIR/<m>/ instead of changing the Release"}
    record = commands.add_parser("record", help="Archive extracted sessions the Release lacks")
    record.add_argument("--days-dir", required=True, type=Path)
    record.add_argument(
        "--published-at", required=True, type=parse_timestamp, help="When the deploy finished, as YYYY-MM-DDTHH:MM:SSZ"
    )
    record.add_argument("--dry-run", **dry_run)
    record.set_defaults(run=cmd_record)

    backfill = commands.add_parser("backfill", help="Archive sessions the Release lacks from retained artifacts")
    backfill.add_argument("--market", required=True, choices=MARKETS)
    backfill.add_argument("--dry-run", **dry_run)
    backfill.set_defaults(run=cmd_backfill)

    picks = commands.add_parser(
        "factor-picks", help=f"Add each archived session after the seed that the market's {PICKS_ASSET} lacks"
    )
    picks.add_argument("--market", required=True, choices=sorted(FACTOR_MARKETS))
    picks.add_argument("--rebuild", action="store_true", help="Start from the seed, not the published list")
    picks.add_argument("--dry-run", **dry_run)
    picks.set_defaults(run=cmd_factor_picks)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except LedgerError as exc:
        print(f"::error::{exc}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

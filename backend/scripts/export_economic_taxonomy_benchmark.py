"""Export the Economic Taxonomy benchmark from a clone of the live database.

Takes a read-only pg_dump of the live stack's database, restores it into a
throwaway postgres:16-alpine container on 127.0.0.1, moves the clone's
processing head back to the benchmark anchor, and runs each benchmark
scenario on its own CREATE DATABASE ... TEMPLATE copy of that clone. Provider
responses come from a cassette, replayed by default. --record replays the
cassette's hits, calls the configured provider (paid) on each miss, and
rewrites the cassette with only the entries the run used. Delete the cassette
to record every call afresh. Cases tagged "producer": "migration" run their
reviewed decisions through the migration and Social services instead, each on
its own copy too, and call no provider.

Writes benchmark-actual.json and benchmark-evidence-map.json to --out-dir.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

FIXTURES = BACKEND_ROOT / "tests/fixtures/economic_taxonomy"
LIVE_PROJECT = "stockscreenclaude"
CLONE_IMAGE = "postgres:16-alpine"
CLONE_DATABASE = "clone"
# Market data the processor never reads. Their tables, and every foreign key,
# are still restored, just empty. stock_universe, feature_runs and
# social_signal_runs keep their rows because kept tables reference them.
EXCLUDED_TABLE_DATA = (
    "stock_prices",
    "stock_feature_daily",
    "stock_fundamentals",
    "stock_technicals",
    "stock_rs_*",
    "feature_run_universe_symbols",
    "market_*",
    "scan_results",
    "ibd_*",
    "cot_*",
    "options_*",
    "social_signal_snapshots",
    "social_run_work",
    "provider_snapshot_rows",
    "ui_view_snapshot*",
    "task_execution_history",
    "theme_embeddings",
    "institutional_ownership_history",
)
# A killed client leaves pg_dump running inside the live container; this bounds it.
DUMP_TIMEOUT_SECONDS = 3 * 60 * 60
READY_TIMEOUT_SECONDS = 120


def dump_command(project: str = LIVE_PROJECT) -> list[str]:
    """Read-only pg_dump inside the live postgres container, credentials from its env."""

    excludes = " ".join(
        shlex.quote(f"--exclude-table-data={table}") for table in EXCLUDED_TABLE_DATA
    )
    script = (
        f"exec timeout {DUMP_TIMEOUT_SECONDS} "
        f'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc {excludes}'
    )
    return [
        "docker",
        "compose",
        "-p",
        project,
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        script,
    ]


def dump_live(path: Path, project: str = LIVE_PROJECT) -> None:
    partial = path.with_suffix(path.suffix + ".partial")
    partial.unlink(missing_ok=True)
    # Owner-only: the dump holds app_settings, chat messages and watchlists.
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            subprocess.run(dump_command(project), stdout=out, check=True)
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _docker(*args: str, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], check=True, **kwargs)


def wait_until_ready(name: str, timeout: float = READY_TIMEOUT_SECONDS) -> None:
    """Wait for the clone container's PostgreSQL to accept TCP connections."""

    deadline = time.monotonic() + timeout
    # initdb's temporary server listens on the socket only; TCP means the real one.
    while subprocess.run(
        [
            "docker",
            "exec",
            name,
            "pg_isready",
            "-q",
            "-h",
            "127.0.0.1",
            "-U",
            "postgres",
        ],
        check=False,
    ).returncode:
        running = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if running != "true":
            raise RuntimeError(
                f"clone container {name} exited before PostgreSQL was ready"
            )
        if time.monotonic() > deadline:
            raise RuntimeError(f"clone PostgreSQL not ready after {timeout:.0f}s")
        time.sleep(1)


@contextmanager
def clone_server(dump: Path, *, port: int, keep: bool = False):
    """A throwaway, loopback-only PostgreSQL holding the restored dump.

    Trust auth needs no password, and the port binds 127.0.0.1 only.
    Yields the server URL without a database name.
    """

    name = f"economic-benchmark-clone-{port}"
    _docker(
        "run",
        "-d",
        "--rm",
        "--name",
        name,
        "-e",
        "POSTGRES_HOST_AUTH_METHOD=trust",
        "-p",
        f"127.0.0.1:{port}:5432",
        CLONE_IMAGE,
        stdout=subprocess.DEVNULL,
    )
    try:
        wait_until_ready(name)
        try:
            _docker("cp", str(dump), f"{name}:/tmp/live.dump")
            _docker("exec", name, "createdb", "-U", "postgres", CLONE_DATABASE)
            _docker(
                "exec",
                name,
                "pg_restore",
                "-U",
                "postgres",
                "-d",
                CLONE_DATABASE,
                "--no-owner",
                "--no-acl",
                "--exit-on-error",
                "-j",
                "4",
                "/tmp/live.dump",
            )
        finally:
            # A kept or failed clone must not hold a copy of the live dump.
            subprocess.run(
                ["docker", "exec", name, "rm", "-f", "/tmp/live.dump"], check=False
            )
        yield f"postgresql://postgres@127.0.0.1:{port}"
    finally:
        if not keep:
            subprocess.run(
                ["docker", "stop", name], stdout=subprocess.DEVNULL, check=False
            )


def _sha256(path: Path) -> str | None:
    return sha256(path.read_bytes()).hexdigest() if path.exists() else None


def export_payloads(names, results, *, taxonomy_hash: str, inputs: dict):
    """Build benchmark-actual.json and benchmark-evidence-map.json.

    ``results`` maps a case name to its CaseRun or MigrationCaseRun, or to
    the error that stopped it. A name with no result had no scenario. Only
    cases that ran are exported, so the evaluator fails the rest as missing;
    the evidence map records every name with its status.
    """

    from app.services.economic_taxonomy_benchmark_export import (
        CaseRun,
        benchmark_actual,
    )
    from app.services.economic_taxonomy_migration_benchmark import MigrationCaseRun

    outcomes, cases = {}, {}
    for name in names:
        result = results.get(name)
        # A migration case builds its own draft taxonomy and never reads the
        # anchor, so it has no anchor hash to check.
        if isinstance(result, CaseRun) and result.taxonomy_hash != taxonomy_hash:
            result = f"ran on anchor {result.taxonomy_hash}, not {taxonomy_hash}"
        if isinstance(result, (CaseRun, MigrationCaseRun)):
            outcomes[name], cases[name] = (
                result.outcome,
                {"status": "ran", **result.evidence},
            )
        elif result is None:
            cases[name] = {"status": "no_scenario"}
        else:
            cases[name] = {"status": "failed", "error": result}
    actual = {**benchmark_actual(taxonomy_hash, outcomes), **inputs}
    evidence_map = {
        "taxonomy_hash": taxonomy_hash,
        **inputs,
        "failed": sorted(n for n, case in cases.items() if case["status"] == "failed"),
        "no_scenario": sorted(
            n for n, case in cases.items() if case["status"] == "no_scenario"
        ),
        "cases": cases,
    }
    return actual, evidence_map


def _sessions(url: str):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(url)
    return engine, sessionmaker(autocommit=False, autoflush=False, bind=engine)


@contextmanager
def case_database(server: str, name: str):
    """A CREATE DATABASE ... TEMPLATE copy of the prepared clone, dropped afterwards."""

    from sqlalchemy import create_engine

    admin = create_engine(f"{server}/postgres", isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.exec_driver_sql(
            f'CREATE DATABASE "{name}" TEMPLATE "{CLONE_DATABASE}"'
        )
    engine, session_factory = _sessions(f"{server}/{name}")
    try:
        yield session_factory
    finally:
        engine.dispose()
        with admin.connect() as connection:
            # FORCE: a connection a failed case leaked must not stop the run.
            connection.exec_driver_sql(f'DROP DATABASE "{name}" WITH (FORCE)')
        admin.dispose()


def _recorder(session_factory):
    from app.services.economic_taxonomy_benchmark_export import recording_provider
    from app.services.economic_taxonomy_llm_provider import (
        build_economic_taxonomy_provider,
    )

    model = recording_provider("extract")["model"]
    provider, reservations = build_economic_taxonomy_provider(session_factory)
    if provider is None or provider.model != model:
        raise SystemExit(f"--record needs {model}, the configured provider")
    return provider, reservations


def _run_cases(server, names, scenarios, entries, *, record_to: Path | None):
    """Run each named scenario on its own copy of the clone.

    With ``record_to``, the cassette is written after every case, so a later
    crash keeps the paid responses already recorded.
    """

    from app.services.economic_taxonomy_benchmark_export import (
        CassetteMiss,
        CassetteProvider,
        run_case,
    )

    results = {}
    used: dict[str, dict] = {}  # entries some case of this run served
    for index, name in enumerate(names):
        if name not in scenarios:
            continue
        with case_database(server, f"case_{index:02d}") as session_factory:
            live, reservations = (
                _recorder(session_factory) if record_to else (None, None)
            )
            provider = CassetteProvider(entries, record_with=live)
            try:
                results[name] = run_case(
                    session_factory,
                    scenarios[name],
                    provider=provider,
                    reservations=reservations,
                )
            # A replay miss or a step that does not settle fails this case only.
            except CassetteMiss as exc:
                results[name] = f"{type(exc).__name__}: {exc}"
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                results[name] = f"{type(exc).__name__}: {exc}"
            if record_to:
                # Later cases replay what this one recorded; the file keeps
                # only entries this run served, so stale answers drop out.
                entries = provider.entries
                for entry in provider.used_entries():
                    used.setdefault(json.dumps(entry, sort_keys=True), entry)
                record_to.write_text(
                    json.dumps({"entries": list(used.values())}, indent=2) + "\n"
                )
        print(
            f"{name}: {'ran' if not isinstance(results[name], str) else results[name]}"
        )
    return results


def _run_migration_cases(server, names, scenarios):
    """Run each migration case on its own copy of the clone; no provider is called."""

    from app.services.economic_taxonomy_migration_benchmark import run_migration_case

    results = {}
    for index, name in enumerate(names):
        if name not in scenarios:
            continue
        with case_database(server, f"case_{index:02d}") as session_factory:
            try:
                results[name] = run_migration_case(session_factory, scenarios[name])
            # A refused decision or a driver error fails this case only.
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                results[name] = f"{type(exc).__name__}: {exc}"
        print(
            f"{name}: {'ran' if not isinstance(results[name], str) else results[name]}"
        )
    return results


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--cassette", type=Path, default=FIXTURES / "benchmark_cassette.json"
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Call the configured provider for every request (paid) and write --cassette.",
    )
    parser.add_argument(
        "--dump",
        type=Path,
        help="Restore this dump, taking it first if the file is missing. "
        "Without it, a fresh dump goes to a temporary file.",
    )
    parser.add_argument("--port", type=int, default=55439)
    parser.add_argument("--keep-clone", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    fixtures = json.loads((FIXTURES / "contract_cases.json").read_text())
    names = [case["name"] for case in fixtures["benchmark_cases"]]
    scenarios_path = FIXTURES / "benchmark_scenarios.json"
    migration_path = FIXTURES / "migration_benchmark_scenarios.json"
    entries = (
        json.loads(args.cassette.read_text())["entries"]
        if args.cassette.exists()
        else []
    )
    with ExitStack() as stack:
        dump = (
            args.dump or Path(stack.enter_context(TemporaryDirectory())) / "live.dump"
        )
        if not dump.exists():
            dump_live(dump)
        server = stack.enter_context(
            clone_server(dump, port=args.port, keep=args.keep_clone)
        )
        # Any use of the global session reaches no database instead of a real one.
        os.environ["DATABASE_URL"] = f"{server}/no_global_session"
        from app.services.economic_taxonomy_benchmark_export import (
            load_scenarios,
            point_head_at_anchor,
        )
        from app.services.economic_taxonomy_migration_benchmark import (
            load_migration_scenarios,
        )

        # Parsed before any case runs, so a bad file can't discard a finished run.
        migration_scenarios = load_migration_scenarios(migration_path)
        engine, session_factory = _sessions(f"{server}/{CLONE_DATABASE}")
        taxonomy_hash = point_head_at_anchor(session_factory)
        engine.dispose()  # TEMPLATE copies need the clone free of connections
        print(f"anchor semantic hash {taxonomy_hash}")
        results = _run_cases(
            server,
            names,
            load_scenarios(scenarios_path),
            entries,
            record_to=args.cassette if args.record else None,
        )
        # One benchmark-actual.json, so the gate still requires every case.
        results |= _run_migration_cases(server, names, migration_scenarios)
    actual, evidence_map = export_payloads(
        names,
        results,
        taxonomy_hash=taxonomy_hash,
        inputs={
            "fixture_version": fixtures["benchmark_schema_version"],
            "scenarios_sha256": _sha256(scenarios_path),
            "migration_scenarios_sha256": _sha256(migration_path),
            "cassette_sha256": _sha256(args.cassette),
        },
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for file_name, payload in (
        ("benchmark-actual.json", actual),
        ("benchmark-evidence-map.json", evidence_map),
    ):
        (args.out_dir / file_name).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
    print(f"no scenario: {', '.join(evidence_map['no_scenario'])}")
    return 1 if evidence_map["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

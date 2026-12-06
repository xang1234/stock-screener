"""PostgreSQL connection budget: each process's pool, and the Compose stack's sum."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

from app.config import Settings

BACKEND = Path(__file__).resolve().parents[2]
COMPOSE = yaml.safe_load((BACKEND.parent / "docker-compose.yml").read_text(encoding="utf-8"))


def test_postgres_engine_bounds_and_recycles_its_connection_pool(tmp_path):
    """The engine the app builds for PostgreSQL, from the default settings.

    Built in a child process (this one runs the SQLite harness) whose working
    directory has no ``.env``.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("DB_") and key != "STOCKSCANNER_TEST_ALLOW_SQLITE"
    }
    env["DATABASE_URL"] = "postgresql://user:pass@localhost/stockscanner"
    env["PYTHONPATH"] = str(BACKEND)
    probe = (
        "from app.database import engine; pool = engine.pool; "
        "print(pool.size(), pool._max_overflow, pool._recycle, pool._pre_ping)"
    )

    out = subprocess.run(
        [sys.executable, "-c", probe], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=True,
    ).stdout.split()

    assert out == ["5", "5", "1800", "True"]


def _compose_default(value) -> str:
    """``${VAR:-5}`` as Compose resolves it with VAR unset."""
    return re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", str(value))


def _pool_cap(service: dict) -> int:
    env = service.get("environment", {})
    fields = Settings.model_fields
    size = env.get("DB_POOL_SIZE", fields["db_pool_size"].default)
    overflow = env.get("DB_MAX_OVERFLOW", fields["db_max_overflow"].default)
    return int(_compose_default(size)) + int(_compose_default(overflow))


def test_compose_stack_stays_well_under_postgres_max_connections():
    """Every process that runs requests or tasks, at its full pool."""
    peak = {}
    for name, service in COMPOSE["services"].items():
        command = _compose_default(service.get("command", ""))
        if name == "backend":
            processes = int(_compose_default(service["environment"]["WEB_CONCURRENCY"]))
        elif " worker " in command:
            processes = int(re.search(r"--concurrency=(\d+)", command).group(1))
        elif " beat " in command:
            processes = 1
        else:
            continue
        peak[name] = processes * _pool_cap(service)

    # PostgreSQL's default max_connections is 100, three of them reserved for
    # superusers; the rest leaves room for psql, pg_dump and overlay workers.
    assert sum(peak.values()) <= 80, peak

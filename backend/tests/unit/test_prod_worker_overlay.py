"""Production overlay contract for the Celery worker tier.

The prod overlay once listed only the US/HK/JP/TW market workers, so the other
markets ran with no CPU or memory limit (and the daily snapshot sized its
process pool from every host core). These tests pin that every worker the
base file defines gets limits and a health check that reads its own heartbeat.
"""

from __future__ import annotations

import importlib.util
import re
import socket
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
BASE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
PROD = yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text(encoding="utf-8"))
PROBE = ROOT / "backend" / "scripts" / "worker_healthcheck.py"

# Workers whose daily pipeline stages are CPU-bound. A cap below one core
# throttles a single-threaded Python process to a fraction of its speed.
PIPELINE_WORKER = re.compile(r"celery-(marketjobs|datafetch)$")


def _celery_workers() -> dict[str, dict]:
    return {
        name: service
        for name, service in BASE["services"].items()
        if name.startswith("celery-") and "worker" in str(service.get("command", ""))
    }


def _node_name(command: str) -> str:
    match = re.search(r"-n\s+([\w-]+)@%h", command)
    assert match, f"no -n <node>@%h in worker command: {command!r}"
    return match.group(1)


def test_every_base_worker_has_prod_limits():
    # Missing names mean the filter stopped matching.
    assert {
        "celery-general",
        "celery-datafetch",
        "celery-marketjobs",
        "celery-userscans",
    } <= set(_celery_workers())
    missing = [name for name in _celery_workers() if name not in PROD["services"]]
    assert not missing, f"workers without a docker-compose.prod.yml entry: {missing}"
    for name in _celery_workers():
        limits = PROD["services"][name]["deploy"]["resources"]["limits"]
        assert limits.get("cpus") and limits.get("memory"), name


def test_prod_healthcheck_reads_the_workers_own_heartbeat():
    expected_test = [
        "CMD-SHELL",
        "if [ -f /app/scripts/worker_healthcheck.py ]; then exec python /app/scripts/worker_healthcheck.py; else exec celery -A app.celery_app inspect ping -d $$WORKER_NODE_NAME@$$HOSTNAME; fi",
    ]
    assert PROD["x-worker-healthcheck"]["test"] == expected_test
    for name, service in _celery_workers().items():
        prod = PROD["services"][name]
        assert prod["healthcheck"] == PROD["x-worker-healthcheck"], name
        assert prod["environment"]["WORKER_NODE_NAME"] == _node_name(service["command"]), name


def test_exposure_worker_reads_its_own_heartbeat():
    exposure = yaml.safe_load((ROOT / "docker-compose.exposure.yml").read_text(encoding="utf-8"))
    worker = exposure["services"]["celery-exposure-research"]
    assert worker["healthcheck"]["test"] == PROD["x-worker-healthcheck"]["test"]
    assert worker["environment"]["WORKER_NODE_NAME"] == _node_name(" ".join(worker["command"]))


class _Redis:
    """The two hash calls the heartbeat writer and the probe make."""

    def __init__(self):
        self.hashes: dict[str, dict[bytes, bytes]] = {}

    def hset(self, key, mapping):
        self.hashes.setdefault(key, {}).update({k.encode(): v.encode() for k, v in mapping.items()})

    def hget(self, key, field):
        return self.hashes.get(key, {}).get(field.encode())


def test_probe_reads_the_heartbeat_the_worker_writes(monkeypatch, capsys):
    from app.services import operations_job_service

    store = _Redis()
    monkeypatch.setattr(operations_job_service, "get_coordination_redis_client", lambda: store)
    spec = importlib.util.spec_from_file_location("worker_healthcheck", PROBE)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    monkeypatch.setattr(probe, "Redis", lambda **_: store)
    monkeypatch.setenv("WORKER_NODE_NAME", "general")

    def beat(age_seconds: int) -> None:
        written_at = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
        monkeypatch.setattr(operations_job_service, "_utcnow", lambda: written_at)
        stopped = threading.Event()
        stopped.set()
        operations_job_service.run_worker_queue_heartbeat(f"general@{socket.gethostname()}", ["celery"], stopped)

    assert probe.main() == 1
    beat(0)
    assert probe.main() == 0
    beat(probe.MAX_AGE_SECONDS + 1)
    assert probe.main() == 1

    # A corrupt entry or an unreachable Redis fails the probe with a message, not a traceback.
    store.hashes[probe.WORKER_QUEUES_KEY][f"general@{socket.gethostname()}".encode()] = b"not json"
    assert probe.main() == 1

    def unreachable(*_):
        raise probe.RedisError("connection refused")

    store.hget = unreachable
    assert probe.main() == 1
    assert "connection refused" in capsys.readouterr().err


def test_probe_reads_the_broker_redis_even_with_a_cache_redis(monkeypatch):
    """The roster lives on the persistent broker Redis (get_coordination_redis_client),
    so worker health never depends on the evicting, non-persistent cache Redis."""
    spec = importlib.util.spec_from_file_location("worker_healthcheck", PROBE)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    connected = []

    def redis(**kwargs):
        connected.append((kwargs["host"], kwargs["port"], kwargs["db"]))
        return _Redis()

    monkeypatch.setattr(probe, "Redis", redis)
    monkeypatch.setenv("WORKER_NODE_NAME", "general")
    monkeypatch.setenv("REDIS_HOST", "redis")
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.delenv("CACHE_REDIS_DB", raising=False)
    monkeypatch.delenv("REDIS_CACHE_HOST", raising=False)
    monkeypatch.delenv("REDIS_CACHE_PORT", raising=False)
    probe.main()
    monkeypatch.setenv("REDIS_CACHE_HOST", "redis-cache")
    monkeypatch.setenv("REDIS_CACHE_PORT", "6380")
    probe.main()

    assert connected == [("redis", 6379, 2), ("redis", 6379, 2)]


def test_probe_imports_no_application_code():
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'app', 'celery', 'pandas', 'sqlalchemy'}))"
    )
    result = subprocess.run([sys.executable, "-c", code, str(PROBE)], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def _mebibytes(size: str) -> float:
    """Compose (``1536M``, ``2G``) or redis (``1gb``, ``512mb``) sizes."""
    number, unit = re.fullmatch(r"(\d+(?:\.\d+)?)([mg])b?", size.strip().lower()).groups()
    return float(number) * {"m": 1, "g": 1024}[unit]


def test_prod_redis_limit_holds_the_price_cache():
    # The broker runs without maxmemory, so a limit below its data set gets it
    # OOM-killed and every worker loses its queues. An install upgraded to the
    # split still loads ~1 GiB of pre-split DB2 keys from its AOF until their
    # 7-day TTL ends; the AOF rewrite forks on top.
    limit = PROD["services"]["redis"]["deploy"]["resources"]["limits"]["memory"]
    assert _mebibytes(limit) >= 2048, f"redis memory limit {limit} is below the pre-split cache"


def _app_services() -> dict[str, dict]:
    """Every service that runs application code, so reads redis_pool's cache Redis."""
    exposure = yaml.safe_load((ROOT / "docker-compose.exposure.yml").read_text(encoding="utf-8"))
    # The overlay's backend/celery-beat entries are partial; the base defines them.
    services = {**exposure["services"], **BASE["services"]}
    return {name: service for name, service in services.items() if "REDIS_HOST" in (service.get("environment") or {})}


def test_every_app_process_shares_one_cache_redis():
    """A process pointed at another cache Redis would read and write its own copy."""
    services = _app_services()
    assert {"backend", "celery-general", "celery-exposure-research"} <= set(services)
    cache_users = set()
    for name, service in services.items():
        assert service["environment"]["REDIS_CACHE_HOST"] == "${REDIS_CACHE_HOST:-redis-cache}", name
        assert service["environment"]["REDIS_CACHE_PORT"] == "${REDIS_CACHE_PORT:-6379}", name
        command = service.get("command", "")
        command = " ".join(command) if isinstance(command, list) else command
        # Beat imports no task module and never opens redis_pool.
        if name == "backend" or " worker " in command:
            assert "redis-cache" in service["depends_on"], name
            cache_users.add(name)
    assert {"backend", *_celery_workers(), "celery-exposure-research"} == cache_users


def test_cache_redis_persists_nothing_and_evicts_before_its_prod_limit():
    command = BASE["services"]["redis-cache"]["command"]
    flags = dict(zip(command[1::2], command[2::2]))
    assert flags["--save"] == "" and flags["--appendonly"] == "no"
    # Only keys with a TTL are evicted, so TTL-less metadata (group cache epochs) stays.
    assert flags["--maxmemory-policy"] == "volatile-lru"
    maxmemory = re.fullmatch(r"\$\{REDIS_CACHE_MAXMEMORY:-(\w+)\}", flags["--maxmemory"]).group(1)
    limit = PROD["services"]["redis-cache"]["deploy"]["resources"]["limits"]["memory"]
    # Reply buffers and allocator overhead sit above maxmemory.
    assert _mebibytes(limit) >= 1.25 * _mebibytes(maxmemory), (limit, maxmemory)


def test_pipeline_workers_get_at_least_one_cpu():
    for name in _celery_workers():
        if PIPELINE_WORKER.match(name):
            cpus = float(PROD["services"][name]["deploy"]["resources"]["limits"]["cpus"])
            assert cpus >= 1, f"{name} is capped at {cpus} CPU"

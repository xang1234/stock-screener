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
    monkeypatch.setattr(operations_job_service, "get_redis_client", lambda: store)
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


def test_probe_imports_no_application_code():
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1]); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in {'app', 'celery', 'pandas', 'sqlalchemy'}))"
    )
    result = subprocess.run([sys.executable, "-c", code, str(PROBE)], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_prod_redis_limit_holds_the_price_cache():
    # Redis runs without maxmemory, so a limit below its data set gets the
    # broker OOM-killed and every worker loses its queues. A live install held
    # 1.05 GiB (DB2 price cache) on 2026-12-05; the AOF rewrite forks on top.
    limit = PROD["services"]["redis"]["deploy"]["resources"]["limits"]["memory"]
    mebibytes = float(limit[:-1]) * {"M": 1, "G": 1024}[limit[-1].upper()]
    assert mebibytes >= 2048, f"redis memory limit {limit} is below the measured cache"


def test_pipeline_workers_get_at_least_one_cpu():
    for name in _celery_workers():
        if PIPELINE_WORKER.match(name):
            cpus = float(PROD["services"][name]["deploy"]["resources"]["limits"]["cpus"])
            assert cpus >= 1, f"{name} is capped at {cpus} CPU"

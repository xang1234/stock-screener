"""Deployment worker queue coverage for supported markets."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from app.tasks.market_queues import (
    SUPPORTED_MARKETS,
    all_data_fetch_queues,
    all_market_job_queues,
    all_user_scans_queues,
)

ROOT = Path(__file__).resolve().parents[3]
BASE = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


def _always_on_workers() -> dict[str, dict]:
    """Workers a plain `docker compose up -d` starts: no profile to forget."""
    return {
        name: service
        for name, service in BASE["services"].items()
        if name.startswith("celery-")
        and "profiles" not in service
        and " worker " in str(service.get("command", ""))
    }


def _interpolate(command: str) -> str:
    """Compose interpolation with every host variable unset."""
    return "$".join(
        re.sub(r"\$\{\w+:-([^}]*)\}", r"\1", part) for part in command.split("$$")
    )


def _consumed_queues(tmp_path: Path, enabled_markets: str) -> set[str]:
    return set().union(*_worker_queues(tmp_path, enabled_markets, _always_on_workers()).values())


def _worker_queues(tmp_path: Path, enabled_markets: str, workers: dict[str, dict]) -> dict[str, set[str]]:
    """Run each worker command against a fake celery; collect its -Q queues."""
    bin_dir = tmp_path / "worker-bin"
    bin_dir.mkdir()
    (bin_dir / "celery").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    (bin_dir / "python").write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8"
    )
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "ENABLED_MARKETS": enabled_markets,
    }

    queues: dict[str, set[str]] = {}
    for name, service in workers.items():
        command = service["command"]
        argv = command if isinstance(command, list) else shlex.split(_interpolate(command))
        result = subprocess.run(
            argv, cwd=ROOT / "backend", env=env, capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 0, f"{name}: {result.stderr}"
        args = result.stdout.splitlines()
        queues[name] = set(args[args.index("-Q") + 1].split(","))
    return queues


def test_plain_compose_up_consumes_every_routed_queue(tmp_path):
    queues = _consumed_queues(tmp_path, ",".join(SUPPORTED_MARKETS))

    routed = {"celery", *all_data_fetch_queues(), *all_market_job_queues(), *all_user_scans_queues()}
    assert routed - queues == set()


def test_worker_queues_follow_enabled_markets(tmp_path):
    queues = _consumed_queues(tmp_path, "hk,JP")

    assert {"market_jobs_hk", "market_jobs_jp", "user_scans_hk", "user_scans_jp"} <= queues
    assert {"user_scans_shared", "data_fetch_shared"} <= queues
    assert not {"market_jobs_us", "user_scans_us", "data_fetch_us"} & queues


def test_release_overlay_uses_release_image_for_every_backend_service():
    release = (ROOT / "docker-compose.release.yml").read_text(encoding="utf-8")
    backend_built = [
        name
        for name, service in BASE["services"].items()
        if "profiles" not in service
        and isinstance(service.get("build"), dict)
        and service["build"].get("dockerfile") == "backend/Dockerfile"
    ]

    assert {"backend", "celery-marketjobs", "celery-userscans", "celery-beat"} <= set(backend_built)
    for service in backend_built:
        assert (
            f"  {service}:\n"
            "    build: !reset null\n"
            "    <<: *backend-release-service"
        ) in release, service


def test_docker_compose_forwards_opendart_api_key_to_app_env():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "OPENDART_API_KEY: ${OPENDART_API_KEY:-}" in compose


def _started_workers(tmp_path, *, env_markets=None, dotenv_markets=None):
    """Run start_celery.sh against a stub celery and return the -n worker names."""
    script = tmp_path / "start_celery.sh"
    script.write_text(
        (ROOT / "backend" / "start_celery.sh").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "app").symlink_to(ROOT / "backend" / "app")
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").write_text(
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8"
    )
    log = tmp_path / "celery.log"
    (bin_dir / "celery").write_text(
        f'#!/bin/bash\necho "$*" >> {shlex.quote(str(log))}\n', encoding="utf-8"
    )
    for path in (script, bin_dir / "python", bin_dir / "celery"):
        path.chmod(0o755)
    if dotenv_markets is not None:
        (tmp_path / ".env").write_text(
            f"ENABLED_MARKETS={dotenv_markets}\n", encoding="utf-8"
        )

    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"ENABLED_MARKETS", "EXPOSURE_WORKER_ENABLED"}
    }
    if env_markets is not None:
        env["ENABLED_MARKETS"] = env_markets
    subprocess.run(
        ["bash", str(script)], env=env, check=True, capture_output=True, timeout=120
    )
    return sorted(
        line.split(" -n ", 1)[1].strip()
        for line in log.read_text(encoding="utf-8").splitlines()
    )


def test_local_celery_script_defaults_to_us_like_the_backend(tmp_path):
    assert _started_workers(tmp_path) == [
        "datafetch-global@%h",
        "general@%h",
        "marketjobs-us@%h",
        "userscans-shared@%h",
        "userscans-us@%h",
    ]


def test_local_celery_script_reads_enabled_markets_from_backend_env(tmp_path):
    workers = _started_workers(tmp_path, dotenv_markets="US,HK")

    assert [name for name in workers if name.startswith("marketjobs-")] == [
        "marketjobs-hk@%h",
        "marketjobs-us@%h",
    ]


def test_local_celery_script_treats_an_empty_export_as_unset(tmp_path):
    # Pydantic prefers an empty env var over backend/.env, so the script must
    # drop it before reading the setting.
    workers = _started_workers(tmp_path, env_markets="", dotenv_markets="US,HK")

    assert [name for name in workers if name.startswith("marketjobs-")] == [
        "marketjobs-hk@%h",
        "marketjobs-us@%h",
    ]


def test_local_celery_script_prefers_the_exported_enabled_markets(tmp_path):
    workers = _started_workers(tmp_path, env_markets="JP", dotenv_markets="US,HK")

    assert [name for name in workers if name.startswith("marketjobs-")] == [
        "marketjobs-jp@%h",
    ]


def _fake_docker_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'DOCKER_ARGS'\n"
        "for arg in \"$@\"; do printf '|%s' \"$arg\"; done\n"
        "printf '\\n'\n"
        "printf 'DOCKER_ENABLED_MARKETS=%s\\n' \"$ENABLED_MARKETS\"\n"
        "printf 'DOCKER_COMPOSE_PROFILES=%s\\n' \"$COMPOSE_PROFILES\"\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    if not (bin_dir / "python3.11").exists():
        _write_fake_python(
            bin_dir,
            "python3.11",
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f"exec {shlex.quote(sys.executable)} \"$@\"",
                ]
            ),
        )
    return bin_dir


def _write_fake_python(bin_dir: Path, name: str, body: str) -> Path:
    python = bin_dir / name
    python.write_text(body, encoding="utf-8")
    python.chmod(0o755)
    return python


def _path_with_shell_bins(path: str | None) -> str:
    parts = [part for part in (path or os.defpath).split(os.pathsep) if part]
    for required in ("/usr/bin", "/bin"):
        if required not in parts:
            parts.append(required)
    return os.pathsep.join(parts)


def _wrapper_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PATH"] = (
        f"{_fake_docker_bin(tmp_path)}{os.pathsep}"
        f"{_path_with_shell_bins(env.get('PATH'))}"
    )
    env.pop("ENABLED_MARKETS", None)
    env.pop("COMPOSE_PROFILES", None)
    env.pop("STOCKSCREEN_PYTHON", None)
    return env


def test_enabled_market_compose_wrapper_uses_last_env_file_values(tmp_path):
    base_env = tmp_path / "base.env"
    override_env = tmp_path / "override.env"
    base_env.write_text("ENABLED_MARKETS=US\nCOMPOSE_PROFILES=assistant\n", encoding="utf-8")
    override_env.write_text("ENABLED_MARKETS=HK,CN\nCOMPOSE_PROFILES=debug\n", encoding="utf-8")

    result = subprocess.run(
        [
            str(ROOT / "scripts" / "docker-compose-enabled-markets.sh"),
            "--env-file",
            str(base_env),
            "--env-file",
            str(override_env),
            "config",
        ],
        cwd=ROOT,
        env=_wrapper_env(tmp_path),
        check=True,
        capture_output=True,
        text=True,
    )

    lines = result.stdout.splitlines()
    assert "DOCKER_ENABLED_MARKETS=HK,CN" in lines
    assert "DOCKER_COMPOSE_PROFILES=debug" in lines
    assert (
        f"DOCKER_ARGS|compose|--env-file|{base_env}|--env-file|{override_env}|config"
        in lines
    )


def test_enabled_market_compose_wrapper_rejects_unsupported_market(tmp_path):
    result = subprocess.run(
        [str(ROOT / "scripts" / "docker-compose-enabled-markets.sh"), "up", "-d"],
        cwd=ROOT,
        env={**_wrapper_env(tmp_path), "ENABLED_MARKETS": "US,ZZ"},
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Unsupported market" in result.stderr
    assert "DOCKER_ARGS" not in result.stdout


def test_enabled_market_compose_wrapper_down_removes_orphans(tmp_path):
    # Older installs ran per-market celery-marketjobs-<m> / celery-userscans-<m>
    # services; the compose files no longer define them, so they are orphans.
    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")

    result = subprocess.run(
        [
            str(ROOT / "scripts" / "docker-compose-enabled-markets.sh"),
            "--env-file",
            str(env_file),
            "down",
        ],
        cwd=ROOT,
        env={**_wrapper_env(tmp_path), "ENABLED_MARKETS": "US"},
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert f"DOCKER_ARGS|compose|--env-file|{env_file}|down|--remove-orphans" in result.stdout.splitlines()


def test_enabled_market_compose_wrapper_prefers_python311_over_old_python3(tmp_path):
    bin_dir = _fake_docker_bin(tmp_path)
    marker = tmp_path / "python311.invocations"
    _write_fake_python(
        bin_dir,
        "python3",
        "#!/usr/bin/env bash\n"
        "if [[ \"$1\" == \"-\" ]]; then exit 1; fi\n"
        "printf 'old python3 should not run backend helpers\\n' >&2\n"
        "exit 42\n",
    )
    _write_fake_python(
        bin_dir,
        "python3.11",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                f"printf '%s\\n' \"$*\" >> {marker}",
                f"exec {shlex.quote(sys.executable)} \"$@\"",
            ]
        ),
    )

    result = subprocess.run(
        [
            str(ROOT / "scripts" / "docker-compose-enabled-markets.sh"),
            "config",
        ],
        cwd=ROOT,
        env={**_wrapper_env(tmp_path), "ENABLED_MARKETS": "US,HK"},
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "ENABLED_MARKETS=US,HK" in result.stdout
    assert "DOCKER_ARGS|compose|" in result.stdout
    assert result.stdout.splitlines()[2].endswith("|config")
    assert str(ROOT / "backend" / "scripts" / "compose_enabled_markets.py") in marker.read_text(
        encoding="utf-8"
    )


def test_exposure_overlay_forwards_research_mode_to_beat():
    overlay = yaml.safe_load((ROOT / "docker-compose.exposure.yml").read_text(encoding="utf-8"))

    beat_env = overlay["services"]["celery-beat"]["environment"]
    assert beat_env["EXPOSURE_RESEARCH_MODE"] == "${EXPOSURE_RESEARCH_MODE:-disabled}"


def test_dynamic_worker_commands_fall_back_when_helper_lacks_new_subcommands(tmp_path):
    """Older main images used in PR quickstart smoke lack market-job-queues/user-scan-queues."""
    fake_backend = tmp_path / "backend"
    (fake_backend / "scripts").mkdir(parents=True)
    (fake_backend / "app").symlink_to(ROOT / "backend" / "app")
    (fake_backend / "scripts" / "compose_enabled_markets.py").write_text(
        "import sys\nsys.exit(2)\n", encoding="utf-8"
    )

    bin_dir = tmp_path / "worker-bin"
    bin_dir.mkdir()
    (bin_dir / "celery").write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    (bin_dir / "python").write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8"
    )
    for path in bin_dir.iterdir():
        path.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "ENABLED_MARKETS": "hk,JP",
        "PYTHONPATH": str(fake_backend),
    }

    for name, expected in (
        ("celery-marketjobs", ["market_jobs_hk", "market_jobs_jp"]),
        ("celery-userscans", ["user_scans_shared", "user_scans_hk", "user_scans_jp"]),
    ):
        argv = shlex.split(_interpolate(BASE["services"][name]["command"]))
        result = subprocess.run(
            argv, cwd=fake_backend, env=env, capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 0, f"{name}: {result.stderr}"
        args = result.stdout.splitlines()
        assert args[args.index("-Q") + 1].split(",") == expected

    bad_env = {**env, "ENABLED_MARKETS": "US,ZZ"}
    argv = shlex.split(_interpolate(BASE["services"]["celery-marketjobs"]["command"]))
    bad = subprocess.run(
        argv, cwd=fake_backend, env=bad_env, capture_output=True, text=True, timeout=60
    )
    assert bad.returncode != 0
    assert "Unsupported market" in bad.stderr


@pytest.fixture
def full_beat_schedule(monkeypatch):
    """Every market and every opt-in entry, so each Beat route is checked."""
    from app.celery_app import _build_cache_warmup_beat_schedule, settings
    from app.tasks import opt_in_features

    for flag in (
        "exposure_research_enabled",
        "live_attachment_preparation_enabled",
        "theme_development_tracking_enabled",
    ):
        monkeypatch.setattr(opt_in_features, flag, lambda: True)
    monkeypatch.setattr(settings, "static_export_enabled", True)
    return _build_cache_warmup_beat_schedule(list(SUPPORTED_MARKETS))


def test_each_worker_profile_registers_every_task_its_queues_receive(tmp_path, full_beat_schedule):
    """A worker that consumes a message for a task it never imported drops it as unregistered."""
    from app.celery_app import _TASK_PROFILES, _task_modules_for_profile, celery_app
    from app.services.task_registry_service import SCHEDULED_TASKS

    celery_app.loader.import_default_modules()
    routes = celery_app.conf.task_routes
    sent_to: dict[str, set[str]] = {}
    for entry in full_beat_schedule.values():
        queue = (entry.get("options") or {}).get("queue") or routes.get(entry["task"], {}).get("queue", "celery")
        sent_to.setdefault(entry["task"], set()).add(queue)
    for entry in SCHEDULED_TASKS.values():
        if queue := (entry.get("manual_dispatch_options") or {}).get("queue"):
            sent_to.setdefault(entry["task_function"], set()).add(queue)
    for name, task in celery_app.tasks.items():
        own = {q for q in (getattr(task, "queue", None), routes.get(name, {}).get("queue")) if q}
        sent_to.setdefault(name, set()).update(own or {"celery"})

    exposure = yaml.safe_load((ROOT / "docker-compose.exposure.yml").read_text(encoding="utf-8"))
    workers = {
        name: service
        for name, service in BASE["services"].items()
        if name.startswith("celery-") and " worker " in str(service.get("command", ""))
    }
    workers["celery-exposure-research"] = exposure["services"]["celery-exposure-research"]
    worker_queues = _worker_queues(tmp_path, ",".join(SUPPORTED_MARKETS), workers)
    for worker, queues in worker_queues.items():
        modules = set(_TASK_PROFILES[workers[worker]["environment"]["CELERY_TASK_PROFILE"]])
        missing = sorted(
            name
            for name, reach in sent_to.items()
            if not name.startswith("celery.") and reach & queues and name.rsplit(".", 1)[0] not in modules
        )
        assert not missing, f"{worker} consumes {sorted(queues)} but does not import {missing}"

    with pytest.raises(ValueError, match="CELERY_TASK_PROFILE"):
        _task_modules_for_profile("genral")


def test_no_worker_profile_loads_litellm_at_startup():
    """litellm and openai cost a worker ~100 MiB; only a task that calls an LLM loads them.

    No profile imports every task module, so this covers each profile's subset.
    """
    code = (
        "import sys\n"
        "from app.celery_app import celery_app\n"
        "celery_app.loader.import_default_modules()\n"
        "print(sorted(m for m in ('litellm', 'openai') if m in sys.modules))\n"
    )
    env = {key: value for key, value in os.environ.items() if key != "CELERY_TASK_PROFILE"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT / "backend",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.splitlines()[-1] == "[]"


def test_beat_routes_each_entry_the_same_without_importing_its_task(full_beat_schedule):
    """Beat imports no task module, so it sends by name; a decorator queue must not matter."""
    from app.celery_app import _TASK_PROFILES, celery_app

    assert BASE["services"]["celery-beat"]["environment"]["CELERY_TASK_PROFILE"] == "beat"
    assert _TASK_PROFILES["beat"] == []
    celery_app.loader.import_default_modules()
    router = celery_app.amqp.router
    for key, entry in full_beat_schedule.items():
        options = entry.get("options") or {}
        task = celery_app.tasks[entry["task"]]
        by_object = router.route({**task._get_exec_options(), **options}, entry["task"])
        by_name = router.route(dict(options), entry["task"])
        assert by_name["queue"].name == by_object["queue"].name, key

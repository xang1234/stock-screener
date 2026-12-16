"""Security and topology contract for the optional Social worker."""

from __future__ import annotations

import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = ROOT / "backend" / "Dockerfile"
BASE_COMPOSE = ROOT / "docker-compose.yml"
XUI_COMPOSE = ROOT / "docker-compose.social-xui.yml"


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _stage_chain(target: str) -> list[str]:
    """Instructions of ``target`` and the stages it inherits, oldest first."""
    stages: dict[str, tuple[str | None, list[str]]] = {}
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if match := re.match(r"FROM\s+(\S+)\s+AS\s+(\S+)", line, re.I):
            parent, name = match.groups()
            stages[name] = (parent if parent in stages else None, [])
        stages[name][1].append(line)
    chain: list[str] = []
    while target:
        parent, instructions = stages[target]
        chain[:0] = instructions
        target = parent
    return chain


def _copies_backend_tree(instruction: str) -> bool:
    return bool(re.match(r"COPY(?:\s+--\S+)*\s+backend/\s", instruction))


def _copies_backend_assets(instruction: str) -> bool:
    return bool(re.match(r"COPY(?:\s+--\S+)*\s+backend/", instruction))


def _environment_map(service: dict) -> dict[str, str]:
    environment = service.get("environment") or {}
    if isinstance(environment, dict):
        return environment
    return dict(item.split("=", 1) for item in environment)


def test_public_social_worker_is_opt_in_fail_closed_and_queue_is_isolated():
    base = _yaml(BASE_COMPOSE)
    worker = base_worker = base["services"]["celery-social"]

    assert worker["profiles"] == ["social"]
    assert str(worker["user"]) not in {"root", "0", "0:0"}
    assert worker["build"]["target"] == "public"
    environment = _environment_map(base_worker)
    assert environment["SOCIAL_SIGNALS_MODE"] == "${SOCIAL_SIGNALS_MODE:-off}"
    assert environment["SOCIAL_INGEST_PROVIDER"] == "${SOCIAL_INGEST_PROVIDER:-disabled}"
    assert not any(key.startswith("SOCIAL_XUI_") for key in environment)

    services = base["services"]
    consumers = [
        name
        for name, service in services.items()
        if "social_ingestion" in str(service.get("command", ""))
    ]
    assert consumers == ["celery-social"]
    assert all("xui-reader" not in str(service.get("volumes", [])) for service in base["services"].values())


def test_private_worker_runs_the_base_command_under_a_virtual_display():
    base_command = _yaml(BASE_COMPOSE)["services"]["celery-social"]["command"]
    xui_command = _yaml(XUI_COMPOSE)["services"]["celery-social"]["command"]

    assert xui_command == (
        "sh -c 'rm -f /tmp/.X99-lock /tmp/.X11-unix/X99; "
        "Xvfb :99 -screen 0 1280x900x24 -nolisten tcp & "
        "for i in 1 2 3 4 5 6 7 8 9 10; do [ -e /tmp/.X11-unix/X99 ] && break; sleep 0.5; done; "
        "[ -e /tmp/.X11-unix/X99 ] || exit 1; export DISPLAY=:99 "
        f"&& exec {base_command}'"
    )
    assert any("libatomic1 xvfb" in step for step in _stage_chain("social-xui"))


def test_dockerfile_keeps_private_install_out_of_default_public_target():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")

    # The last stage is the default build target.
    assert dockerfile.rstrip().endswith("FROM runtime-base AS public")
    public_build = dockerfile.split("FROM builder AS social-xui-builder", 1)[0]
    assert "xui-reader" not in public_build.lower()
    assert not re.search(r"(?:ARG|ENV)\s+.*(?:SSH_PRIVATE|GITHUB_TOKEN|SESSION_TOKEN)", dockerfile, re.I)
    assert not re.search(r"COPY\s+.*(?:\.ssh|xui-reader|config\.toml)", dockerfile, re.I)


def test_backend_source_edits_reuse_the_xui_and_chromium_layers():
    xui_builder = _stage_chain("social-xui-builder")
    social = _stage_chain("social-xui")

    assert not any(_copies_backend_tree(step) for step in xui_builder)
    ref_guard = next(n for n, step in enumerate(xui_builder) if '"${#XUI_READER_REF}" -eq 40' in step)
    xui_install = next(n for n, step in enumerate(xui_builder) if "xui-reader[cli]" in step)
    assert ref_guard < xui_install
    chromium = next(n for n, step in enumerate(social) if "playwright install" in step)
    source = [n for n, step in enumerate(social) if _copies_backend_assets(step)]
    assert source and min(source) > chromium
    for target in ("public", "social-xui"):
        chain = _stage_chain(target)
        assert any(_copies_backend_tree(step) for step in chain)
        assert any("backend/data/market_calendars/" in step for step in chain)
        assert [step for step in chain if step.startswith("USER ")][-1] == "USER stockscanner"


def test_docker_context_excludes_private_checkout_credentials_and_profiles():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert ".ssh" in ignored
    assert "**/.ssh" in ignored
    assert "xui-reader" in ignored
    assert "data/xui-reader" in ignored

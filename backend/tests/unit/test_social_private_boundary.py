"""Trusted-CI and public/private dependency boundary contract."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[3]
PRIVATE_WORKFLOW = ROOT / ".github" / "workflows" / "private-social-worker.yml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
VERIFIER = ROOT / "scripts" / "verify_social_private_boundary.py"


def _workflow(path: Path) -> dict:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _load_verifier():
    spec = importlib.util.spec_from_file_location("social_private_boundary", VERIFIER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_private_workflow_runs_only_when_dispatched_manually():
    workflow = _workflow(PRIVATE_WORKFLOW)

    assert set(workflow["on"]) == {"workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}


@pytest.mark.parametrize("job", ["smoke-private-image", "publish-private-image"])
@pytest.mark.parametrize(
    ("ref", "accepted"),
    [("a" * 40, True), ("", False), ("main", False), ("a" * 39, False)],
)
def test_private_workflow_explains_a_bad_pin(job, ref, accepted):
    steps = _workflow(PRIVATE_WORKFLOW)["jobs"][job]["steps"]
    script = next(s["run"] for s in steps if s.get("name") == "Validate pinned commit")

    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        env={**os.environ, "XUI_READER_REF": ref},
        capture_output=True,
        text=True,
    )

    assert (result.returncode == 0) is accepted
    assert ("::error::Set XUI_READER_REF" in result.stdout) is not accepted


def test_private_workflow_validates_the_pin_before_loading_the_deploy_key():
    text = PRIVATE_WORKFLOW.read_text(encoding="utf-8")
    workflow = _workflow(PRIVATE_WORKFLOW)
    jobs = workflow["jobs"]
    smoke_steps = jobs["smoke-private-image"]["steps"]
    names = [step.get("name", "") for step in smoke_steps]
    pin_index = names.index("Validate pinned commit")
    ssh_index = next(
        index
        for index, step in enumerate(smoke_steps)
        if step.get("uses") == "webfactory/ssh-agent@v0.9.0"
    )

    assert pin_index < ssh_index
    assert "XUI_READER_DEPLOY_KEY" not in "\n".join(
        str(step.get("with", {}).get("build-args", "")) for step in smoke_steps
    )
    assert "upload-artifact" not in text


def test_private_publish_confirms_the_package_stays_private():
    publish = _workflow(PRIVATE_WORKFLOW)["jobs"]["publish-private-image"]
    publish_names = [step.get("name", "") for step in publish["steps"]]

    assert publish_names.index("Require an existing private GHCR package") < (
        publish_names.index("Build and push private multi-architecture image")
    )
    assert publish_names.index("Reconfirm private package visibility") > (
        publish_names.index("Build and push private multi-architecture image")
    )


def test_public_ci_runs_boundary_guard_before_backend_suites():
    workflow = _workflow(CI_WORKFLOW)
    jobs = workflow["jobs"]

    assert jobs["private-boundary"]["steps"][-1]["run"] == (
        "python3 scripts/verify_social_private_boundary.py"
    )
    assert "private-boundary" in jobs["backend"]["needs"]
    assert "private-boundary" in jobs["backend-unit"]["needs"]


def test_boundary_verifier_accepts_repo_and_rejects_public_dependency_leaks(tmp_path):
    verifier = _load_verifier()
    assert verifier.verify(ROOT) == []

    (tmp_path / "backend" / "app").mkdir(parents=True)
    (tmp_path / "frontend" / "src").mkdir(parents=True)
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / "backend" / "requirements-runtime.txt").write_text(
        "xui-reader==1.2.3\n", encoding="utf-8"
    )
    (tmp_path / "backend" / "Dockerfile").write_text(
        "FROM python:3.11 AS runtime-base\nRUN pip install xui-reader\n"
        "FROM builder AS social-xui-builder\n",
        encoding="utf-8",
    )
    (tmp_path / "backend" / "app" / "leak.py").write_text(
        "import xui_reader\n", encoding="utf-8"
    )
    (tmp_path / ".github" / "workflows" / "ci.yml").write_text(
        "steps:\n  - run: pip install git+ssh://git@github.com/xang1234/xui.git\n",
        encoding="utf-8",
    )

    violations = verifier.verify(tmp_path)
    assert {violation.category for violation in violations} == {
        "application-import",
        "default-docker-stage",
        "public-dependency",
        "public-workflow",
    }

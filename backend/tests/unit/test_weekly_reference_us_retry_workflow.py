"""The US weekly build is re-run only when Finviz refused its runner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from finvizfinance.exceptions import FinvizBlockedError

from app.scripts import build_weekly_reference_bundle as build_script
from app.services.finviz_screener_slices import FinvizIncompleteRead

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
RETRY = yaml.safe_load((WORKFLOWS / "weekly-reference-us-retry.yml").read_text(encoding="utf-8"))
RETRY_JOB = RETRY["jobs"]["retry_us"]
RETRY_STEP = RETRY_JOB["steps"][0]

# Stands in for gh: applies the real --jq filter to FAKE_JOBS and records re-runs.
FAKE_GH = """#!/bin/bash
case "$*" in
  "api repos/owner/repo/actions/runs/1/attempts/2/jobs?per_page=100 --jq "*) jq -r "$4" "$FAKE_JOBS" ;;
  "api repos/owner/repo/actions/jobs/42/logs") cat "$FAKE_LOG" ;;
  "run rerun --job "*) echo "$*" >> "$FAKE_RERUNS" ;;
  *) echo "unexpected gh call: $*" >&2; exit 1 ;;
esac
"""


def _build_log(monkeypatch, capsys, tmp_path, *, error: Exception, seed_published: bool) -> str:
    """What the US build prints when its Finviz read fails."""
    service = MagicMock()
    service.create_snapshot_run.side_effect = error
    monkeypatch.setattr(
        build_script,
        "_publish_us_seeded_cache_fallback",
        lambda *_args, blocked_snapshot_stats, **_kwargs: {
            **blocked_snapshot_stats,
            "published": seed_published,
        },
    )

    class _PastTheFallback(Exception):
        pass

    service.hydrate_published_snapshot.side_effect = _PastTheFallback
    universe = MagicMock()
    universe.seed_reconciliation_baseline_from_active_rows.return_value = None
    with pytest.raises(_PastTheFallback if seed_published else RuntimeError) as stopped:
        build_script._build_us_bundle(
            MagicMock(),
            provider_snapshot_service=service,
            stock_universe_service=universe,
            market="US",
            output_dir=tmp_path,
            bundle_name=None,
            latest_manifest_name="latest.json",
        )
    return f"{capsys.readouterr().out}\n{stopped.value}\n"


def _reruns(tmp_path: Path, *, jobs: list[dict], log: str = "") -> list[str]:
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    (tmp_path / "bin").mkdir()
    gh = tmp_path / "bin" / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "log").write_text(log, encoding="utf-8")
    (tmp_path / "jobs").write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    reruns = tmp_path / "reruns"
    context = {"GH_TOKEN": "token", "GH_REPO": "owner/repo", "RUN_ID": "1", "RUN_ATTEMPT": "2"}
    subprocess.run(
        ["bash", "-eu", "-c", RETRY_STEP["run"]],
        check=True,
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            # Only what the workflow passes on.
            **{name: context[name] for name in RETRY_STEP["env"]},
            "FAKE_JOBS": str(tmp_path / "jobs"),
            "FAKE_LOG": str(tmp_path / "log"),
            "FAKE_RERUNS": str(reruns),
        },
    )
    return reruns.read_text(encoding="utf-8").splitlines() if reruns.exists() else []


def _jobs(us_conclusion: str) -> list[dict]:
    return [
        {"id": 41, "name": "publish (KR)", "conclusion": "failure"},
        {"id": 42, "name": "publish (US)", "conclusion": us_conclusion},
    ]


@pytest.mark.parametrize(
    ("seed_published", "conclusion"),
    [(False, "failure"), (True, "success")],
    ids=["no-recent-bundle", "republished-last-week"],
)
def test_a_build_finviz_refused_is_rerun(
    monkeypatch, capsys, tmp_path, seed_published, conclusion
):
    log = _build_log(
        monkeypatch,
        capsys,
        tmp_path,
        error=FinvizBlockedError("403"),
        seed_published=seed_published,
    )

    assert _reruns(tmp_path, jobs=_jobs(conclusion), log=log) == ["run rerun --job 42"]


def test_a_build_that_failed_for_another_reason_is_not_rerun(monkeypatch, capsys, tmp_path):
    log = _build_log(
        monkeypatch,
        capsys,
        tmp_path,
        error=FinvizIncompleteRead("found 0 of 1884 rows"),
        seed_published=False,
    )

    assert _reruns(tmp_path, jobs=_jobs("failure"), log=log) == []


def test_a_run_without_a_us_build_is_not_rerun(tmp_path):
    assert _reruns(tmp_path, jobs=_jobs("failure")[:1]) == []


def test_the_retry_follows_the_weekly_workflow_and_is_bounded():
    weekly = yaml.safe_load((WORKFLOWS / "weekly-reference-data.yml").read_text(encoding="utf-8"))
    # YAML reads the bare key ``on`` as True.
    assert RETRY[True]["workflow_run"] == {"workflows": [weekly["name"]], "types": ["completed"]}
    assert "name" not in weekly["jobs"]["publish"]  # so GitHub calls it "publish (US)"
    event = "github.event.workflow_run"
    assert RETRY_JOB["if"] == (
        f"${{{{ {event}.conclusion != 'cancelled' && {event}.run_attempt < 3 && "
        f"{event}.head_branch == github.event.repository.default_branch }}}}"
    )
    assert RETRY["permissions"] == {} and RETRY_JOB["permissions"] == {"actions": "write"}

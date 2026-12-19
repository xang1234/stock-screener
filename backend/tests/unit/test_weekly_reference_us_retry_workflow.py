"""The US weekly build is re-run only when Finviz refused its runner."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml
from finvizfinance import exceptions as finviz_exceptions

from app.scripts import build_weekly_reference_bundle as build_script

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github" / "workflows"
RETRY = yaml.safe_load((WORKFLOWS / "weekly-reference-us-retry.yml").read_text(encoding="utf-8"))
RETRY_JOB = RETRY["jobs"]["retry_us"]

# Stands in for gh: serves one job and its log, and records every re-run.
FAKE_GH = """#!/bin/bash
case "$*" in
  *"/jobs?per_page=100"*) printf '%s' "$FAKE_JOB_ID" ;;
  *"/logs") cat "$FAKE_LOG" ;;
  "run rerun"*) echo "$*" >> "$FAKE_RERUNS" ;;
  *) echo "unexpected gh call: $*" >&2; exit 1 ;;
esac
"""


def _build_failure(reason: Exception, capsys) -> str:
    """The line the weekly build really ends with when its snapshot fetch fails."""
    with pytest.raises(RuntimeError) as failure:
        build_script._raise_publish_blocked(
            market="US",
            summary={},
            snapshot_stats={
                "published": False,
                "warnings": [f"Finviz snapshot fetch failed: {type(reason).__name__}: {reason}"],
            },
        )
    capsys.readouterr()
    return f"2026-12-19T08:40:08.3270892Z RuntimeError: {failure.value}\n"


def _reruns(tmp_path: Path, *, job_id: str, log: str) -> list[str]:
    (tmp_path / "bin").mkdir()
    gh = tmp_path / "bin" / "gh"
    gh.write_text(FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    (tmp_path / "log").write_text(log, encoding="utf-8")
    reruns = tmp_path / "reruns"
    subprocess.run(
        ["bash", "-e", "-c", RETRY_JOB["steps"][0]["run"]],
        check=True,
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "GH_REPO": "owner/repo",
            "RUN_ID": "1",
            "RUN_ATTEMPT": "1",
            "FAKE_JOB_ID": job_id,
            "FAKE_LOG": str(tmp_path / "log"),
            "FAKE_RERUNS": str(reruns),
        },
    )
    return reruns.read_text(encoding="utf-8").splitlines() if reruns.exists() else []


def test_a_build_finviz_refused_is_rerun(tmp_path, capsys):
    log = _build_failure(finviz_exceptions.FinvizBlockedError("403"), capsys)

    assert _reruns(tmp_path, job_id="42", log=log) == ["run rerun --job 42"]


def test_a_build_that_failed_for_another_reason_is_not_rerun(tmp_path, capsys):
    log = _build_failure(ValueError("found 0 of 1884 rows"), capsys)

    assert _reruns(tmp_path, job_id="42", log=log) == []


def test_another_markets_failure_is_not_rerun(tmp_path):
    assert _reruns(tmp_path, job_id="", log="") == []


def test_the_retry_follows_the_weekly_workflow_and_is_bounded():
    weekly = yaml.safe_load((WORKFLOWS / "weekly-reference-data.yml").read_text(encoding="utf-8"))
    # YAML reads the bare key ``on`` as True.
    assert RETRY[True]["workflow_run"] == {"workflows": [weekly["name"]], "types": ["completed"]}
    assert "publish" in weekly["jobs"] and "name" not in weekly["jobs"]["publish"]
    assert "US" in json.dumps(weekly["jobs"]["publish"]["strategy"]["matrix"])
    assert "run_attempt < 3" in RETRY_JOB["if"]
    assert "conclusion == 'failure'" in RETRY_JOB["if"]
    assert RETRY["permissions"] == {} and RETRY_JOB["permissions"] == {"actions": "write"}

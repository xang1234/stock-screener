import json
import stat
from pathlib import Path

import pytest

from app.services.economic_taxonomy_benchmark import evaluate_benchmark
from app.services.economic_taxonomy_benchmark_export import CaseOutcome, CaseRun
from app.services.economic_taxonomy_migration_benchmark import MigrationCaseRun
from scripts import export_economic_taxonomy_benchmark as exporter
from scripts.export_economic_taxonomy_benchmark import export_payloads

FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"
COPPER = "copper_relationship_direction"
PSEUDO = "pseudo_theme_rejection"


def _fixtures():
    return json.loads((FIXTURES / "contract_cases.json").read_text())


def _copper_run(taxonomy_hash="anchor-hash"):
    outcome = CaseOutcome(
        identities=["theme:copper", "theme:copper-miners"],
        relationships=["theme:copper|theme:copper-miners|broader"],
        assignments=[],
        interpretation_selections=[],
        retractions=[],
    )
    return CaseRun(outcome, taxonomy_hash, {"steps": [], "labels": {}, "unlabeled": []})


def _export(results):
    names = [case["name"] for case in _fixtures()["benchmark_cases"]]
    return names, export_payloads(
        names, results, taxonomy_hash="anchor-hash", inputs={"cassette_sha256": "c"}
    )


def test_cases_with_no_scenario_or_a_failed_run_are_missing_and_fail_the_benchmark():
    names, (actual, evidence) = _export(
        {COPPER: _copper_run(), PSEUDO: "CassetteMiss: extract:abc"}
    )

    report = evaluate_benchmark(
        _fixtures(),
        actual,
        taxonomy_hash="anchor-hash",
        policy_bundle="economic-taxonomy-v1",
    )
    assert report["errors"] == []
    assert [row["name"] for row in report["cases"] if row["passed"]] == [COPPER]
    assert list(actual["cases"]) == [COPPER]
    assert {
        row["name"] for row in report["cases"] if "actual_case_missing" in row["errors"]
    } == set(names) - {COPPER}
    assert actual["cassette_sha256"] == "c"
    assert evidence["cases"][PSEUDO] == {
        "status": "failed",
        "error": "CassetteMiss: extract:abc",
    }
    assert evidence["failed"] == [PSEUDO]
    assert evidence["no_scenario"] == sorted(set(names) - {COPPER, PSEUDO})
    assert evidence["cases"][COPPER]["status"] == "ran"


def test_a_case_that_ran_on_another_anchor_is_a_failure():
    _names, (actual, evidence) = _export({COPPER: _copper_run("other-anchor")})

    assert actual["cases"] == {}
    assert evidence["failed"] == [COPPER]
    assert "other-anchor" in evidence["cases"][COPPER]["error"]


def test_a_migration_case_exports_beside_processor_cases_without_an_anchor():
    refining = MigrationCaseRun(_copper_run().outcome, {"labels": {}})

    _names, (actual, evidence) = _export(
        {COPPER: _copper_run(), "refining_split": refining}
    )

    assert list(actual["cases"]) == [COPPER, "refining_split"]
    assert evidence["cases"]["refining_split"] == {"status": "ran", "labels": {}}


def test_a_dump_is_owner_only_and_a_failed_one_leaves_no_file(tmp_path, monkeypatch):
    dump = tmp_path / "live.dump"
    monkeypatch.setattr(
        exporter, "dump_command", lambda _project: ["sh", "-c", "echo rows"]
    )
    exporter.dump_live(dump)
    assert dump.read_text() == "rows\n"
    assert stat.S_IMODE(dump.stat().st_mode) == 0o600

    failed = tmp_path / "failed.dump"
    monkeypatch.setattr(
        exporter, "dump_command", lambda _project: ["sh", "-c", "echo x; exit 3"]
    )
    with pytest.raises(exporter.subprocess.CalledProcessError):
        exporter.dump_live(failed)
    assert list(tmp_path.iterdir()) == [dump]


def test_waiting_for_the_clone_stops_when_its_container_is_gone(monkeypatch):
    def docker(args, **_kwargs):
        # pg_isready fails and inspect finds no running container.
        return exporter.subprocess.CompletedProcess(args, 1, stdout="", stderr="")

    monkeypatch.setattr(exporter.subprocess, "run", docker)
    with pytest.raises(RuntimeError, match="exited before PostgreSQL was ready"):
        exporter.wait_until_ready("economic-benchmark-clone", timeout=60)

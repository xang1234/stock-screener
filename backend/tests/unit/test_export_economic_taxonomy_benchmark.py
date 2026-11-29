import json
from pathlib import Path

from app.services.economic_taxonomy_benchmark import evaluate_benchmark
from app.services.economic_taxonomy_benchmark_export import CaseOutcome, CaseRun
from scripts.export_economic_taxonomy_benchmark import export_payloads

FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"
COPPER = "copper_relationship_direction"
PSEUDO = "pseudo_theme_rejection"
CATEGORIES = (
    "identities",
    "relationships",
    "assignments",
    "interpretation_selections",
    "retractions",
)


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


def test_cases_with_no_scenario_or_a_failed_run_export_empty_and_fail_the_benchmark():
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
    assert actual["cases"]["tanker_segmentation"] == {key: [] for key in CATEGORIES}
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

    assert actual["cases"][COPPER] == {key: [] for key in CATEGORIES}
    assert evidence["failed"] == [COPPER]
    assert "other-anchor" in evidence["cases"][COPPER]["error"]

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.database import SessionLocal, engine
from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.services.economic_taxonomy_benchmark import evaluate_benchmark
from app.services.economic_taxonomy_benchmark_export import benchmark_actual
from app.services.economic_taxonomy_migration_benchmark import (
    load_migration_scenarios,
    run_migration_case,
)

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql", reason="requires PostgreSQL writer fencing"
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"
REFINING = "refining_split"


@pytest.fixture
def authority():
    with SessionLocal() as session:
        session.add(TaxonomyAuthority(id=1, mode="shadow", authority_epoch=7))
        session.commit()


def _scenarios():
    return load_migration_scenarios(FIXTURES / "migration_benchmark_scenarios.json")


def _report(outcomes):
    fixtures = json.loads((FIXTURES / "contract_cases.json").read_text())
    fixtures["benchmark_cases"] = [
        case for case in fixtures["benchmark_cases"] if case.get("producer") == "migration"
    ]
    return evaluate_benchmark(
        fixtures,
        benchmark_actual("no-anchor", outcomes),
        taxonomy_hash="no-anchor",
        policy_bundle="economic-taxonomy-v1",
    )


def test_the_migration_cases_pass_the_benchmark(authority):
    # One database for all three: namespaced clusters and a shared MU never collide.
    runs = {name: run_migration_case(SessionLocal, s) for name, s in _scenarios().items()}

    report = _report({name: run.outcome for name, run in runs.items()})

    assert report["errors"] == []
    assert [row["name"] for row in report["cases"]] == [
        REFINING,
        "social_consolidation",
        "social_decision_conflict",
    ]
    assert report["passed"], report["cases"]


def test_one_undivided_refining_theme_is_forbidden(authority):
    split = _scenarios()[REFINING]
    undivided = replace(
        split,
        themes={
            "refining": {
                "display_name": "Refining",
                "definition": "Refining economics.",
                "mechanism": "Inputs become refined products.",
            }
        },
        steps=(
            {
                **split.steps[0],
                "decisions": [
                    {
                        "identity": "refining",
                        "disposition": "mapped",
                        "destinations": ["refining"],
                        "reason": "One undivided refining theme.",
                    }
                ],
            },
        ),
    )

    run = run_migration_case(SessionLocal, undivided)

    case = next(row for row in _report({REFINING: run.outcome})["cases"] if row["name"] == REFINING)
    assert "forbidden_identities:theme:refining" in case["errors"]

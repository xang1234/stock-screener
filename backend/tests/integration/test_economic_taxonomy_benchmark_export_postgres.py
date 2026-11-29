from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.database import SessionLocal, engine
from app.services.economic_taxonomy_benchmark import evaluate_benchmark
from app.services.economic_taxonomy_benchmark_export import (
    CassetteMiss,
    CassetteProvider,
    benchmark_actual,
    load_scenarios,
    prepare_case_database,
    run_case,
)

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="requires PostgreSQL writer fencing and shadow publication",
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"
COPPER = "copper_relationship_direction"


def _copper():
    return load_scenarios(FIXTURES / "benchmark_scenarios.json")[COPPER]


def test_copper_case_passes_the_benchmark_on_replayed_responses():
    taxonomy_hash = prepare_case_database(SessionLocal)
    cassette = json.loads((FIXTURES / "benchmark_test_cassette.json").read_text())

    run = run_case(SessionLocal, _copper(), provider=CassetteProvider(cassette["entries"]))
    actual = benchmark_actual({COPPER: run})

    observed = actual["cases"][COPPER]
    assert observed["identities"] == ["theme:copper", "theme:copper-miners"]
    assert observed["relationships"] == [
        "theme:copper-miners|theme:copper|narrower",
        "theme:copper-miners|theme:copper|specialization",
        "theme:copper|theme:copper-miners|broader",
    ]
    report = evaluate_benchmark(
        json.loads((FIXTURES / "contract_cases.json").read_text()),
        actual,
        taxonomy_hash=taxonomy_hash,
        policy_bundle="economic-taxonomy-v1",
    )
    assert report["errors"] == []
    assert {"name": COPPER, "passed": True, "errors": []} in report["cases"]


def test_a_replay_miss_fails_the_case_run():
    prepare_case_database(SessionLocal)

    with pytest.raises(CassetteMiss):
        run_case(SessionLocal, _copper(), provider=CassetteProvider([]))

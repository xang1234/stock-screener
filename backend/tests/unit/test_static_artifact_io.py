"""Published static JSON is compact, key-sorted and finite."""

from __future__ import annotations

import json
import math

import pytest

from app.services.static_artifact_io import write_static_json
from app.services.static_breadth_contributor_exporter import (
    StaticBreadthContributorExporter,
)
from app.services.static_scan_bundle_exporter import StaticScanBundleExporter
from app.services.static_social_isolation import write_isolated_json

WRITERS = {
    "write_static_json": write_static_json,
    "scan_bundle": StaticScanBundleExporter.write_json,
    "social_isolation": write_isolated_json,
    "breadth_contributors": StaticBreadthContributorExporter._write_json,
}


@pytest.mark.parametrize("writer", WRITERS.values(), ids=WRITERS.keys())
def test_static_writers_emit_compact_sorted_finite_json(tmp_path, writer):
    path = tmp_path / "nested" / "home.json"
    payload = {"zeta": [1.5, math.nan, 3], "alpha": {"b": 2, "a": None}}

    writer(path, payload)

    text = path.read_text(encoding="utf-8")
    assert text == '{"alpha":{"a":null,"b":2},"zeta":[1.5,null,3]}\n'
    assert json.loads(text) == {"alpha": {"a": None, "b": 2}, "zeta": [1.5, None, 3]}

"""Unit tests for scan results endpoints (results/symbols/single/setup)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from app.api.v1.scans import router as scans_router
from app.wiring.bootstrap import get_uow
from tests.unit.use_cases.conftest import (
    FakeFeatureStoreRepository,
    FakeScan,
    FakeScanRepository,
    FakeScanResultRepository,
    make_domain_item,
)

app = FastAPI()
app.include_router(scans_router, prefix="/api/v1/scans")


class _FakeUoW:
    """Minimal UoW for scan result endpoint tests."""

    def __init__(self, scans=None, scan_results=None, feature_store=None):
        self.scans = scans or FakeScanRepository()
        self.scan_results = scan_results or FakeScanResultRepository()
        self.feature_store = feature_store or FakeFeatureStoreRepository()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def commit(self):
        pass

    def rollback(self):
        pass


def _make_scan(scan_id: str, *, feature_run_id: int | None = None) -> FakeScan:
    return FakeScan(
        scan_id=scan_id,
        status="completed",
        total_stocks=2,
        passed_stocks=1,
        universe="all",
        universe_type="exchange",
        universe_exchange="all",
        universe_index=None,
        universe_symbols=None,
        feature_run_id=feature_run_id,
        started_at=datetime(2024, 1, 1),
    )


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
class TestScanResultEndpoints:
    async def test_grouped_results_endpoint_returns_query_identity_and_matches(self, client):
        scan_results = FakeScanResultRepository(
            items=[make_domain_item("AAPL", rs_rating=95.0)]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-grouped"] = _make_scan("scan-grouped")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)
        request = {
            "expression_version": 1,
            "required": {
                "id": "required",
                "name": "Always require",
                "match": "all",
                "conditions": [],
            },
            "group_join": "any",
            "groups": [
                {
                    "id": "leadership",
                    "name": "Leadership",
                    "match": "all",
                    "conditions": [
                        {"kind": "range", "field": "rs_rating", "min": 90}
                    ],
                }
            ],
            "page": {"number": 1, "size": 50},
        }

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.post(
                "/api/v1/scans/scan-grouped/results/query",
                json=request,
            )
            assert resp.status_code == 200
            payload = resp.json()
            assert len(payload["query_fingerprint"]) == 24
            assert payload["results"][0]["matched_groups"] == [
                {"id": "leadership", "name": "Leadership"}
            ]
            assert scan_results.last_query_args["spec"].expression is not None
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_results_default_table_excludes_setup_payload(self, client):
        scan_results = FakeScanResultRepository(
            items=[
                make_domain_item(
                    "AAPL",
                    se_setup_score=81.5,
                    se_explain={"summary": "heavy payload"},
                    se_candidates=[{"pattern": "vcp"}],
                    rs_line_new_high=True,
                    rs_line_new_high_before_price=True,
                    rs_line_blue_dot_recent=True,
                    rs_line_new_high_date="2026-01-06",
                )
            ]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-001"] = _make_scan("scan-001")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get("/api/v1/scans/scan-001/results")
            assert resp.status_code == 200
            row = resp.json()["results"][0]
            assert row["se_setup_score"] == 81.5
            assert row["se_explain"] is None
            assert row["se_candidates"] is None
            assert row["rs_line_new_high"] is True
            assert row["rs_line_new_high_before_price"] is True
            assert row["rs_line_blue_dot_recent"] is True
            assert row["rs_line_new_high_date"] == "2026-01-06"
            assert resp.json()["capabilities"] == {"opportunity_state": False}
        finally:
            app.dependency_overrides.pop(get_uow, None)

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("", {"count_calls": 1, "total": 3, "unfiltered_total": 3, "pages": 2}),
            (
                "&include_counts=false",
                {"count_calls": 0, "total": 2, "unfiltered_total": 0, "pages": 1},
            ),
        ],
    )
    async def test_results_include_counts_controls_count_queries(
        self, client, query, expected
    ):
        class CountingScanResults(FakeScanResultRepository):
            count_calls = 0

            def count_by_scan_id(self, scan_id):
                self.count_calls += 1
                return len(self._items)

            def query(self, scan_id, spec, *, include_counts=True, **kwargs):
                page = super().query(
                    scan_id, spec, include_counts=include_counts, **kwargs
                )
                # The real repository skips COUNT(*) and reports the page size.
                return page if include_counts else replace(page, total=len(page.items))

        scan_results = CountingScanResults(
            items=[make_domain_item(s) for s in ("AAA", "BBB", "CCC")]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-top"] = _make_scan("scan-top")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get(
                f"/api/v1/scans/scan-top/results?page=1&per_page=2{query}"
            )

            assert resp.status_code == 200
            payload = resp.json()
            assert [row["symbol"] for row in payload["results"]] == ["AAA", "BBB"]
            assert scan_results.count_calls == expected["count_calls"]
            assert scan_results.last_query_args["include_counts"] is bool(
                expected["count_calls"]
            )
            assert payload["total"] == expected["total"]
            assert payload["unfiltered_total"] == expected["unfiltered_total"]
            assert payload["pages"] == expected["pages"]
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_results_endpoint_surfaces_backend_owned_opportunity_capability(
        self, client
    ):
        scan_repo = FakeScanRepository()
        scan = _make_scan("scan-current")
        scan.metadata_json = {"materialization_versions": {"opportunity_state": 1}}
        scan_repo.scans["scan-current"] = scan
        uow = _FakeUoW(scans=scan_repo)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get("/api/v1/scans/scan-current/results")

            assert resp.status_code == 200
            assert resp.json()["results"] == []
            assert resp.json()["capabilities"] == {"opportunity_state": True}
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_results_full_includes_setup_payload(self, client):
        scan_results = FakeScanResultRepository(
            items=[
                make_domain_item(
                    "AAPL",
                    se_explain={"summary": "heavy payload"},
                    se_candidates=[{"pattern": "vcp"}],
                )
            ]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-001"] = _make_scan("scan-001")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get("/api/v1/scans/scan-001/results?detail_level=full")
            assert resp.status_code == 200
            row = resp.json()["results"][0]
            assert row["se_explain"] == {"summary": "heavy payload"}
            assert row["se_candidates"] == [{"pattern": "vcp"}]
            assert row["rs_line_new_high"] is False
            assert row["rs_line_new_high_before_price"] is False
            assert row["rs_line_blue_dot_recent"] is False
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_single_result_core_vs_full_detail_levels(self, client):
        scan_results = FakeScanResultRepository(
            items=[
                make_domain_item(
                    "MSFT",
                    se_explain={"summary": "single payload"},
                    se_candidates=[{"pattern": "flat_base"}],
                )
            ]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-002"] = _make_scan("scan-002")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            core = await client.get("/api/v1/scans/scan-002/result/MSFT")
            assert core.status_code == 200
            assert core.json()["se_explain"] is None

            full = await client.get(
                "/api/v1/scans/scan-002/result/MSFT?detail_level=full"
            )
            assert full.status_code == 200
            assert full.json()["se_explain"] == {"summary": "single payload"}
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_symbols_endpoint_returns_lightweight_symbol_page(self, client):
        scan_results = FakeScanResultRepository(
            items=[make_domain_item("AAPL"), make_domain_item("MSFT")]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-003"] = _make_scan("scan-003")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get("/api/v1/scans/scan-003/symbols?page=1&per_page=1")
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["scan_id"] == "scan-003"
            assert payload["total"] == 2
            assert payload["symbols"] == ["AAPL"]
            assert payload["page"] == 1
            assert payload["per_page"] == 1
        finally:
            app.dependency_overrides.pop(get_uow, None)

    async def test_setup_endpoint_returns_explain_payload_only(self, client):
        scan_results = FakeScanResultRepository(
            items=[
                make_domain_item(
                    "NVDA",
                    se_explain={"summary": "drawer payload"},
                    se_candidates=[{"pattern": "cup_with_handle"}],
                )
            ]
        )
        scan_repo = FakeScanRepository()
        scan_repo.scans["scan-004"] = _make_scan("scan-004")
        uow = _FakeUoW(scans=scan_repo, scan_results=scan_results)

        app.dependency_overrides[get_uow] = lambda: uow
        try:
            resp = await client.get("/api/v1/scans/scan-004/setup/NVDA")
            assert resp.status_code == 200
            assert resp.json() == {
                "scan_id": "scan-004",
                "symbol": "NVDA",
                "se_explain": {"summary": "drawer payload"},
                "se_candidates": [{"pattern": "cup_with_handle"}],
            }
        finally:
            app.dependency_overrides.pop(get_uow, None)

"""Scan-result JSON filters and sorts read the slim ``table_details`` copy.

Rows written before 20261225_0095 have no copy and read ``details``, row by
row, so old and mixed scans keep filtering and sorting correctly.

Runs on the shared test database: SQLite by default, PostgreSQL with
``STOCKSCANNER_TEST_ALLOW_POSTGRES=1``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

from app.domain.common.query import PageSpec, RangeFilter, SortOrder, SortSpec
from app.domain.scanning.filter_expression_model import FilterExpression, QuerySpec
from app.infra.db.models.feature_store import table_details
from app.infra.db.repositories.scan_result_repo import SqlScanResultRepository
from app.infra.query.scan_result_query import _FILTER_FIELD_RESOLVER
from app.models.scan_result import Scan, ScanResult
from app.scanners.setup_engine_scanner import build_setup_engine_payload

BACKEND = Path(__file__).resolve().parents[2]
MIGRATION = BACKEND / "alembic" / "versions" / "20261225_0095_scan_result_table_details.py"


@pytest.fixture
def repo(db_session):
    db_session.add(Scan(scan_id="s1", status="completed"))
    db_session.commit()
    return SqlScanResultRepository(db_session)


def _raw(setup_score: float, *, passes: bool = True) -> dict:
    return {
        "composite_score": 50.0,
        "passes_template": passes,
        "vcp_score": setup_score,
        "setup_engine": build_setup_engine_payload(setup_score=setup_score),
        "details": {"screeners": {"minervini": {"score": 1.0}}},
    }


def _row(db_session, symbol: str) -> ScanResult:
    return db_session.query(ScanResult).filter_by(scan_id="s1", symbol=symbol).one()


def _query(repo, field: str, *, minimum: float | None = None):
    conditions = () if minimum is None else (RangeFilter(field, min_value=minimum),)
    page = repo.query(
        "s1",
        QuerySpec(
            expression=FilterExpression(required_conditions=conditions),
            sort=SortSpec(field=field, order=SortOrder.DESC),
            page=PageSpec(page=1, per_page=50),
        ),
    )
    return [item.symbol for item in page.items], page.total


def test_persisted_rows_carry_a_slim_copy_and_keep_full_details(db_session, repo):
    repo.persist_orchestrator_results("s1", [("AAPL", _raw(90.0))])
    db_session.commit()

    row = _row(db_session, "AAPL")
    assert row.table_details["setup_engine"]["setup_score"] == 90.0
    assert row.table_details["vcp_score"] == 90.0
    assert "candidates" not in row.table_details["setup_engine"]
    assert "explain" not in row.table_details["setup_engine"]
    assert "details" not in row.table_details
    # The detail drawer and payload readers still get everything.
    assert "candidates" in row.details["setup_engine"]
    assert row.details["details"]["screeners"]["minervini"]["score"] == 1.0


def test_every_json_path_the_query_reads_survives_the_slim_copy():
    # A path the copy drops would read NULL on every row that has a copy.
    paths = [b.json_path for b in _FILTER_FIELD_RESOLVER.bindings.values() if b.json_path]
    paths.append(_FILTER_FIELD_RESOLVER.scan_mode_path)
    details: dict = {"details": {"screeners": {}}}
    for path in paths:
        node = details
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = "/".join(path)
    details["setup_engine"].update(candidates=[{}], explain={})

    slim = table_details(details)
    for path in paths:
        node = slim
        for key in path:
            node = node[key]
        assert node == "/".join(path)


def test_mixed_scan_reads_the_copy_where_present_and_details_where_null(
    db_session, repo
):
    repo.persist_orchestrator_results(
        "s1",
        [
            ("NEW", _raw(10.0, passes=False)),
            ("LOW", _raw(20.0)),
            ("OLD", _raw(70.0)),
        ],
    )
    db_session.commit()
    # A copy that disagrees with details shows which one the query read.
    new = _row(db_session, "NEW")
    new.table_details = {
        **new.table_details,
        "passes_template": True,
        "vcp_score": 90.0,
        "setup_engine": {**new.table_details["setup_engine"], "setup_score": 90.0},
    }
    # A row written before the column existed.
    _row(db_session, "OLD").table_details = None
    db_session.commit()

    assert _query(repo, "se_setup_score", minimum=50) == (["NEW", "OLD"], 2)
    assert _query(repo, "se_setup_score") == (["NEW", "OLD", "LOW"], 3)
    assert _query(repo, "vcp_score", minimum=50) == (["NEW", "OLD"], 2)
    assert repo.count_passed_by_scan_id("s1") == 3


def test_bulk_insert_derives_the_copy_from_the_details_it_writes(db_session, repo):
    repo.persist_orchestrator_results("s1", [("AAPL", _raw(10.0))])
    db_session.commit()
    # A direct upsert of details alone must not leave the old copy behind.
    repo.bulk_insert([{"scan_id": "s1", "symbol": "AAPL", "details": {"vcp_score": 90.0}}])
    db_session.commit()

    assert _query(repo, "vcp_score", minimum=50) == (["AAPL"], 1)


def test_text_jsonb_rejects_is_dropped_from_the_copy_only(db_session, repo, monkeypatch):
    # jsonb rejects these escapes. details is json, which stores them, but on
    # PostgreSQL -> and ->> fail on any details document that holds one.
    bad = {"NUL": "a\x00b", "HIGH": "\ud800", "LOW": "x\udc00"}
    clean = {"NUL": "ab", "HIGH": "", "LOW": "x"}
    repo.persist_orchestrator_results(
        "s1",
        [*((s, {**_raw(90.0), "note": text}) for s, text in bad.items()), ("OK", _raw(90.0))],
    )
    db_session.commit()
    copied_notes = lambda: {s: _row(db_session, s).table_details["note"] for s in bad}
    assert copied_notes() == clean

    # The IBD backfill rewrites every copy the same way.
    monkeypatch.setattr(
        repo,
        "_load_symbol_enrichment",
        lambda symbols, **_: {s: {"ibd_industry_group": "Semis", "ibd_group_rank": 1} for s in symbols},
    )
    repo.backfill_ibd_metadata_for_scan("s1")
    db_session.commit()
    db_session.expire_all()

    assert copied_notes() == clean
    assert _row(db_session, "NUL").table_details["ibd_industry_group"] == "Semis"
    assert {s: _row(db_session, s).details["note"] for s in bad} == bad
    # Every row reads its copy, so no query parses these rows' details.
    assert _query(repo, "vcp_score", minimum=50) == (["HIGH", "LOW", "NUL", "OK"], 4)


def test_migration_adds_the_nullable_column_on_the_single_head():
    spec = importlib.util.spec_from_file_location(MIGRATION.stem, MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE scan_results (id INTEGER PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO scan_results (id) VALUES (1)"))
        module.op = Operations(MigrationContext.configure(connection))
        module.upgrade()
        columns = {c["name"]: c for c in sa.inspect(connection).get_columns("scan_results")}
        existing = connection.execute(sa.text("SELECT table_details FROM scan_results")).scalar()
        module.downgrade()
        after_downgrade = {c["name"] for c in sa.inspect(connection).get_columns("scan_results")}

    assert columns["table_details"]["nullable"]
    assert existing is None  # no backfill: old rows read details
    assert "table_details" not in after_downgrade

    config = Config(str(BACKEND / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND / "alembic"))
    script = ScriptDirectory.from_config(config)
    assert module.down_revision == "20261221_0094"
    assert len(script.get_heads()) == 1
    assert module.revision in {rev.revision for rev in script.walk_revisions()}

"""Behavior tests for the scan_results (scan_id, symbol) uniqueness migration."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "20261206_0081_scan_results_unique_symbol.py"
)


def _load_migration():
    assert MIGRATION_PATH.exists(), "scan_results uniqueness migration is missing"
    spec = importlib.util.spec_from_file_location(MIGRATION_PATH.stem, MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(module, connection, operation: str) -> None:
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def _insert(connection, *rows: tuple[int, str, str, float]) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO scan_results (id, scan_id, symbol, composite_score) "
            "VALUES (:id, :scan_id, :symbol, :score)"
        ),
        [
            {"id": id_, "scan_id": scan_id, "symbol": symbol, "score": score}
            for id_, scan_id, symbol, score in rows
        ],
    )


@pytest.fixture
def engine():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    sa.Table(
        "scan_results",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("scan_id", sa.String(36), nullable=False),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("composite_score", sa.Float),
    )
    metadata.create_all(engine)
    return engine


def test_upgrade_keeps_the_newest_row_per_scan_symbol_then_enforces_it(engine):
    migration = _load_migration()
    with engine.begin() as connection:
        _insert(
            connection,
            (1, "s1", "AAPL", 10.0),
            (2, "s1", "MSFT", 20.0),
            (3, "s1", "AAPL", 30.0),
            (4, "s2", "AAPL", 40.0),
            (5, "s1", "AAPL", 25.0),
        )
        _run(migration, connection, "upgrade")

    with engine.begin() as connection:
        rows = connection.execute(
            sa.text("SELECT id, scan_id, symbol, composite_score FROM scan_results ORDER BY id")
        ).all()
    assert rows == [(2, "s1", "MSFT", 20.0), (4, "s2", "AAPL", 40.0), (5, "s1", "AAPL", 25.0)]

    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        _insert(connection, (6, "s1", "MSFT", 99.0))


def test_downgrade_drops_the_uniqueness_rule(engine):
    migration = _load_migration()
    with engine.begin() as connection:
        _run(migration, connection, "upgrade")
        _run(migration, connection, "downgrade")
        _insert(connection, (1, "s1", "AAPL", 10.0), (2, "s1", "AAPL", 20.0))

    with engine.begin() as connection:
        count = connection.execute(sa.text("SELECT COUNT(*) FROM scan_results")).scalar()
    assert count == 2

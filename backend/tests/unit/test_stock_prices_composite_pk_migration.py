"""Behavior tests for the stock_prices (symbol, date) primary key migration."""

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
    / "20261210_0087_stock_prices_composite_pk.py"
)
CREATED_AT = "2026-12-01 21:00:00"


def _load_migration():
    spec = importlib.util.spec_from_file_location(MIGRATION_PATH.stem, MIGRATION_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(module, connection, operation: str) -> None:
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def _insert(connection, *rows: tuple[str, str, float]) -> None:
    connection.execute(
        sa.text(
            "INSERT INTO stock_prices (symbol, date, close, created_at) "
            "VALUES (:symbol, :date, :close, :created_at)"
        ),
        [
            {"symbol": symbol, "date": day, "close": close, "created_at": CREATED_AT}
            for symbol, day, close in rows
        ],
    )


@pytest.fixture
def engine():
    # The pre-migration table as create_all built it, including ix_stock_prices_id.
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    sa.Table(
        "stock_prices",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True, index=True),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("date", sa.Date, nullable=False, index=True),
        sa.Column("close", sa.Float),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.UniqueConstraint("symbol", "date", name="uix_symbol_date"),
    )
    metadata.create_all(engine)
    with engine.begin() as connection:
        _insert(connection, ("AAPL", "2026-12-01", 10.0), ("MSFT", "2026-12-01", 20.0))
    return engine


def test_upgrade_keys_rows_by_symbol_and_date_and_keeps_created_at(engine):
    with engine.begin() as connection:
        _run(_load_migration(), connection, "upgrade")

    inspector = sa.inspect(engine)
    assert inspector.get_pk_constraint("stock_prices")["constrained_columns"] == ["symbol", "date"]
    assert "id" not in {column["name"] for column in inspector.get_columns("stock_prices")}
    assert [index["name"] for index in inspector.get_indexes("stock_prices")] == ["ix_stock_prices_date"]
    with engine.begin() as connection:
        rows = connection.execute(
            sa.text("SELECT symbol, date, close, created_at FROM stock_prices ORDER BY symbol")
        ).all()
    assert rows == [("AAPL", "2026-12-01", 10.0, CREATED_AT), ("MSFT", "2026-12-01", 20.0, CREATED_AT)]

    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        _insert(connection, ("AAPL", "2026-12-01", 99.0))


def test_downgrade_numbers_every_row_and_restores_the_unique_pair(engine):
    migration = _load_migration()
    with engine.begin() as connection:
        _run(migration, connection, "upgrade")
        _run(migration, connection, "downgrade")
        _insert(connection, ("NVDA", "2026-12-01", 30.0))

    with engine.begin() as connection:
        rows = connection.execute(sa.text("SELECT id, symbol FROM stock_prices ORDER BY id")).all()
    assert [symbol for _, symbol in rows] == ["AAPL", "MSFT", "NVDA"]
    assert len({id_ for id_, _ in rows}) == 3 and None not in {id_ for id_, _ in rows}
    assert sa.inspect(engine).get_pk_constraint("stock_prices")["constrained_columns"] == ["id"]

    with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
        _insert(connection, ("AAPL", "2026-12-01", 99.0))

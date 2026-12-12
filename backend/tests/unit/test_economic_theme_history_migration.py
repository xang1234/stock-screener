from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.models.theme_history import (
    EconomicThemeHistoryGeneration,
    EconomicThemeHistoryObservation,
)

MIGRATION_PATH = (
    Path(__file__).resolve().parents[2]
    / "alembic"
    / "versions"
    / "20261212_0089_economic_theme_history.py"
)


def _run(connection, operation: str) -> None:
    spec = importlib.util.spec_from_file_location(MIGRATION_PATH.stem, MIGRATION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def test_migration_matches_models_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    EconomicThemeHistoryGeneration.__table__.to_metadata(metadata)
    EconomicThemeHistoryObservation.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        _run(connection, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        _run(connection, "downgrade")
        remaining = sa.inspect(connection).get_table_names()

    assert diff == []
    assert not {
        "economic_theme_history_generations",
        "economic_theme_history_observations",
    } & set(remaining)

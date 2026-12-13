from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.models.theme_history import (
    EconomicThemeHistoryGap,
    EconomicThemeHistoryGeneration,
    EconomicThemeHistoryObservation,
)

VERSIONS = Path(__file__).resolve().parents[2] / "alembic" / "versions"
HISTORY = VERSIONS / "20261212_0089_economic_theme_history.py"
GAPS = VERSIONS / "20261213_0090_economic_theme_history_gaps.py"
HISTORY_TABLES = {
    "economic_theme_history_generations",
    "economic_theme_history_observations",
}


def _run(connection, path: Path, operation: str) -> None:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def _tables(connection) -> set[str]:
    return set(sa.inspect(connection).get_table_names())


def test_migrations_match_models_and_downgrade():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    for model in (
        EconomicThemeHistoryGeneration,
        EconomicThemeHistoryObservation,
        EconomicThemeHistoryGap,
    ):
        model.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        _run(connection, HISTORY, "upgrade")
        _run(connection, GAPS, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        _run(connection, GAPS, "downgrade")
        without_gaps = _tables(connection)
        _run(connection, HISTORY, "downgrade")
        remaining = _tables(connection)

    assert diff == []
    assert HISTORY_TABLES <= without_gaps
    assert "economic_theme_history_gaps" not in without_gaps
    assert not (HISTORY_TABLES | {"economic_theme_history_gaps"}) & remaining

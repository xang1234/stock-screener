from __future__ import annotations

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.models.theme_event import ThemeEvent

MIGRATION_PATH = (
    Path(__file__).resolve().parents[2] / "alembic" / "versions" / "20261212_0088_theme_events.py"
)


def _run(connection, operation: str) -> None:
    spec = importlib.util.spec_from_file_location(MIGRATION_PATH.stem, MIGRATION_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(MigrationContext.configure(connection))
    getattr(module, operation)()


def test_migration_matches_model_and_downgrades():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    ThemeEvent.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        _run(connection, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        indexes = {
            index["name"]: index["column_names"]
            for index in sa.inspect(connection).get_indexes("theme_events")
        }
        _run(connection, "downgrade")
        remaining = sa.inspect(connection).get_table_names()

    assert diff == []
    # The report reads whole session histories by session_id.
    assert indexes["ix_theme_events_session_id"] == ["session_id"]
    assert "theme_events" not in remaining

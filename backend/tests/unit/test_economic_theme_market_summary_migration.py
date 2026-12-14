from __future__ import annotations

import importlib.util
import io

import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.operations import Operations

from app.models.theme_history import (
    EconomicThemeHistoryGap,
    EconomicThemeHistoryGeneration,
    EconomicThemeHistoryObservation,
    EconomicThemeMarketSummary,
)
from tests.unit.test_economic_theme_history_migration import (
    GAPS,
    HISTORY,
    VERSIONS,
    _run,
    _tables,
)

SUMMARIES = VERSIONS / "20261214_0091_economic_theme_market_summaries.py"
TABLE = "economic_theme_market_summaries"


def test_migration_matches_the_model_and_downgrades_alone():
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    for model in (
        EconomicThemeHistoryGeneration,
        EconomicThemeHistoryObservation,
        EconomicThemeHistoryGap,
        EconomicThemeMarketSummary,
    ):
        model.__table__.to_metadata(metadata)
    with engine.begin() as connection:
        for path in (HISTORY, GAPS, SUMMARIES):
            _run(connection, path, "upgrade")
        diff = compare_metadata(MigrationContext.configure(connection), metadata)
        primary_key = sa.inspect(connection).get_pk_constraint(TABLE)["constrained_columns"]
        _run(connection, SUMMARIES, "downgrade")
        remaining = _tables(connection)

    assert diff == []
    assert primary_key == ["generation_id", "market", "economic_theme_id"]
    assert TABLE not in remaining
    assert "economic_theme_history_gaps" in remaining


def test_postgres_upgrade_makes_the_rows_append_only():
    buffer = io.StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer}
    )
    spec = importlib.util.spec_from_file_location(SUMMARIES.stem, SUMMARIES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = Operations(context)
    module.upgrade()

    assert (module.revision, module.down_revision) == ("20261214_0091", "20261213_0090")
    assert (
        f"CREATE TRIGGER {TABLE}_append_only BEFORE UPDATE OR DELETE ON {TABLE} "
        "FOR EACH ROW EXECUTE FUNCTION economic_runtime_reject_mutation()"
    ) in buffer.getvalue()

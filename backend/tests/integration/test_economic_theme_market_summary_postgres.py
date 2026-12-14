from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import delete, insert, text, update
from sqlalchemy.exc import DBAPIError

from app.database import engine
from app.models.theme_history import EconomicThemeMarketSummary
from tests.unit.test_economic_theme_history_migration import _run
from tests.unit.test_economic_theme_market_summary_migration import SUMMARIES, TABLE

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql",
    reason="requires the PostgreSQL append-only trigger",
)


def test_migrated_summary_rows_reject_update_and_delete():
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            connection.execute(text(f"DROP TABLE {TABLE}"))
            _run(connection, SUMMARIES, "upgrade")
            connection.execute(
                insert(EconomicThemeMarketSummary).values(
                    generation_id=uuid4(),
                    market="US",
                    economic_theme_id=uuid4(),
                    eligible_count=1,
                    priced_count=1,
                    single_stock=True,
                )
            )
            for statement in (
                update(EconomicThemeMarketSummary).values(reason="rewritten"),
                delete(EconomicThemeMarketSummary),
            ):
                savepoint = connection.begin_nested()
                with pytest.raises(DBAPIError, match="runtime_payload_immutable"):
                    connection.execute(statement)
                savepoint.rollback()
        finally:
            transaction.rollback()

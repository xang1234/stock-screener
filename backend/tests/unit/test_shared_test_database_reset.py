"""The shared test database fixture must rebuild after any DDL, even one command."""

from sqlalchemy import inspect

from app.database import Base, engine
from tests.conftest import _reset_test_database


def test_single_ddl_command_after_tracker_install_forces_schema_rebuild():
    if engine.dialect.name == "postgresql":
        # Reinstall the tracker so the epoch sequence is brand new, as on a fresh database.
        with engine.begin() as conn:
            conn.exec_driver_sql("DROP SCHEMA IF EXISTS pytest_meta CASCADE")
        _reset_test_database()

    table = Base.metadata.sorted_tables[-1]  # nothing references the last table
    with engine.begin() as conn:
        conn.exec_driver_sql(f'DROP TABLE "{table.name}"')

    _reset_test_database()

    assert inspect(engine).has_table(table.name)



def test_reset_removes_rows_written_after_a_reset_with_nothing_to_wipe():
    _reset_test_database()
    _reset_test_database()  # nothing written in between, so this wipe can be skipped
    with engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO stock_prices (symbol, date) VALUES ('AAPL', '2026-01-02')")

    _reset_test_database()

    with engine.begin() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM stock_prices").scalar() == 0

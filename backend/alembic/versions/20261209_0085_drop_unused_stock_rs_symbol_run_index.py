"""Drop ix_stock_rs_symbol_run: no query reads stock_rs_snapshots by symbol alone.

Every read filters on run_id (``MarketRsRepository``, ``market_rs_reader``,
``backtest_replay_service``), which the (run_id, symbol) primary key serves, so
the (symbol, run_id) index only costs disk and one more B-tree write per row of
every RS run.

Locking: DROP INDEX takes an ACCESS EXCLUSIVE lock on stock_rs_snapshots to the
end of the migration's transaction; the drop itself takes moments. The
downgrade rebuilds the index by reading every row under that lock.
"""

from __future__ import annotations

from alembic import op

revision = "20261209_0085"
down_revision = "20261209_0084"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_stock_rs_symbol_run")


def downgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_stock_rs_symbol_run "
        "ON stock_rs_snapshots (symbol, run_id)"
    )

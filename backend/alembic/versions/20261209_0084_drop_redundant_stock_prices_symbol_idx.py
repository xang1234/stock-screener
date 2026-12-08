"""Drop ix_stock_prices_symbol: uix_symbol_date (symbol, date) leads with symbol.

Every symbol lookup, with or without a date range or a date sort, can use the
unique index instead, so the single-column index only costs disk (138 MB on the
live database) and one more B-tree write per price bar.

Locking: DROP INDEX takes an ACCESS EXCLUSIVE lock on stock_prices to the end
of the migration's transaction; the drop itself takes moments. The downgrade
rebuilds the index by reading every row under that lock.
"""

from __future__ import annotations

from alembic import op

revision = "20261209_0084"
down_revision = "20261209_0083"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_stock_prices_symbol")


def downgrade() -> None:
    op.execute("CREATE INDEX IF NOT EXISTS ix_stock_prices_symbol ON stock_prices (symbol)")

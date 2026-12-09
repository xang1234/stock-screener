"""Make (symbol, date) the stock_prices primary key and drop the surrogate id.

No foreign key or query reads stock_prices.id; every lookup goes through
(symbol, date), which uix_symbol_date already kept unique. Promoting that pair
to the primary key drops the id B-tree (304 MB on the live database) and its
sequence. created_at stays: social theme confirmation reads it to exclude rows
stored after a run started.

On PostgreSQL, dropping id also drops stock_prices_pkey and the owned
stock_prices_id_seq. PostgreSQL cannot hand a unique constraint's index to a
primary key, so the (symbol, date) index is rebuilt.

Locking: on PostgreSQL every step takes an ACCESS EXCLUSIVE lock on
stock_prices to the end of the migration's transaction. The primary key build
reads every row under that lock: 13-18 s over two runs on 12M rows on
PostgreSQL 16. Dropping the column frees no heap space until the table is
rewritten. The downgrade rewrites the table to number every row, which took
100 s on the same 12M rows.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261210_0087"
down_revision = "20261210_0086"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # SQLite's rebuild would otherwise recreate this create_all index on the dropped id.
    op.execute("DROP INDEX IF EXISTS ix_stock_prices_id")
    # recreate="auto" emits plain ALTERs on PostgreSQL and rebuilds on SQLite.
    with op.batch_alter_table("stock_prices") as batch:
        batch.drop_column("id")
        batch.drop_constraint("uix_symbol_date", type_="unique")
        batch.create_primary_key("stock_prices_pkey", ["symbol", "date"])


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        # SERIAL numbers every existing row from the new sequence, so it is in sync.
        op.execute(
            "ALTER TABLE stock_prices "
            "DROP CONSTRAINT stock_prices_pkey, "
            "ADD CONSTRAINT uix_symbol_date UNIQUE (symbol, date), "
            "ADD COLUMN id SERIAL, "
            "ADD CONSTRAINT stock_prices_pkey PRIMARY KEY (id)"
        )
        return
    # SQLite numbers the copied rows through the INTEGER PRIMARY KEY rowid alias.
    with op.batch_alter_table("stock_prices", recreate="always") as batch:
        batch.drop_constraint("stock_prices_pkey", type_="primary")
        batch.add_column(sa.Column("id", sa.Integer(), nullable=False))
        batch.create_primary_key("stock_prices_pkey", ["id"])
        batch.create_unique_constraint("uix_symbol_date", ["symbol", "date"])

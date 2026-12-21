"""Store FINRA short-interest reports and SEC fails-to-deliver per symbol and settlement date.

Additive: two new tables nothing else reads. Rows are re-fetchable copies of
FINRA and SEC data, so the downgrade only drops them.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261221_0094"
down_revision = "20261221_0093"
branch_labels = None
depends_on = None

_SHORT = "short_interest_history"
_FTD = "sec_ftd_history"
_INDEXED_COLUMNS = ("id", "symbol", "settlement_date")
_COMPOSITE_INDEXES = {_SHORT: "idx_short_interest_symbol_date", _FTD: "idx_sec_ftd_symbol_date"}


def _updated_at() -> sa.Column:
    return sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now())


def upgrade() -> None:
    op.create_table(
        _SHORT,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("settlement_date", sa.Date(), nullable=False),
        sa.Column("short_interest", sa.BigInteger(), nullable=False),
        sa.Column("previous_short_interest", sa.BigInteger()),
        sa.Column("change_shares", sa.BigInteger()),
        sa.Column("change_pct", sa.Float()),
        sa.Column("avg_daily_volume", sa.BigInteger()),
        sa.Column("days_to_cover", sa.Float()),
        sa.Column("source", sa.String(32), nullable=False),
        _updated_at(),
        sa.UniqueConstraint("symbol", "settlement_date", name="uix_short_interest_symbol_date"),
    )
    op.create_table(
        _FTD,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("settlement_date", sa.Date(), nullable=False),
        sa.Column("cusip", sa.String(16)),
        sa.Column("quantity", sa.BigInteger(), nullable=False),
        sa.Column("price", sa.Float()),
        _updated_at(),
        sa.UniqueConstraint("symbol", "settlement_date", name="uix_sec_ftd_symbol_date"),
    )
    for table, composite in _COMPOSITE_INDEXES.items():
        for column in _INDEXED_COLUMNS:
            op.create_index(f"ix_{table}_{column}", table, [column])
        op.create_index(composite, table, ["symbol", "settlement_date"])


def downgrade() -> None:
    for table, composite in _COMPOSITE_INDEXES.items():
        op.drop_index(composite, table_name=table)
        for column in reversed(_INDEXED_COLUMNS):
            op.drop_index(f"ix_{table}_{column}", table_name=table)
        op.drop_table(table)

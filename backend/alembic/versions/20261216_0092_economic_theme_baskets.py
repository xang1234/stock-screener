"""Cache each theme's chained basket per market and session.

Additive: a new table no existing reader touches, with no foreign key, so
history, storage GC and publication rollback behave as before. Rows are a
recomputable cache, so unlike the history tables they may be rewritten.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261216_0092"
down_revision = "20261214_0091"
branch_labels = None
depends_on = None

_TABLE = "economic_theme_basket_sessions"
_INDEX = "ix_economic_theme_basket_sessions_market_session"


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column("economic_theme_id", sa.Uuid(), primary_key=True),
        sa.Column("market", sa.String(16), primary_key=True),
        sa.Column("calc_version", sa.String(40), primary_key=True),
        sa.Column("session_date", sa.Date(), primary_key=True),
        sa.Column("generation_id", sa.Uuid(), nullable=False),
        sa.Column("entry_date", sa.Date(), nullable=False),
        sa.Column("benchmark_symbol", sa.String(32), nullable=False),
        sa.Column("benchmark_close", sa.Float()),
        sa.Column("eligible_count", sa.Integer(), nullable=False),
        sa.Column("priced_count", sa.Integer(), nullable=False),
        sa.Column("segment_growth", sa.Float()),
        sa.Column("exit_growth", sa.Float()),
        sa.Column("reason", sa.String(64)),
        sa.Column("returns", sa.JSON(), nullable=False),
        sa.Column("breadth", sa.JSON(), nullable=False),
        sa.Column("breadth_change", sa.JSON(), nullable=False),
        sa.Column("scan_id", sa.String(64)),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(_INDEX, _TABLE, ["market", "calc_version", "session_date"])


def downgrade() -> None:
    op.drop_index(_INDEX, table_name=_TABLE)
    op.drop_table(_TABLE)

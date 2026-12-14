"""Persist each theme's per-market price summary at publication.

Additive: a new table no existing reader touches, with no foreign key to the
serving tables, so storage GC and publication rollback behave as before. On
PostgreSQL the rows are append-only through the existing
economic_runtime_reject_mutation trigger function.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261214_0091"
down_revision = "20261213_0090"
branch_labels = None
depends_on = None

_TABLE = "economic_theme_market_summaries"


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column("generation_id", sa.Uuid(), primary_key=True),
        sa.Column("market", sa.String(16), primary_key=True),
        sa.Column("economic_theme_id", sa.Uuid(), primary_key=True),
        sa.Column("as_of_date", sa.Date()),
        sa.Column("benchmark_symbol", sa.String(32)),
        sa.Column("eligible_count", sa.Integer(), nullable=False),
        sa.Column("priced_count", sa.Integer(), nullable=False),
        sa.Column("single_stock", sa.Boolean(), nullable=False),
        sa.Column("rel_return_5d", sa.Float()),
        sa.Column("rel_return_21d", sa.Float()),
        sa.Column("rel_return_63d", sa.Float()),
        sa.Column("median_rs_rating", sa.Float()),
        sa.Column("scan_id", sa.String(64)),
        sa.Column("scan_is_stale", sa.Boolean()),
        sa.Column("reason", sa.String(64)),
        sa.Column(
            "computed_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            f"CREATE TRIGGER {_TABLE}_append_only BEFORE UPDATE OR DELETE ON {_TABLE} "
            "FOR EACH ROW EXECUTE FUNCTION economic_runtime_reject_mutation()"
        )


def downgrade() -> None:
    op.drop_table(_TABLE)

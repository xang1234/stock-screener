"""Record theme history gaps that must outlive storage GC.

Additive: one new table with no foreign key to the serving tables, so GC can
prune a generation and its gap record stays. On PostgreSQL the rows are
append-only through the existing economic_runtime_reject_mutation trigger
function, like the other history tables.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261213_0090"
down_revision = "20261212_0089"
branch_labels = None
depends_on = None

_TABLE = "economic_theme_history_gaps"


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column("generation_id", sa.Uuid(), primary_key=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.String(120), nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("ix_economic_theme_history_gaps_published_at", _TABLE, ["published_at"])
    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            f"CREATE TRIGGER {_TABLE}_append_only BEFORE UPDATE OR DELETE ON {_TABLE} "
            "FOR EACH ROW EXECUTE FUNCTION economic_runtime_reject_mutation()"
        )


def downgrade() -> None:
    op.drop_index("ix_economic_theme_history_gaps_published_at", table_name=_TABLE)
    op.drop_table(_TABLE)

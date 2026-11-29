"""Store daily factor returns (Ken French for US) keyed by market and date."""

import sqlalchemy as sa

from alembic import op

revision = "20261129_0080"
down_revision = "20261124_0079"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "factor_returns",
        sa.Column("market", sa.String(8), primary_key=True),
        sa.Column("date", sa.Date(), primary_key=True),
        *(
            sa.Column(name, sa.Float())
            for name in ("mkt_rf", "smb", "smb3", "hml", "rmw", "cma", "mom", "rf")
        ),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("factor_returns")

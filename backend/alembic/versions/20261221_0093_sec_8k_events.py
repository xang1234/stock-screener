"""Store SEC Form 8-K filings classified into material-event types.

Additive: a new table nothing else reads. Rows are a re-fetchable copy of
EDGAR submissions data, so the downgrade only drops the table.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261221_0093"
down_revision = "20261216_0092"
branch_labels = None
depends_on = None

_TABLE = "sec_8k_events"
_INDEXED_COLUMNS = ("id", "symbol", "cik", "filed_date", "primary_event_type", "is_claimable")
_COMPOSITE_INDEX = "idx_sec_8k_symbol_filed"


def _json() -> sa.types.TypeEngine:
    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("symbol", sa.String(20), nullable=False),
        sa.Column("cik", sa.String(10), nullable=False),
        sa.Column("accession_number", sa.String(32), nullable=False),
        sa.Column("form", sa.String(16), nullable=False),
        sa.Column("filed_date", sa.Date(), nullable=False),
        sa.Column("report_date", sa.Date()),
        sa.Column("primary_document", sa.String(255)),
        sa.Column("filing_url", sa.String(512), nullable=False),
        sa.Column("item_codes", _json(), nullable=False),
        sa.Column("events", _json(), nullable=False),
        sa.Column("primary_event_type", sa.String(40), nullable=False),
        sa.Column("is_claimable", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint("symbol", "accession_number", name="uix_sec_8k_symbol_accession"),
    )
    for column in _INDEXED_COLUMNS:
        op.create_index(f"ix_{_TABLE}_{column}", _TABLE, [column])
    op.create_index(_COMPOSITE_INDEX, _TABLE, ["symbol", "filed_date"])


def downgrade() -> None:
    op.drop_index(_COMPOSITE_INDEX, table_name=_TABLE)
    for column in reversed(_INDEXED_COLUMNS):
        op.drop_index(f"ix_{_TABLE}_{column}", table_name=_TABLE)
    op.drop_table(_TABLE)

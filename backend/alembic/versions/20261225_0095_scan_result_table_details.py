"""Store scan results' table-level details apart from the setup payload.

Every JSON filter and sort over a manual scan's results read ``details``: a
``json`` document of ~45 kB per row, ~69% of it the setup engine's candidates,
that each expression re-parses per row. On 10k rows a sort took seconds and a
filtered page (count plus page) twice that. ``table_details`` is the same
document without the setup payload and screener breakdowns (the feature store's
``table_details()``, 20261011_0064), as ``jsonb``.

The column is added NULL and not backfilled: filling it would decompress every
historical row during the deploy. The query compiler reads ``details`` on each
row whose copy is NULL, so older scans and scans resumed across the deploy
still filter and sort on every row.

No expression indexes: these reads are already narrowed to one scan by
``scan_id``, so they evaluate at most one scan's rows.

Locking: a nullable ADD COLUMN with no default only updates the catalog, so the
ACCESS EXCLUSIVE lock it takes lasts milliseconds.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "20261225_0095"
down_revision = "20261221_0094"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "scan_results",
        sa.Column(
            "table_details",
            sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("scan_results", "table_details")

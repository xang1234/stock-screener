"""Add theme_events for economic theme measurement.

Additive: a new table that no existing reader touches. event_id is the
primary key, so a replayed client batch converges on one row per event.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "20261212_0088"
down_revision = "20261210_0087"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "theme_events",
        sa.Column("event_id", sa.Uuid(), primary_key=True),
        sa.Column("schema_version", sa.SmallInteger(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event", sa.String(24), nullable=False),
        sa.Column("surface", sa.String(16), nullable=False),
        sa.Column("assignment", sa.String(16), nullable=False),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("release", sa.String(40), nullable=False),
        sa.Column("environment", sa.String(16), nullable=False),
        sa.Column("device_key", sa.Uuid()),
        sa.Column("generation_id", sa.Uuid()),
        sa.Column("theme_id", sa.Uuid()),
        sa.Column("market", sa.String(8)),
        sa.Column("correlation_id", sa.Uuid()),
        sa.Column("reason", sa.String(24)),
        sa.Column("eligible_count", sa.Integer()),
        sa.Column("duration_ms", sa.Integer()),
    )
    op.create_index("ix_theme_events_occurred_at", "theme_events", ["occurred_at"])
    op.create_index("ix_theme_events_session_id", "theme_events", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_theme_events_session_id", table_name="theme_events")
    op.drop_index("ix_theme_events_occurred_at", table_name="theme_events")
    op.drop_table("theme_events")

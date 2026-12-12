"""Add point-in-time Economic Theme history.

Additive: two new tables no existing reader touches, with no foreign key to
the serving tables, so storage GC and publication rollback behave as before.
On PostgreSQL the rows are append-only through the existing
economic_runtime_reject_mutation trigger function; a DELETE passes only under
the economic GC setting.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "20261212_0089"
down_revision = "20261212_0088"
branch_labels = None
depends_on = None

_TABLES = ("economic_theme_history_generations", "economic_theme_history_observations")


def upgrade() -> None:
    op.create_table(
        "economic_theme_history_generations",
        sa.Column("generation_id", sa.Uuid(), primary_key=True),
        sa.Column("parent_generation_id", sa.Uuid()),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("authority_mode", sa.String(16), nullable=False),
        sa.Column("metrics_as_of", sa.DateTime(timezone=True)),
        sa.Column("metrics_formula_version", sa.String(120)),
        sa.Column("metrics_revision_id", sa.Uuid(), nullable=False),
        sa.Column("taxonomy_version_id", sa.Uuid(), nullable=False),
        sa.Column("manifest_hash", sa.String(128), nullable=False),
        sa.Column("bundle_hash", sa.String(128), nullable=False),
        sa.Column("ranking_cohorts", sa.JSON(), nullable=False),
        sa.Column("redirects", sa.JSON(), nullable=False),
        sa.Column("theme_count", sa.Integer(), nullable=False),
        sa.Column("capture_source", sa.String(16), nullable=False),
        sa.Column(
            "captured_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index(
        "ix_economic_theme_history_generations_published_at",
        "economic_theme_history_generations",
        ["published_at"],
    )
    op.create_table(
        "economic_theme_history_observations",
        sa.Column(
            "generation_id",
            sa.Uuid(),
            sa.ForeignKey(
                "economic_theme_history_generations.generation_id", ondelete="CASCADE"
            ),
            primary_key=True,
        ),
        sa.Column("economic_theme_id", sa.Uuid(), primary_key=True),
        sa.Column("display_name", sa.Text()),
        sa.Column("lifecycle", sa.String(40)),
        sa.Column("rankings", sa.JSON(), nullable=False),
        sa.Column("members", sa.JSON(), nullable=False),
        sa.Column("unresolved_exposure_count", sa.Integer(), nullable=False),
        sa.Column("source_refs", sa.JSON(), nullable=False),
        sa.Column("relationships", sa.JSON(), nullable=False),
    )
    op.create_index(
        "ix_economic_theme_history_observations_theme",
        "economic_theme_history_observations",
        ["economic_theme_id"],
    )
    if op.get_bind().dialect.name == "postgresql":
        for table in _TABLES:
            op.execute(
                f"CREATE TRIGGER {table}_append_only BEFORE UPDATE OR DELETE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION economic_runtime_reject_mutation()"
            )


def downgrade() -> None:
    op.drop_index(
        "ix_economic_theme_history_observations_theme",
        table_name="economic_theme_history_observations",
    )
    op.drop_table("economic_theme_history_observations")
    op.drop_index(
        "ix_economic_theme_history_generations_published_at",
        table_name="economic_theme_history_generations",
    )
    op.drop_table("economic_theme_history_generations")

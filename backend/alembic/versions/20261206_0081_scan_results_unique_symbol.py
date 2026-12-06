"""Keep one scan_results row per (scan_id, symbol).

A resumed bulk scan could re-scan symbols it had already stored, inserting a
second row for each. Drop all but the newest row of each pair, then enforce
the pair as unique so the repository can upsert onto it.
"""

from alembic import op

revision = "20261206_0081"
down_revision = "20261129_0080"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "DELETE FROM scan_results WHERE EXISTS ("
        "SELECT 1 FROM scan_results AS newer "
        "WHERE newer.scan_id = scan_results.scan_id "
        "AND newer.symbol = scan_results.symbol "
        "AND newer.id > scan_results.id)"
    )
    op.create_index(
        "uq_scan_results_scan_id_symbol",
        "scan_results",
        ["scan_id", "symbol"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("uq_scan_results_scan_id_symbol", table_name="scan_results")

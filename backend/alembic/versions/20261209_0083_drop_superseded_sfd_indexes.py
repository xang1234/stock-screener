"""Drop stock_feature_daily indexes that only pre-0066 runs can use.

Filters and sorts read the cheapest source every row of a run carries
(``SqlFeatureStoreRepository._require_run``): the hot typed columns
(20261013_0066), else ``table_details_json`` (20261011_0064), else
``details_json``. Every writer since 0066 fills all three, so:

* the ``details_json`` expression indexes (0021, 0028, 0057) serve only runs
  whose rows predate 0064;
* 0064's ``table_details_json`` indexes on the fields 0066 made typed columns
  serve only runs whose rows predate 0066;
* ``ix_stock_feature_daily_run_id`` repeats the primary key's leading column.

``scripts/prune_feature_runs.py --backfill-table-details`` gives older rows
every derived column, so their runs read the typed columns and keep using
indexes. Until it runs, those runs filter without one: same answers, slower.
Every index is still written on each snapshot insert, so dropping them saves
both disk and write time.

Kept: ``ix_sfd_run_action_state_survivor`` (opportunity counts read
``details_json``), 0064's indexes on fields with no typed column (typed runs
filter those on ``table_details_json``), 0066's ``ix_sfd_hot_*``, and the typed
``ix_sfd_run_rs_line_*`` indexes.

Locking: each DROP INDEX takes an ACCESS EXCLUSIVE lock on the table, held to
the end of the migration's transaction; the drops themselves take moments. The
downgrade rebuilds the ``details_json`` indexes by reading every row's
document, which on a large table takes minutes under that lock.
"""

from __future__ import annotations

from alembic import op

revision = "20261209_0083"
down_revision = "20261209_0082"
branch_labels = None
depends_on = None

_DETAILS_FIELDS = (
    "rs_rating",
    "minervini_score",
    "canslim_score",
    "stage",
    "eps_growth_qq",
    "volume_breakthrough_score",
    "ipo_score",
    "perf_week",
    "price_change_1d",
    "avg_dollar_volume",
    "ibd_group_rank",
    "resilience_score",
)
_TYPED_TABLE_DETAILS_FIELDS = (
    "rs_rating",
    "minervini_score",
    "canslim_score",
    "eps_growth_qq",
    "perf_week",
    "avg_dollar_volume",
)

# name -> (indexed columns, partial predicate), as the original revisions built them.
_INDEXES = {
    **{
        f"ix_sfd_run_{field}": (f"run_id, (CAST(details_json ->> '{field}' AS FLOAT))", None)
        for field in _DETAILS_FIELDS
    },
    "ix_sfd_run_correction_survivor": (
        "run_id, (lower(details_json ->> 'correction_survivor'))",
        None,
    ),
    **{
        f"ix_sfd_td_{field}": (
            f"run_id, (CAST(table_details_json ->> '{field}' AS FLOAT))",
            "table_details_json IS NOT NULL",
        )
        for field in _TYPED_TABLE_DETAILS_FIELDS
    },
    "ix_sfd_td_ibd_industry_group": (
        "run_id, ((table_details_json ->> 'ibd_industry_group'))",
        "table_details_json IS NOT NULL",
    ),
    "ix_stock_feature_daily_run_id": ("run_id", None),
}


def upgrade() -> None:
    for name in _INDEXES:
        op.execute(f"DROP INDEX IF EXISTS {name}")


def downgrade() -> None:
    postgres = op.get_bind().dialect.name == "postgresql"
    for name, (columns, predicate) in _INDEXES.items():
        # The expression indexes only ever existed on PostgreSQL.
        if not postgres and name != "ix_stock_feature_daily_run_id":
            continue
        where = f" WHERE {predicate}" if predicate else ""
        op.execute(
            f"CREATE INDEX IF NOT EXISTS {name} ON stock_feature_daily ({columns}){where}"
        )

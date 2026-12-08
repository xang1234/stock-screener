"""Let the economic storage GC delete immutable runtime rows.

The immutability triggers now pass a DELETE when the transaction has run
``SET LOCAL stockscanner.economic_gc = 'on'``. Every UPDATE, and every DELETE
without that setting, is rejected exactly as before.

It also indexes the two foreign keys into projection events that had none, so
deleting projection events does not seq-scan their referrers once per row.
"""

from alembic import op

revision = "20261209_0082"
down_revision = "20261206_0081"
branch_labels = None
depends_on = None

_GC_GUARD = """
  IF TG_OP = 'DELETE' AND current_setting('stockscanner.economic_gc', true) = 'on' THEN
    RETURN OLD;
  END IF;"""


def _trigger_functions(guard: str) -> str:
    return f"""
CREATE OR REPLACE FUNCTION economic_runtime_reject_mutation()
RETURNS trigger AS $$
BEGIN{guard}
  RAISE EXCEPTION 'runtime_payload_immutable';
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION economic_runtime_seal_once()
RETURNS trigger AS $$
BEGIN{guard}
  IF TG_OP = 'DELETE' OR OLD.status = 'sealed' THEN
    RAISE EXCEPTION 'sealed_payload_immutable';
  END IF;
  IF NEW.status <> 'sealed'
     OR NEW.semantic_hash IS NULL
     OR NEW.artifact_integrity_hash IS NULL
     OR NEW.sealed_at IS NULL
     OR (to_jsonb(NEW) - ARRAY['status','semantic_hash','artifact_integrity_hash','sealed_at']::text[])
        IS DISTINCT FROM
        (to_jsonb(OLD) - ARRAY['status','semantic_hash','artifact_integrity_hash','sealed_at']::text[]) THEN
    RAISE EXCEPTION 'runtime_payload_immutable';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION economic_runtime_guard_snapshot_child()
RETURNS trigger AS $$
DECLARE
  bundle_id uuid;
BEGIN{guard}
  bundle_id := CASE WHEN TG_OP = 'DELETE'
                    THEN OLD.reader_snapshot_bundle_id
                    ELSE NEW.reader_snapshot_bundle_id END;
  IF EXISTS (
    SELECT 1 FROM economic_reader_snapshot_bundles
    WHERE id = bundle_id AND status = 'sealed'
    FOR KEY SHARE
  ) THEN
    RAISE EXCEPTION 'sealed_payload_immutable';
  END IF;
  RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
END;
$$ LANGUAGE plpgsql;
"""


_FK_INDEXES = (
    (
        "ix_economic_projection_checkpoints_event_id",
        "economic_taxonomy_projection_checkpoints",
    ),
    (
        "ix_economic_social_assoc_rev_projection_event_id",
        "economic_social_association_revisions",
    ),
)


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_trigger_functions(_GC_GUARD))
    for index_name, table in _FK_INDEXES:
        op.execute(
            f"CREATE INDEX IF NOT EXISTS {index_name} ON {table} (projection_event_id)"
        )


def downgrade() -> None:
    for index_name, _table in _FK_INDEXES:
        op.execute(f"DROP INDEX IF EXISTS {index_name}")
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_trigger_functions(""))

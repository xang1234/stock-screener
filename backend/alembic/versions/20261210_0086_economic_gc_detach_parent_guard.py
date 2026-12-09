"""Let the economic storage GC detach kept generations from pruned parents.

Under ``SET LOCAL stockscanner.economic_gc = 'on'`` the append-only trigger now
passes an UPDATE of economic_serving_generations that only sets
expected_parent_generation_id to NULL. Every other UPDATE, on that table or any
other table the function guards, is rejected exactly as before.
"""

from alembic import op

revision = "20261210_0086"
down_revision = "20261209_0085"
branch_labels = None
depends_on = None

_GC_DELETE = """
  IF TG_OP = 'DELETE' AND current_setting('stockscanner.economic_gc', true) = 'on' THEN
    RETURN OLD;
  END IF;"""

# to_jsonb, not NEW.<column>: other guarded tables lack the column, and
# PL/pgSQL resolves every field in the condition before evaluating it.
_GC_DETACH_PARENT = """
  IF TG_OP = 'UPDATE'
     AND TG_TABLE_NAME = 'economic_serving_generations'
     AND current_setting('stockscanner.economic_gc', true) = 'on'
     AND to_jsonb(NEW) ->> 'expected_parent_generation_id' IS NULL
     AND (to_jsonb(NEW) - 'expected_parent_generation_id')
         = (to_jsonb(OLD) - 'expected_parent_generation_id') THEN
    RETURN NEW;
  END IF;"""


def _reject_mutation(guards: str) -> str:
    return f"""
CREATE OR REPLACE FUNCTION economic_runtime_reject_mutation()
RETURNS trigger AS $$
BEGIN{guards}
  RAISE EXCEPTION 'runtime_payload_immutable';
END;
$$ LANGUAGE plpgsql;
"""


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_reject_mutation(_GC_DELETE + _GC_DETACH_PARENT))


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute(_reject_mutation(_GC_DELETE))

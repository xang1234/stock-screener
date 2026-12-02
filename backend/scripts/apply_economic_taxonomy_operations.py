"""Apply a reviewed plan of Economic Taxonomy operations.

The plan is a JSON list. Each entry has ``kind`` (merge, retire or rename), a
non-empty ``reason``, and exactly the payload fields ``preview_operation``
reads for that kind. The whole plan is validated before any database work.
Both modes run the same sequence and stop at the first failure. Without
``--apply`` the whole sequence runs in one transaction that is rolled back, so
each op sees the ops before it. With ``--apply`` each op commits on its own.
An op whose effect the processing head already has is skipped, so a rerun
after a partial failure converges.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FIELDS = {
    "merge": ("source_theme_id", "target_theme_id"),
    "retire": ("theme_id",),
    "rename": ("theme_id", "display_name"),
}
WRITABLE_MODES = {"shadow", "dual", "economic"}


class OperationFailed(Exception):
    pass


def _op_problems(op: Any, max_name: int) -> list[str]:
    if not isinstance(op, dict):
        return [f"must be a JSON object; got {op!r}"]
    kind = op.get("kind")
    if not isinstance(kind, str) or kind not in FIELDS:
        return [f"kind must be one of {sorted(FIELDS)}; got {kind!r}"]
    fields = ("kind", "reason", *FIELDS[kind])
    problems = []
    if unknown := sorted(set(op) - set(fields)):
        problems.append(f"unknown field(s) {unknown}")
    for name in fields[1:]:
        value = op.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be a non-empty string")
        elif name.endswith("theme_id"):
            try:
                UUID(value)
            except ValueError:
                problems.append(f"{name} is not a UUID")
        elif name == "display_name" and len(value.strip()) > max_name:
            problems.append(f"display_name is longer than {max_name} characters")
    return problems


def load_plan(path: Path) -> list[dict[str, Any]]:
    from app.models.economic_taxonomy import EconomicThemeRevision

    ops = json.loads(path.read_text())
    if not isinstance(ops, list) or not ops:
        raise ValueError("plan must be a non-empty JSON list")
    max_name = EconomicThemeRevision.__table__.c.display_name.type.length
    problems = [
        f"op {index}: {problem}"
        for index, op in enumerate(ops, 1)
        for problem in _op_problems(op, max_name)
    ]
    if problems:
        raise ValueError("invalid plan, nothing was run:\n  " + "\n  ".join(problems))
    return ops


def reviewer_principal(config, actor: str | None, credential: str | None):
    from app.domain.economic_taxonomy.contracts import AdminPrincipal

    actor = (actor or "").strip()
    if not actor:
        raise ValueError("--actor or TAXONOMY_ACTOR is required")
    # Versions made by system: subjects inherit the benchmark anchor; a
    # reviewed operation must create a new one.
    if actor.lower().startswith("system:"):
        raise ValueError("--actor must not use the reserved 'system:' prefix")
    if not config.admin_api_key:
        raise RuntimeError("admin_identity_not_configured")
    if not credential or not hmac.compare_digest(credential, config.admin_api_key):
        raise PermissionError("admin_authentication_failed")
    return AdminPrincipal(
        subject=actor,
        auth_method="admin_api_key",
        roles=frozenset({"taxonomy:review"}),
    )


def _effect_present(session, head_id: UUID, payload: dict[str, Any]) -> bool:
    from app.models.economic_taxonomy import (
        EconomicThemeRedirect,
        EconomicThemeRevision,
    )

    kind = payload["operation_kind"]
    if kind == "merge":
        source = UUID(payload["source_theme_id"])
        redirect = session.get(EconomicThemeRedirect, (head_id, source))
        if redirect is None:
            return False
        revision = session.get(EconomicThemeRevision, (head_id, source))
        if (
            redirect.target_theme_id == UUID(payload["target_theme_id"])
            and revision is not None
            and revision.lifecycle == "retired"
        ):
            return True
        # Apply would add a second redirect for the source, which it cannot.
        raise OperationFailed(
            f"merge_partially_applied: the head already redirects {source} to "
            f"{redirect.target_theme_id} with source lifecycle "
            f"{revision.lifecycle if revision else None!r}; resolve it by hand"
        )
    revision = session.get(EconomicThemeRevision, (head_id, UUID(payload["theme_id"])))
    if revision is None:
        return False
    if kind == "retire":
        return revision.lifecycle == "retired"
    return revision.display_name == payload["display_name"].strip()


def run_op(session, op, *, principal, epoch: int) -> tuple[str, str]:
    from app.services.economic_taxonomy_fence import producer_write
    from app.services.economic_taxonomy_operations import (
        EconomicTaxonomyOperationService,
    )

    payload = {k: v for k, v in op.items() if k not in {"kind", "reason"}}
    payload["operation_kind"] = op["kind"]
    service = EconomicTaxonomyOperationService(session)
    # Hold the authority row from the skip check through apply, so the
    # processor cannot move the head between preview and apply.
    with producer_write(
        session, expected_epoch=epoch, allowed_modes=WRITABLE_MODES
    ) as authority:
        if _effect_present(session, authority.processing_taxonomy_version_id, payload):
            return "skipped", "(already present)"
        preview = service.preview_operation(
            payload, principal=principal, expected_epoch=epoch
        )
        if preview.validation_errors:
            raise OperationFailed("; ".join(preview.validation_errors))
        applied = service.apply_operation(
            preview.preview_id,
            principal=principal,
            reason=op["reason"],
            expected_epoch=epoch,
        )
    return "applied", f"(processing head revision {applied.processing_head_revision})"


def run_plan(session_factory, ops, *, principal, apply: bool, out=print) -> int:
    from sqlalchemy.exc import IntegrityError

    from app.models.economic_taxonomy_runtime import TaxonomyAuthority
    from app.services.economic_taxonomy_fence import TaxonomyWriteRejected

    counts = {"applied": 0, "skipped": 0, "failed": 0}
    with session_factory() as session:
        authority = session.get(TaxonomyAuthority, 1)
        if authority is None or authority.processing_taxonomy_version_id is None:
            out("STOP: processing_taxonomy_head_missing")
            return 1
        epoch = authority.authority_epoch
        for index, op in enumerate(ops, 1):
            label = f"[{index}/{len(ops)}] {op['kind']}"
            try:
                status, detail = run_op(session, op, principal=principal, epoch=epoch)
            except (
                OperationFailed,
                ValueError,
                KeyError,
                TaxonomyWriteRejected,
                IntegrityError,
            ) as exc:
                counts["failed"] += 1
                out(f"{label}: FAILED {type(exc).__name__}: {exc}")
                session.rollback()
                if not apply:
                    done = "nothing was written"
                elif index == 1:
                    done = "no ops committed"
                else:
                    done = f"ops 1..{index - 1} are committed"
                out(f"STOP at op {index}: {done}; fix it and rerun")
                break
            counts[status] += 1
            out(f"{label}: {status} {detail}")
            if apply:
                session.commit()
        would_be = session.get(TaxonomyAuthority, 1).processing_head_revision
        session.rollback()  # discards the dry run; a no-op after --apply commits
        head = session.get(TaxonomyAuthority, 1).processing_head_revision
    mode = "apply" if apply else "dry-run (rolled back)"
    suffix = f" (would be {would_be})" if would_be != head else ""
    out(
        f"{mode}: applied={counts['applied']} skipped={counts['skipped']} "
        f"failed={counts['failed']} processing_head_revision={head}{suffix}"
    )
    return 1 if counts["failed"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--actor", default=os.environ.get("TAXONOMY_ACTOR"))
    parser.add_argument(
        "--apply", action="store_true", help="Commit each op. Default is a dry run."
    )
    args = parser.parse_args(argv)

    from app.config import settings
    from app.database import SessionLocal

    try:
        ops = load_plan(args.plan)
        principal = reviewer_principal(
            settings, args.actor, os.environ.get("TAXONOMY_ADMIN_KEY")
        )
    except (OSError, ValueError, PermissionError, RuntimeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 2
    return run_plan(SessionLocal, ops, principal=principal, apply=args.apply)


if __name__ == "__main__":
    raise SystemExit(main())

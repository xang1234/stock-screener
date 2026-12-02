from __future__ import annotations

import json
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.config import settings
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import EconomicThemeRedirect, EconomicThemeRevision
from app.models.economic_taxonomy_runtime import (
    TaxonomyAuthority,
    TaxonomyOperationRequest,
)
from scripts.apply_economic_taxonomy_operations import main

KEY = "test-admin-key"


def _seed(db_session, monkeypatch, *, half_merged=False):
    monkeypatch.setattr(settings, "admin_api_key", KEY)
    monkeypatch.setenv("TAXONOMY_ADMIN_KEY", KEY)
    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.create_draft(actor="test:seed", reason="script fixture")
    created = [
        repo.create_theme(
            draft.id,
            display_name=name,
            definition=f"{name} exposure.",
            mechanism=f"{name} demand",
            lifecycle="established",
            lifecycle_policy_version="lifecycle-v1",
        ).id
        for name in ("AI", "AI Compute", "Shipping")
    ]
    if half_merged:
        repo.add_theme_redirect(
            draft.id,
            source_theme_id=created[1],
            target_theme_id=created[0],
            actor="test:seed",
            reason="redirect without the retire",
        )
    sealed = repo.seal_draft(draft.id)
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="dual",
            processing_taxonomy_version_id=sealed.id,
            processing_head_revision=4,
            authority_epoch=8,
            writes_fenced=False,
            semantic_invalidation_revision=0,
            rollback_state="ready",
        )
    )
    db_session.commit()
    return created


@pytest.fixture
def themes(db_session, monkeypatch):
    return _seed(db_session, monkeypatch)


def _plan(tmp_path, ops):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(ops))
    return str(path)


def _merge_and_retire(themes):
    ai, compute, shipping = themes
    return [
        {
            "kind": "merge",
            "source_theme_id": str(compute),
            "target_theme_id": str(ai),
            "reason": "AI Compute duplicates AI.",
        },
        {"kind": "retire", "theme_id": str(shipping), "reason": "No evidence."},
    ]


def _head(db_session):
    db_session.expire_all()
    authority = db_session.get(TaxonomyAuthority, 1)
    return authority.processing_head_revision, authority.processing_taxonomy_version_id


def test_dry_run_previews_every_op_and_changes_nothing(
    db_session, themes, tmp_path, capsys
):
    before = _head(db_session)

    code = main(["--plan", _plan(tmp_path, _merge_and_retire(themes)), "--actor", "admin:alice"])

    out = capsys.readouterr().out
    assert code == 0
    assert "[1/2] merge: applied" in out
    assert "[2/2] retire: applied" in out
    assert "dry-run (rolled back): applied=2 skipped=0 failed=0" in out
    assert _head(db_session) == before
    assert db_session.scalar(select(func.count(TaxonomyOperationRequest.id))) == 0


def test_apply_merges_and_retires_then_rerun_skips(db_session, themes, tmp_path, capsys):
    ai, compute, shipping = themes
    plan = _plan(tmp_path, _merge_and_retire(themes))

    assert main(["--plan", plan, "--actor", "admin:alice", "--apply"]) == 0
    revision, head_id = _head(db_session)
    assert revision == 6
    redirect = db_session.get(EconomicThemeRedirect, (head_id, compute))
    assert redirect.target_theme_id == ai
    assert db_session.get(EconomicThemeRevision, (head_id, compute)).lifecycle == "retired"
    assert db_session.get(EconomicThemeRevision, (head_id, shipping)).lifecycle == "retired"
    requests = db_session.scalars(select(TaxonomyOperationRequest)).all()
    assert {r.actor_subject for r in requests} == {"admin:alice"}
    capsys.readouterr()

    assert main(["--plan", plan, "--actor", "admin:alice", "--apply"]) == 0

    out = capsys.readouterr().out
    assert "apply: applied=0 skipped=2 failed=0 processing_head_revision=6" in out
    assert _head(db_session) == (6, head_id)


def test_apply_stops_at_first_failure_and_rerun_converges(
    db_session, themes, tmp_path, capsys
):
    ai, _compute, shipping = themes
    retire = {"kind": "retire", "theme_id": str(shipping), "reason": "No evidence."}
    rename = {"kind": "rename", "theme_id": str(ai), "display_name": "AI Infra", "reason": "Name."}
    broken = {"kind": "retire", "theme_id": str(uuid4()), "reason": "Typo."}

    assert main(["--plan", _plan(tmp_path, [retire, broken, rename]), "--actor", "admin:alice", "--apply"]) == 1

    out = capsys.readouterr().out
    assert "[2/3] retire: FAILED" in out and "theme_revision_not_found" in out
    assert "STOP at op 2: ops 1..1 are committed" in out
    assert "[3/3]" not in out
    revision, head_id = _head(db_session)
    assert revision == 5
    assert db_session.get(EconomicThemeRevision, (head_id, ai)).display_name == "AI"

    assert main(["--plan", _plan(tmp_path, [retire, rename]), "--actor", "admin:alice", "--apply"]) == 0

    out = capsys.readouterr().out
    assert "[1/2] retire: skipped" in out
    assert "apply: applied=1 skipped=1 failed=0 processing_head_revision=6" in out


def test_dry_run_failure_after_a_simulated_op_writes_nothing(
    db_session, themes, tmp_path, capsys
):
    merge, retire = _merge_and_retire(themes)
    broken = {"kind": "retire", "theme_id": str(uuid4()), "reason": "Typo."}

    assert main(["--plan", _plan(tmp_path, [merge, broken, retire]), "--actor", "admin:alice"]) == 1

    out = capsys.readouterr().out
    assert "STOP at op 2: nothing was written" in out
    assert "dry-run (rolled back): applied=1 skipped=0 failed=1 processing_head_revision=4" in out
    assert _head(db_session)[0] == 4
    assert db_session.scalar(select(func.count(TaxonomyOperationRequest.id))) == 0


@pytest.mark.parametrize(
    ("actor", "key"),
    [
        ("system:economic-taxonomy-refresh", KEY),
        (" system:economic-taxonomy-refresh", KEY),
        ("System:Refresh", KEY),
        ("   ", KEY),
        ("admin:alice", "wrong"),
    ],
)
def test_refuses_system_actor_and_bad_admin_key(
    db_session, themes, tmp_path, monkeypatch, actor, key
):
    monkeypatch.setenv("TAXONOMY_ADMIN_KEY", key)
    plan = _plan(tmp_path, _merge_and_retire(themes))

    assert main(["--plan", plan, "--actor", actor, "--apply"]) == 2
    assert _head(db_session)[0] == 4


def test_invalid_plan_lists_every_problem_and_touches_nothing(
    db_session, themes, tmp_path, capsys
):
    ai, compute, shipping = themes
    ops = [
        {"kind": "retire", "theme_id": str(shipping), "reason": "Valid first op."},
        {
            "kind": "retire",
            "theme_id": str(compute),
            "lifecycle_policy_version": "v9",
            "reason": "Unknown field.",
        },
        {"kind": "facet_correction", "theme_id": str(ai), "reason": "Unsupported."},
        {"kind": "rename", "theme_id": str(ai), "display_name": "   ", "reason": "Blank."},
        {"kind": "rename", "theme_id": str(ai), "display_name": "x" * 241, "reason": "Long."},
        {"kind": "merge", "source_theme_id": 7, "target_theme_id": "nope", "reason": "Types."},
        {"kind": ["merge"], "reason": "Unhashable kind."},
        "merge",
    ]

    assert main(["--plan", _plan(tmp_path, ops), "--actor", "admin:alice", "--apply"]) == 2

    err = capsys.readouterr().err
    assert "op 2: unknown field(s) ['lifecycle_policy_version']" in err
    assert "op 3: kind must be one of ['merge', 'rename', 'retire']" in err
    assert "op 4: display_name must be a non-empty string" in err
    assert "op 5: display_name is longer than 240 characters" in err
    assert "op 6: source_theme_id must be a non-empty string" in err
    assert "op 6: target_theme_id is not a UUID" in err
    assert "op 7: kind must be one of" in err
    assert "op 8: must be a JSON object" in err
    assert "op 1" not in err
    assert _head(db_session)[0] == 4
    assert db_session.scalar(select(func.count(TaxonomyOperationRequest.id))) == 0


@pytest.mark.parametrize("contents", [None, "{not json", "[]"])
def test_unreadable_plan_exits_2_without_traceback(
    db_session, themes, tmp_path, capsys, contents
):
    path = tmp_path / "plan.json"
    if contents is not None:
        path.write_text(contents)

    assert main(["--plan", str(path), "--actor", "admin:alice"]) == 2
    assert capsys.readouterr().err.startswith("STOP:")


def test_first_op_failure_says_no_ops_committed(db_session, themes, tmp_path, capsys):
    broken = {"kind": "retire", "theme_id": str(uuid4()), "reason": "Typo."}

    assert main(["--plan", _plan(tmp_path, [broken]), "--actor", "admin:alice", "--apply"]) == 1
    assert "STOP at op 1: no ops committed" in capsys.readouterr().out


def test_dry_run_reports_the_rolled_back_head(db_session, themes, tmp_path, capsys):
    assert main(["--plan", _plan(tmp_path, _merge_and_retire(themes)), "--actor", "admin:alice"]) == 0
    assert "processing_head_revision=4 (would be 6)" in capsys.readouterr().out


def test_rename_rerun_skips_when_only_whitespace_differs(
    db_session, themes, tmp_path, capsys
):
    rename = {"kind": "rename", "theme_id": str(themes[0]), "display_name": " AI Infra ", "reason": "Name."}
    plan = _plan(tmp_path, [rename])

    assert main(["--plan", plan, "--actor", "admin:alice", "--apply"]) == 0
    capsys.readouterr()
    assert main(["--plan", plan, "--actor", "admin:alice", "--apply"]) == 0
    assert "applied=0 skipped=1" in capsys.readouterr().out
    assert _head(db_session)[0] == 5


def test_merge_runs_when_source_is_only_retired(db_session, themes, tmp_path, capsys):
    ai, compute, _shipping = themes
    retire = {"kind": "retire", "theme_id": str(compute), "reason": "Retired first."}
    merge = _merge_and_retire(themes)[0]

    assert main(["--plan", _plan(tmp_path, [retire, merge]), "--actor", "admin:alice", "--apply"]) == 0

    assert "applied=2 skipped=0" in capsys.readouterr().out
    _revision, head_id = _head(db_session)
    assert db_session.get(EconomicThemeRedirect, (head_id, compute)).target_theme_id == ai


def test_merge_with_redirect_but_active_source_fails_clearly(
    db_session, monkeypatch, tmp_path, capsys
):
    themes = _seed(db_session, monkeypatch, half_merged=True)

    assert main(["--plan", _plan(tmp_path, _merge_and_retire(themes)[:1]), "--actor", "admin:alice", "--apply"]) == 1

    out = capsys.readouterr().out
    assert "[1/1] merge: FAILED OperationFailed: merge_partially_applied" in out
    assert _head(db_session)[0] == 4


def test_a_merge_into_an_already_merged_theme_is_refused(
    db_session, themes, tmp_path, capsys
):
    ai, compute, shipping = themes
    first = {"kind": "merge", "source_theme_id": str(compute), "target_theme_id": str(ai), "reason": "Duplicate."}
    onto_retired = {"kind": "merge", "source_theme_id": str(shipping), "target_theme_id": str(compute), "reason": "Duplicate."}

    assert main(["--plan", _plan(tmp_path, [first, onto_retired]), "--actor", "admin:alice", "--apply"]) == 1

    out = capsys.readouterr().out
    assert "merge_target_retired" in out
    _revision, head_id = _head(db_session)
    assert db_session.get(EconomicThemeRedirect, (head_id, shipping)) is None

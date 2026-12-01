from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import select

from app.domain.economic_taxonomy.contracts import AdminPrincipal
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import EconomicTheme, EconomicThemeRevision
from app.models.economic_taxonomy_runtime import (
    GenerationInputManifest,
    InterpretationSet,
    TaxonomyAuthority,
    TaxonomySourceRevisionLog,
)
from app.services.economic_taxonomy_operations import EconomicTaxonomyOperationService
from app.services.economic_theme_lifecycle_service import (
    EconomicThemeLifecycleService,
    LifecycleRoot,
    LifecycleTheme,
)
from app.services.economic_theme_observation_service import (
    EconomicThemeObservationService,
    ObservationFact,
)
from app.tasks.economic_taxonomy_tasks import classify_dirty_revisions

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=timezone.utc)
SYSTEM = AdminPrincipal(
    subject="system:economic-taxonomy-refresh",
    auth_method="service_principal",
    roles=frozenset({"taxonomy:review"}),
)


def _root(*, days=0, family=None):
    return LifecycleRoot(
        source_family_id=family or uuid4(), available_at=NOW - timedelta(days=days)
    )


def test_provisional_requires_roots_families_dates_and_breadth():
    family_a = uuid4()
    family_b = uuid4()
    eligible = LifecycleTheme(
        theme_id=uuid4(),
        state="provisional",
        roots=(
            _root(days=1, family=family_a),
            _root(days=2, family=family_a),
            _root(days=3, family=family_b),
        ),
        accepted_constituent_security_ids=frozenset({11, 12}),
    )
    no_breadth = LifecycleTheme(
        theme_id=uuid4(),
        state="provisional",
        roots=eligible.roots,
    )

    assert EconomicThemeLifecycleService.evaluate(eligible, as_of=NOW).state == (
        "established"
    )
    assert EconomicThemeLifecycleService.evaluate(no_breadth, as_of=NOW).state == (
        "provisional"
    )


def test_authenticated_breadth_assertion_can_establish_provisional_theme():
    family_a = uuid4()
    family_b = uuid4()
    theme = LifecycleTheme(
        theme_id=uuid4(),
        state="provisional",
        roots=(
            _root(days=1, family=family_a),
            _root(days=2, family=family_a),
            _root(days=3, family=family_b),
        ),
        reviewed_multi_security_breadth=True,
        breadth_assertion_actor="admin:alice",
    )

    assert EconomicThemeLifecycleService.evaluate(theme, as_of=NOW).state == (
        "established"
    )


def test_reactivated_theme_can_become_dormant_again_without_losing_timestamp():
    family_a = uuid4()
    family_b = uuid4()
    initial = LifecycleTheme(
        theme_id=uuid4(),
        state="established",
        roots=(),
    )
    dormant = EconomicThemeLifecycleService.evaluate(initial, as_of=NOW)
    reactivation_input = LifecycleTheme(
        theme_id=initial.theme_id,
        state=dormant.state,
        roots=(
            LifecycleRoot(family_a, NOW + timedelta(days=8)),
            LifecycleRoot(family_b, NOW + timedelta(days=9)),
        ),
    )
    reactivated = EconomicThemeLifecycleService.evaluate(
        reactivation_input, as_of=NOW + timedelta(days=9)
    )
    dormant_again = EconomicThemeLifecycleService.evaluate(
        LifecycleTheme(
            theme_id=initial.theme_id,
            state=reactivated.state,
            roots=(),
            reactivated_at=reactivated.reactivated_at,
        ),
        as_of=NOW + timedelta(days=100),
    )

    assert [dormant.state, reactivated.state, dormant_again.state] == [
        "dormant",
        "reactivated",
        "dormant",
    ]
    assert dormant_again.reactivated_at == reactivated.reactivated_at


def test_established_themes_never_retire_and_operator_retirement_sticks():
    retired = LifecycleTheme(theme_id=uuid4(), state="retired", roots=())
    established = LifecycleTheme(theme_id=uuid4(), state="established", roots=())

    assert EconomicThemeLifecycleService.evaluate(retired, as_of=NOW).state == "retired"
    assert EconomicThemeLifecycleService.evaluate(established, as_of=NOW).state != (
        "retired"
    )


def test_propose_lifecycle_snapshot_advances_processing_not_serving(db_session):
    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.create_draft(actor="test:author", reason="lifecycle fixture")
    theme = repo.create_theme(
        draft.id,
        display_name="AI Memory",
        definition="Memory exposed to AI demand.",
        mechanism="AI server memory demand",
        lifecycle="provisional",
        lifecycle_policy_version="lifecycle-v1",
    )
    taxonomy = repo.seal_draft(draft.id)
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="shadow",
            processing_taxonomy_version_id=taxonomy.id,
            processing_head_revision=2,
            authority_epoch=4,
            writes_fenced=False,
            semantic_invalidation_revision=0,
            rollback_state="ready",
        )
    )
    db_session.commit()
    family_a = uuid4()
    family_b = uuid4()
    lifecycle_input = LifecycleTheme(
        theme_id=theme.id,
        state="provisional",
        roots=(
            _root(days=1, family=family_a),
            _root(days=2, family=family_a),
            _root(days=3, family=family_b),
        ),
        accepted_constituent_security_ids=frozenset({1, 2}),
    )
    principal = AdminPrincipal(
        subject="system:economic-taxonomy-refresh",
        auth_method="service_principal",
        roles=frozenset({"taxonomy:review"}),
    )

    result = EconomicThemeLifecycleService(db_session).propose_lifecycle_snapshot(
        themes=[lifecycle_input],
        as_of=NOW,
        principal=principal,
        expected_epoch=4,
    )
    db_session.commit()

    authority = db_session.get(TaxonomyAuthority, 1)
    revision = db_session.get(
        EconomicThemeRevision, (result.taxonomy_version_id, theme.id)
    )
    dirty = db_session.scalar(select(TaxonomySourceRevisionLog))
    assert result.transition_count == 1
    assert revision.lifecycle == "established"
    assert revision.lifecycle_policy_version == "economic-lifecycle-v2"
    assert authority.processing_taxonomy_version_id == result.taxonomy_version_id
    assert authority.serving_generation_id is None
    assert dirty.revision_kind == "lifecycle_change"


def _seed(db_session, *names_and_lifecycles, created_days_ago=40):
    repo = EconomicTaxonomyRepository(db_session)
    draft = repo.create_draft(actor="test:author", reason="lifecycle fixture")
    ids = {}
    for name, lifecycle in names_and_lifecycles:
        ids[name] = repo.create_theme(
            draft.id,
            display_name=name,
            definition=f"{name} exposure.",
            mechanism=f"{name} demand",
            lifecycle=lifecycle,
            lifecycle_policy_version="lifecycle-v1",
        ).id
        db_session.get(EconomicTheme, ids[name]).created_at = NOW - timedelta(
            days=created_days_ago
        )
    taxonomy = repo.seal_draft(draft.id)
    manifest = GenerationInputManifest(
        status="unsealed",
        semantic_invalidation_revision=0,
        committed_revision_tuples=[],
        selections=[],
        created_by="test:publisher",
    )
    db_session.add(manifest)
    db_session.flush()
    manifest.seal(semantic_hash="manifest", artifact_integrity_hash="artifact")
    interpretation = InterpretationSet(
        status="unsealed",
        generation_input_manifest_id=manifest.id,
        created_by="test:publisher",
    )
    db_session.add(interpretation)
    db_session.flush()
    interpretation.seal(
        semantic_hash="interpretation", artifact_integrity_hash="artifact"
    )
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="dual",
            processing_taxonomy_version_id=taxonomy.id,
            processing_head_revision=2,
            authority_epoch=4,
            writes_fenced=False,
            semantic_invalidation_revision=0,
            rollback_state="ready",
        )
    )
    db_session.commit()
    return ids, interpretation.id


def _published_roots(monkeypatch, roots):
    facts = [
        ObservationFact(
            observation_id=uuid4(),
            claim_assignment_id=uuid4(),
            economic_theme_id=theme_id,
            observation_kind="primary",
            evidence_channel="fundamental",
            source_family_id=uuid4(),
            available_at=available_at,
            payload={"direct_root": True},
        )
        for theme_id, available_at in roots
    ]
    monkeypatch.setattr(
        EconomicThemeObservationService,
        "_observations_for_set",
        staticmethod(lambda *_args: facts),
    )


def _run_lifecycle(db_session, interpretation_id, *, as_of):
    result = EconomicThemeLifecycleService(db_session).propose_lifecycle_snapshot(
        as_of=as_of,
        principal=SYSTEM,
        expected_epoch=4,
        interpretation_set_id=interpretation_id,
    )
    db_session.commit()
    return result


def _lifecycles(db_session, ids):
    head = db_session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
    return {
        name: db_session.get(EconomicThemeRevision, (head, theme_id)).lifecycle
        for name, theme_id in ids.items()
    }


def test_lifecycle_run_retires_provisional_themes_without_a_recent_root(
    db_session, monkeypatch
):
    ids, interpretation_id = _seed(
        db_session,
        ("Stale", "provisional"),
        ("Fresh", "provisional"),
        ("Caught Up", "provisional"),
        ("Unpublished", "provisional"),
        ("Established", "established"),
    )
    # A catch-up claim about an old post: the theme is new, its evidence is not.
    db_session.get(EconomicTheme, ids["Caught Up"]).created_at = NOW - timedelta(
        days=2
    )
    # Created after the serving generation, so none of its roots are published.
    db_session.get(EconomicTheme, ids["Unpublished"]).created_at = NOW - timedelta(
        days=5
    )
    db_session.commit()
    _published_roots(
        monkeypatch,
        [
            (ids["Stale"], NOW - timedelta(days=31)),
            (ids["Fresh"], NOW - timedelta(days=29)),
            (ids["Caught Up"], NOW - timedelta(days=45)),
            (ids["Established"], NOW - timedelta(days=31)),
        ],
    )

    first = _run_lifecycle(db_session, interpretation_id, as_of=NOW)
    head_after_first = db_session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
    rerun = _run_lifecycle(db_session, interpretation_id, as_of=NOW)

    assert first.transition_count == 2
    assert _lifecycles(db_session, ids) == {
        "Stale": "retired",
        "Fresh": "provisional",
        "Caught Up": "retired",
        "Unpublished": "provisional",
        "Established": "established",
    }
    retired = db_session.get(EconomicThemeRevision, (head_after_first, ids["Stale"]))
    assert retired.lifecycle_policy_version == "economic-lifecycle-v2"
    # Automatic publication holds on structural revisions, not on retirements.
    dirty = db_session.scalars(select(TaxonomySourceRevisionLog)).all()
    assert len(dirty) == 2
    assert classify_dirty_revisions(dirty).held_revision_ids == ()
    assert rerun.transition_count == 0
    assert (
        db_session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
        == head_after_first
    )


def test_new_root_revives_an_automatically_retired_theme_but_not_an_operator_retired_one(
    db_session, monkeypatch
):
    ids, interpretation_id = _seed(
        db_session, ("Automatic", "provisional"), ("Operator", "provisional")
    )
    _published_roots(
        monkeypatch,
        [
            (ids["Automatic"], NOW - timedelta(days=31)),
            (ids["Operator"], NOW - timedelta(days=31)),
        ],
    )
    _run_lifecycle(db_session, interpretation_id, as_of=NOW)
    # The operator confirms one automatic retirement.
    operator = AdminPrincipal(
        subject="admin:alice",
        auth_method="admin_api_key",
        roles=frozenset({"taxonomy:review"}),
    )
    operations = EconomicTaxonomyOperationService(db_session)
    preview = operations.preview_operation(
        {"operation_kind": "retire", "theme_id": str(ids["Operator"])},
        principal=operator,
        expected_epoch=4,
    )
    operations.apply_operation(
        preview.preview_id,
        principal=operator,
        reason="Not an economic theme.",
        expected_epoch=4,
    )
    db_session.commit()
    retired = _lifecycles(db_session, ids)

    later = NOW + timedelta(days=10)
    _published_roots(
        monkeypatch,
        [
            (ids["Automatic"], later - timedelta(days=1)),
            (ids["Operator"], later - timedelta(days=1)),
        ],
    )
    revival = _run_lifecycle(db_session, interpretation_id, as_of=later)

    assert retired == {"Automatic": "retired", "Operator": "retired"}
    assert revival.transition_count == 1
    assert _lifecycles(db_session, ids) == {
        "Automatic": "provisional",
        "Operator": "retired",
    }

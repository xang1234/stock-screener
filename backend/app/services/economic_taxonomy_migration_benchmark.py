"""Run the benchmark's reviewed-migration cases and label the rows they write.

Some benchmark cases test reviewed legacy migration and Social reconciliation,
not the LLM processor. This runs their inputs through the real migration and
Social adapter services, then labels only the rows the case created, in the
fixture's own label vocabulary.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from app.infra.db.models.social_analysis import (
    EconomicSocialAssociation,
    EconomicSocialAssociationRevision,
    EconomicSocialAssociationSource,
    SocialThemeAssociation,
)
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import (
    EconomicThemeRevision,
    LegacyClaimAllocation,
    LegacyDestinationMapping,
    LegacyIdentityDisposition,
)
from app.models.economic_taxonomy_runtime import TaxonomyAuthority, TaxonomyMigrationRun
from app.models.stock_universe import StockUniverse
from app.models.theme import ThemeCluster
from app.services.economic_social_taxonomy_adapter import EconomicSocialTaxonomyAdapter
from app.services.economic_taxonomy_benchmark_export import (
    PRINCIPAL,
    CaseOutcome,
    ThemeRow,
    _theme_labels,
    collect_labels,
    read_scenario_inputs,
)
from app.services.economic_taxonomy_migration import EconomicTaxonomyMigrationService
from app.services.social_theme_projection_service import POLICY as SOCIAL_POLICY
from app.tasks.economic_taxonomy_tasks import POLICY_BUNDLE_VERSION
from app.utils.file_hashing import canonical_json_sha256

MIGRATION_POLICY_VERSION = "legacy-to-economic-v1"
LIFECYCLE_POLICY_VERSION = "lifecycle-v1"


@dataclass(frozen=True, slots=True)
class MigrationScenario:
    name: str
    themes: Mapping[str, Mapping[str, str]]  # alias -> display_name, definition, mechanism
    steps: tuple[Mapping[str, Any], ...]  # each run by _STEPS[step["kind"]]


@dataclass(frozen=True, slots=True)
class AllocationRow:
    allocation_key: str
    theme_id: UUID
    row_id: UUID


@dataclass(frozen=True, slots=True)
class ReviewedIdentity:
    alias: str
    current_claims: frozenset[tuple[str, str]]  # (kind, key), from the sealed manifest
    allocated: frozenset[tuple[str, str]]
    row_id: UUID  # its LegacyIdentityDisposition


@dataclass(frozen=True, slots=True)
class BridgeRow:
    legacy_alias: str
    row_id: UUID


@dataclass(frozen=True, slots=True)
class MembershipRow:
    alias: str
    association_id: UUID
    theme_id: UUID
    state: str  # of its latest revision
    live: bool
    revision_id: UUID
    bridges: tuple[BridgeRow, ...]  # its legacy_association sources


@dataclass(frozen=True, slots=True)
class MigrationRows:
    themes: tuple[ThemeRow, ...]  # the case's draft themes, in creation order
    destinations: tuple[tuple[UUID, UUID], ...]  # (theme id, mapping row id)
    allocations: tuple[AllocationRow, ...]
    reviewed: tuple[ReviewedIdentity, ...]
    memberships: tuple[MembershipRow, ...]


@dataclass(frozen=True, slots=True)
class MigrationCaseRun:
    outcome: CaseOutcome
    evidence: dict[str, Any]  # the case's draft taxonomy, label -> row ids


@dataclass(slots=True)
class _Case:
    """The ids one case's run created, keyed by scenario alias."""

    name: str
    epoch: int
    taxonomy_version_id: UUID
    themes: dict[str, UUID]
    identities: dict[str, int] = field(default_factory=dict)  # -> theme cluster id
    runs: list[UUID] = field(default_factory=list)
    legacy: dict[str, int] = field(default_factory=dict)  # -> SocialThemeAssociation id
    memberships: dict[str, UUID] = field(default_factory=dict)  # -> association id


def _legacy_cluster(session, case: _Case, alias: str, name: str) -> int:
    # Namespaced so a live clone's clusters never collide with the case's.
    cluster = ThemeCluster(
        name=name,
        display_name=name,
        canonical_key=f"benchmark:{case.name}:{alias}",
        pipeline="technical",
    )
    session.add(cluster)
    session.flush()
    return cluster.id


def _claim(allocation_key: str) -> dict[str, str]:
    # ponytail: a scenario key's prefix names its kind, as in "mention:petroleum".
    return {
        "allocation_kind": allocation_key.partition(":")[0],
        "allocation_key": allocation_key,
    }


def _migration_review(session, case: _Case, step: Mapping[str, Any]) -> None:
    for identity in step["identities"]:
        case.identities[identity["alias"]] = _legacy_cluster(
            session, case, identity["alias"], identity["cluster_name"]
        )
    service = EconomicTaxonomyMigrationService(
        session, principal=PRINCIPAL, expected_epoch=case.epoch
    )
    run = service.build_migration(
        {
            "taxonomy_version_id": str(case.taxonomy_version_id),
            "migration_policy_version": MIGRATION_POLICY_VERSION,
            "policy_bundle": {"economic_taxonomy": POLICY_BUNDLE_VERSION},
            "legacy_identities": [
                {
                    "legacy_theme_cluster_id": case.identities[identity["alias"]],
                    "source_hash": canonical_json_sha256(identity),
                    "current_claims": [_claim(key) for key in identity["claims"]],
                }
                for identity in step["identities"]
            ],
        }
    )
    case.runs.append(run.id)
    for decision in step["decisions"]:
        service.review_disposition(
            run.id,
            case.identities[decision["identity"]],
            disposition=decision["disposition"],
            destination_theme_ids=[case.themes[alias] for alias in decision["destinations"]],
            allocations=[
                {**_claim(key), "destination_theme_id": str(case.themes[alias])}
                for key, alias in decision.get("allocations", {}).items()
            ],
            reason=decision["reason"],
        )


def _social_projection(session, case: _Case, step: Mapping[str, Any]) -> None:
    symbol, market = step["security"]["symbol"], step["security"]["market"]
    security = session.scalar(select(StockUniverse).where(StockUniverse.symbol == symbol))
    if security is None:
        security = StockUniverse(symbol=symbol, market=market, is_active=True)
        session.add(security)
        session.flush()
    now = datetime.now(timezone.utc)
    for legacy in step["legacy_associations"]:
        row = SocialThemeAssociation(
            theme_cluster_id=_legacy_cluster(
                session, case, legacy["alias"], legacy["cluster_name"]
            ),
            market=market,
            canonical_symbol=symbol,
            state=legacy["state"],
            origin="social",
            decision_owner=legacy["decision_owner"],
            evidence_work_ids=[],
            policy_version=SOCIAL_POLICY,
            version=1,
            first_seen_at=now,
            accepted_at=now if legacy["state"] == "accepted" else None,
            updated_at=now,
        )
        session.add(row)
        session.flush()
        case.legacy[legacy["alias"]] = row.id
    adapter = EconomicSocialTaxonomyAdapter(session)
    for membership in step["memberships"]:
        result = adapter.project_legacy_associations(
            economic_theme_id=case.themes[membership["theme"]],
            security_id=security.id,
            legacy_association_ids=tuple(
                case.legacy[alias] for alias in membership["legacy_associations"]
            ),
        )
        case.memberships[membership["alias"]] = result.association_id


_STEPS: dict[str, Callable[[Any, _Case, Mapping[str, Any]], None]] = {
    "migration_review": _migration_review,
    "social_projection": _social_projection,
}


def load_migration_scenarios(path: Path) -> dict[str, MigrationScenario]:
    """Parse migration benchmark inputs, refusing outcome labels and unknown step kinds."""

    scenarios: dict[str, MigrationScenario] = {}
    for case in read_scenario_inputs(path)["cases"]:
        steps = tuple(case["steps"])
        if case["name"] in scenarios or any(step["kind"] not in _STEPS for step in steps):
            raise ValueError(f"duplicate benchmark case or unknown step kind: {case['name']}")
        scenarios[case["name"]] = MigrationScenario(case["name"], dict(case["themes"]), steps)
    return scenarios


def _read_rows(session, case: _Case) -> MigrationRows:
    clusters = {cluster_id: alias for alias, cluster_id in case.identities.items()}
    names = dict(
        session.execute(
            select(EconomicThemeRevision.theme_id, EconomicThemeRevision.display_name).where(
                EconomicThemeRevision.taxonomy_version_id == case.taxonomy_version_id
            )
        ).all()
    )

    def in_case(model):
        return select(model).where(
            model.taxonomy_version_id == case.taxonomy_version_id,
            model.legacy_theme_cluster_id.in_(tuple(clusters)),
        )

    allocations = session.scalars(in_case(LegacyClaimAllocation)).all()
    claims = {
        identity["legacy_theme_cluster_id"]: frozenset(
            (claim["allocation_kind"], claim["allocation_key"])
            for claim in identity["current_claims"]
        )
        for run_id in case.runs
        for identity in session.get(TaxonomyMigrationRun, run_id).dataset_manifest[
            "legacy_identities"
        ]
    }
    legacy_aliases = {row_id: alias for alias, row_id in case.legacy.items()}
    memberships = []
    for alias, association_id in case.memberships.items():
        revision = session.scalar(
            select(EconomicSocialAssociationRevision)
            .where(EconomicSocialAssociationRevision.association_id == association_id)
            .order_by(EconomicSocialAssociationRevision.revision_number.desc())
            .limit(1)
        )
        bridges = session.scalars(
            select(EconomicSocialAssociationSource).where(
                EconomicSocialAssociationSource.association_id == association_id,
                EconomicSocialAssociationSource.source_kind == "legacy_association",
            )
        )
        memberships.append(
            MembershipRow(
                alias,
                association_id,
                session.get(EconomicSocialAssociation, association_id).economic_theme_id,
                revision.state,
                revision.live,
                revision.id,
                tuple(
                    BridgeRow(legacy_aliases[row.legacy_association_id], row.id)
                    for row in bridges
                ),
            )
        )
    return MigrationRows(
        # The case's creation order, so a second same-name theme reads "-duplicate".
        themes=tuple(ThemeRow(theme_id, names[theme_id]) for theme_id in case.themes.values()),
        destinations=tuple(
            (row.destination_theme_id, row.logical_row_id)
            for row in session.scalars(in_case(LegacyDestinationMapping))
        ),
        allocations=tuple(
            AllocationRow(row.allocation_key, row.destination_theme_id, row.logical_row_id)
            for row in allocations
        ),
        reviewed=tuple(
            ReviewedIdentity(
                clusters[row.legacy_theme_cluster_id],
                claims[row.legacy_theme_cluster_id],
                frozenset(
                    (allocation.allocation_kind, allocation.allocation_key)
                    for allocation in allocations
                    if allocation.legacy_theme_cluster_id == row.legacy_theme_cluster_id
                ),
                row.logical_row_id,
            )
            for row in session.scalars(in_case(LegacyIdentityDisposition))
        ),
        memberships=tuple(memberships),
    )


_Label = tuple[str, UUID]


def _identities(rows: MigrationRows, themes: Mapping[UUID, str]) -> Iterator[_Label]:
    for theme_id, row_id in rows.destinations:
        yield themes[theme_id], row_id
    for membership in rows.memberships:
        yield themes[membership.theme_id], membership.association_id


def _assignments(rows: MigrationRows, themes: Mapping[UUID, str]) -> Iterator[_Label]:
    for row in rows.allocations:
        yield f"{row.allocation_key}->{themes[row.theme_id]}", row.row_id
    for membership in rows.memberships:
        theme = themes[membership.theme_id]
        for bridge in membership.bridges:
            yield f"social:legacy-{bridge.legacy_alias}->{theme}", bridge.row_id
        yield f"social:{membership.alias}->{membership.state}", membership.revision_id


def _interpretation_selections(rows: MigrationRows, _themes) -> Iterator[_Label]:
    for identity in rows.reviewed:
        if identity.current_claims and identity.allocated >= identity.current_claims:
            yield f"legacy:{identity.alias}->allocation:reviewed", identity.row_id
    for membership in rows.memberships:
        if membership.live and membership.state == "accepted":
            for bridge in membership.bridges:
                yield f"social:association-{bridge.legacy_alias}", bridge.row_id
        if membership.state == "conflict_review_required":
            yield "social:conflict-review-required", membership.revision_id


# One rule per CaseOutcome field. Migration and Social reconciliation write no
# theme relationships and retract nothing.
_RULES: dict[str, Callable[[MigrationRows, Mapping[UUID, str]], Iterable[_Label]]] = {
    "identities": _identities,
    "relationships": lambda _rows, _themes: (),
    "assignments": _assignments,
    "interpretation_selections": _interpretation_selections,
    "retractions": lambda _rows, _themes: (),
}


def run_migration_case(session_factory, scenario: MigrationScenario) -> MigrationCaseRun:
    """Run each step through the migration or Social adapter service, then label.

    The case builds its own draft taxonomy, so it never reads the benchmark
    anchor. Each legacy cluster it creates is new, so a second run on the same
    database fails on the cluster's unique key instead of labeling old rows.
    """

    with session_factory() as session:
        repository = EconomicTaxonomyRepository(session)
        draft = repository.create_draft(
            actor=PRINCIPAL.subject, reason=f"benchmark migration case {scenario.name}"
        )
        case = _Case(
            name=scenario.name,
            epoch=session.get(TaxonomyAuthority, 1).authority_epoch,
            taxonomy_version_id=draft.id,
            themes={
                alias: repository.create_theme(
                    draft.id,
                    **theme,
                    lifecycle="established",
                    lifecycle_policy_version=LIFECYCLE_POLICY_VERSION,
                    actor=PRINCIPAL.subject,
                ).id
                for alias, theme in scenario.themes.items()
            },
        )
        for step in scenario.steps:
            _STEPS[step["kind"]](session, case, step)
        session.commit()
        rows = _read_rows(session, case)
    labels = collect_labels(_RULES, rows, _theme_labels(rows.themes))
    outcome = CaseOutcome(**{category: list(found) for category, found in labels.items()})
    evidence = {"taxonomy_version_id": str(case.taxonomy_version_id), "labels": labels}
    return MigrationCaseRun(outcome, evidence)

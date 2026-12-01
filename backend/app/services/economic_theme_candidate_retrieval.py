"""Bounded candidate generation for semantic theme resolution."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.models.economic_taxonomy import (
    EconomicThemeAlias,
    EconomicThemeFacet,
    EconomicThemeRelationship,
    EconomicThemeRevision,
)
from app.models.economic_taxonomy_runtime import (
    ClaimAssignment,
    ThemeConstituentExposure,
)
from app.services.economic_theme_resolution import SHORTLIST_SIZE

RETRIEVAL_LIMIT = 20


@dataclass(frozen=True, slots=True)
class RetrievedThemeCandidate:
    theme_id: UUID
    display_name: str
    definition: str
    mechanism: str
    lifecycle: str
    normalized_facets: dict[str, str]
    aliases: tuple[str, ...]
    score: float
    retrieval_reasons: tuple[str, ...]


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _names(text: str, name: str) -> bool:
    return bool(name) and (
        re.search(rf"(?<![a-z0-9]){re.escape(name.casefold())}(?![a-z0-9])", text)
        is not None
    )


def retrieve_candidates(
    session: Session,
    *,
    taxonomy_version_id: UUID,
    proposed: Mapping,
    limit: int = RETRIEVAL_LIMIT,
) -> list[RetrievedThemeCandidate]:
    """Retrieve candidates without making an identity decision."""

    bounded_limit = max(1, min(int(limit), RETRIEVAL_LIMIT))
    # A retired theme is never a candidate; a merged one's matches go to its target.
    live = EconomicTaxonomyRepository(session).live_theme_targets(taxonomy_version_id)
    revisions = session.scalars(
        select(EconomicThemeRevision).where(
            EconomicThemeRevision.taxonomy_version_id == taxonomy_version_id
        )
    ).all()
    aliases: dict[UUID, list[str]] = defaultdict(list)
    for row in session.scalars(
        select(EconomicThemeAlias).where(
            EconomicThemeAlias.taxonomy_version_id == taxonomy_version_id
        )
    ):
        aliases[row.theme_id].append(row.alias)
    facets: dict[UUID, dict[str, str]] = defaultdict(dict)
    for row in session.scalars(
        select(EconomicThemeFacet).where(
            EconomicThemeFacet.taxonomy_version_id == taxonomy_version_id
        )
    ):
        facets[row.theme_id][row.dimension_key] = row.normalized_value

    proposed_tokens = _tokens(str(proposed.get("display_name") or ""))
    proposed_facets = {
        str(key): str(value)
        for key, value in (proposed.get("normalized_facets") or {}).items()
    }
    proposed_security_ids = {
        row.get("security_id")
        for row in proposed.get("securities") or []
        if isinstance(row, Mapping) and isinstance(row.get("security_id"), int)
    }
    constituent_theme_ids: set[UUID] = set()
    if proposed_security_ids:
        constituent_theme_ids.update(
            session.scalars(
                select(ClaimAssignment.economic_theme_id)
                .join(
                    ThemeConstituentExposure,
                    ThemeConstituentExposure.claim_assignment_id == ClaimAssignment.id,
                )
                .where(ThemeConstituentExposure.security_id.in_(proposed_security_ids))
            ).all()
        )

    scored: dict[UUID, tuple[float, set[str]]] = {}
    revision_by_id = {row.theme_id: row for row in revisions}
    for revision in revisions:
        reasons: set[str] = set()
        score = 0.0
        names = [revision.display_name, *aliases[revision.theme_id]]
        for index, name in enumerate(names):
            name_tokens = _tokens(name)
            overlap = len(proposed_tokens & name_tokens)
            if overlap:
                score += overlap / max(len(proposed_tokens | name_tokens), 1)
                reasons.add("name" if index == 0 else "alias")
            if proposed_tokens and proposed_tokens == name_tokens:
                score += 4.0
        facet_matches = sum(
            facets[revision.theme_id].get(key) == value
            for key, value in proposed_facets.items()
        )
        if facet_matches:
            score += 2.0 * facet_matches
            reasons.add("facet")
        if revision.theme_id in constituent_theme_ids:
            score += 1.5
            reasons.add("constituent")
        target = live.get(revision.theme_id)
        if reasons and target is not None:
            old_score, old_reasons = scored.get(target, (0.0, set()))
            scored[target] = (max(old_score, score), old_reasons | reasons)

    direct_ids = set(scored)
    if direct_ids:
        for relationship in session.scalars(
            select(EconomicThemeRelationship).where(
                EconomicThemeRelationship.taxonomy_version_id == taxonomy_version_id
            )
        ):
            source = live.get(relationship.source_theme_id)
            target = live.get(relationship.target_theme_id)
            if source in direct_ids:
                neighbor = target
            elif target in direct_ids:
                neighbor = source
            else:
                continue
            if neighbor is not None and source != target:
                old_score, old_reasons = scored.get(neighbor, (0.0, set()))
                scored[neighbor] = (max(old_score, 0.25), old_reasons | {"graph"})

    # A theme the claim's evidence names is shortlisted for the resolver. It adds
    # no score and no graph neighbors; deterministic_candidates() drops the rows
    # this adds, so the deterministic pass sees the same list as before.
    evidence = "\n".join(
        str(span) for span in proposed.get("evidence_spans") or []
    ).casefold()
    for revision in revisions:
        target = live.get(revision.theme_id)
        if evidence and target is not None and _names(evidence, revision.display_name):
            score, reasons = scored.get(target, (0.0, set()))
            scored[target] = (score, reasons | {"evidence"})

    ordered = sorted(
        scored.items(),
        key=lambda item: (
            -item[1][0],
            revision_by_id[item[0]].display_name.casefold(),
            str(item[0]),
        ),
    )
    ordered = ordered[:bounded_limit] + [
        item for item in ordered[bounded_limit:] if "evidence" in item[1][1]
    ]
    return [
        RetrievedThemeCandidate(
            theme_id=theme_id,
            display_name=revision_by_id[theme_id].display_name,
            definition=revision_by_id[theme_id].definition,
            mechanism=revision_by_id[theme_id].mechanism,
            lifecycle=revision_by_id[theme_id].lifecycle,
            normalized_facets=dict(facets[theme_id]),
            aliases=tuple(sorted(aliases[theme_id], key=str.casefold)),
            score=score,
            retrieval_reasons=tuple(sorted(reasons)),
        )
        for theme_id, (score, reasons) in ordered
    ]


def deterministic_candidates(
    retrieved: list[RetrievedThemeCandidate],
) -> list[RetrievedThemeCandidate]:
    """The ranked list the deterministic pass read before evidence tagging."""

    return [
        row
        for row in retrieved[:RETRIEVAL_LIMIT]
        if row.retrieval_reasons != ("evidence",)
    ]


def shortlist(
    retrieved: list[RetrievedThemeCandidate],
) -> tuple[RetrievedThemeCandidate, ...]:
    """The resolver's candidates: themes the claim's evidence names, then the best retrieved."""

    named = [row for row in retrieved if "evidence" in row.retrieval_reasons]
    rest = [row for row in retrieved if "evidence" not in row.retrieval_reasons]
    # ponytail: evidence-named themes come first and the list stops at 8, so
    # each one the evidence names displaces the lowest-ranked retrieved theme.
    # The answer schema allows refs c1..c8 only.
    return tuple((named + rest)[:SHORTLIST_SIZE])

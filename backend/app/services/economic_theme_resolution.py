"""Semantic resolution of a proposed theme relative to retrieved identities."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

# What the resolver provider may decide about one claim.
RESOLVE_OUTCOMES = ("equivalent", "specialization", "broader", "distinct", "ambiguous")
_TARGETED_OUTCOMES = frozenset({"equivalent", "specialization", "broader"})
SHORTLIST_SIZE = 8


def _closed(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


RESOLVE_ANSWER_SCHEMA = _closed(
    {
        "decisions": {
            "type": "array",
            "items": _closed(
                {
                    "claim_ref": {"type": "string"},
                    "outcome": {"type": "string", "enum": list(RESOLVE_OUTCOMES)},
                    "target_ref": {
                        "type": "string",
                        "enum": [
                            "none",
                            *(f"c{index}" for index in range(1, SHORTLIST_SIZE + 1)),
                        ],
                    },
                    "evidence_spans": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string"},
                }
            ),
        }
    }
)


class InvalidResolution(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ResolutionCandidate:
    theme_id: UUID
    display_name: str
    definition: str
    mechanism: str
    normalized_facets: dict[str, str]
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    outcome: str
    target_theme_id: UUID | None
    rationale: str | None = None


@dataclass(frozen=True, slots=True)
class ResolverDecision:
    outcome: str
    target_theme_id: UUID | None
    evidence_spans: tuple[str, ...]
    rationale: str

    def contrast_with(self, evidence: Sequence[str]) -> UUID | None:
        """The theme a distinct claim contrasts with, when every span quotes its evidence."""

        if (
            self.outcome != "distinct"
            or self.target_theme_id is None
            or not self.evidence_spans
        ):
            return None
        quoted = all(
            span.strip() and any(span in text for text in evidence)
            for span in self.evidence_spans
        )
        return self.target_theme_id if quoted else None


# Words whose final "s" is their own: "news", "its" (not "IT"), "arms" (not "Arm").
_NOT_PLURAL = frozenset({"news", "its", "arms"})


def _singular(word: str) -> str:
    # ponytail: trims a plural "s" only, so "batteries" and "battery" still differ.
    # Both sides trim alike, so a stem like "status" -> "statu" is harmless; a stem
    # that is another word is not. So the "s" stays on "glass", on "CMOS", "BIOS"
    # and "RTOS" (not "CMO", "BIO", "RTO"), on a word with a digit ("H2S"), and on
    # a three-letter word after a vowel ("gas", "bus") or an "m" ("EMS", "CMS").
    if (
        len(word) > 2
        and word.endswith("s")
        and not word.endswith(("ss", "os"))
        and not any(char.isdigit() for char in word)
        and (len(word) > 3 or word[1] not in "aeiouym")
        and word not in _NOT_PLURAL
    ):
        return word[:-1]
    return word


def facet_words(value: str) -> tuple[str, ...]:
    return tuple(_singular(word) for word in re.findall(r"[a-z0-9]+", value.casefold()))


def name_tokens(value: str) -> frozenset[str]:
    """The words a name compares by, in any order, with plural and singular alike."""

    return frozenset(facet_words(value))


def same_facet(left: str | None, right: str | None) -> bool:
    """Facet values match word by word, plural and singular alike.

    "data_centers" is "data_center"; "chip_memory" is not "memory_chip".
    """

    return left is not None and right is not None and facet_words(left) == facet_words(right)


def _coerce_candidate(value) -> ResolutionCandidate:
    if isinstance(value, ResolutionCandidate):
        return value
    return ResolutionCandidate(
        theme_id=value.theme_id,
        display_name=value.display_name,
        definition=value.definition,
        mechanism=value.mechanism,
        normalized_facets=dict(value.normalized_facets),
        aliases=tuple(getattr(value, "aliases", ())),
    )


def _deterministic_pair(proposed: Mapping, existing: ResolutionCandidate):
    proposed_tokens = name_tokens(str(proposed.get("display_name") or ""))
    existing_tokens = name_tokens(existing.display_name)
    proposed_facets = dict(proposed.get("normalized_facets") or {})
    facet_conflict = any(
        key in existing.normalized_facets
        and not same_facet(existing.normalized_facets[key], value)
        for key, value in proposed_facets.items()
    )
    exact_name_or_alias = any(
        proposed_tokens == name_tokens(name)
        for name in (existing.display_name, *existing.aliases)
    )
    if proposed_tokens and exact_name_or_alias and not facet_conflict:
        return ResolutionResult("equivalent", existing.theme_id, "exact_semantics")
    if proposed_tokens and proposed_tokens < existing_tokens:
        return ResolutionResult("broader", existing.theme_id, "name_scope")
    if existing_tokens and existing_tokens < proposed_tokens:
        return ResolutionResult("specialization", existing.theme_id, "name_scope")
    return ResolutionResult("distinct", None, "no_supported_relationship")


def resolve_candidate(
    *,
    proposed: Mapping,
    existing: ResolutionCandidate | None = None,
    candidates: Sequence[ResolutionCandidate] | None = None,
) -> ResolutionResult:
    available = [
        _coerce_candidate(row)
        for row in (
            candidates if candidates is not None else ([existing] if existing else [])
        )
    ]
    results = [_deterministic_pair(proposed, row) for row in available]
    for outcome in ("equivalent", "specialization", "broader"):
        match = next((row for row in results if row.outcome == outcome), None)
        if match is not None:
            return match
    return ResolutionResult("distinct", None, "no_supported_relationship")


_DECISION_FIELDS = frozenset(
    {"claim_ref", "outcome", "target_ref", "evidence_spans", "rationale"}
)


def parse_resolver_decisions(
    response: Any, shortlists: Mapping[str, Sequence[UUID]]
) -> dict[str, ResolverDecision]:
    """Map each claim_ref's decision onto theme ids: c<n> is the claim's nth shortlisted theme."""

    decisions = response.get("decisions") if isinstance(response, Mapping) else None
    if not isinstance(decisions, list):
        raise InvalidResolution("resolver_decisions_must_be_list")
    parsed: dict[str, ResolverDecision] = {}
    for raw in decisions:
        if not isinstance(raw, Mapping):
            raise InvalidResolution("resolver_decision_must_be_object")
        claim_ref = raw.get("claim_ref")
        if not isinstance(claim_ref, str) or claim_ref not in shortlists:
            raise InvalidResolution("unknown_claim_ref")
        if claim_ref in parsed:
            raise InvalidResolution("duplicate_claim_ref")
        outcome = raw.get("outcome")
        if outcome not in RESOLVE_OUTCOMES:
            raise InvalidResolution("invalid_resolver_outcome")
        refs = {
            f"c{index}": theme_id
            for index, theme_id in enumerate(shortlists[claim_ref], start=1)
        }
        target_ref = raw.get("target_ref")
        if not isinstance(target_ref, str) or (
            target_ref != "none" and target_ref not in refs
        ):
            raise InvalidResolution("unknown_target_ref")
        target = refs.get(target_ref)
        if outcome in _TARGETED_OUTCOMES and target is None:
            raise InvalidResolution("resolver_target_required")
        spans = raw.get("evidence_spans")
        if not isinstance(spans, list) or not all(isinstance(span, str) for span in spans):
            raise InvalidResolution("evidence_spans_must_be_strings")
        if set(raw) - _DECISION_FIELDS or not isinstance(raw.get("rationale"), str):
            raise InvalidResolution("invalid_decision_fields")
        parsed[claim_ref] = ResolverDecision(
            outcome=outcome,
            target_theme_id=target,
            evidence_spans=tuple(spans),
            rationale=raw["rationale"],
        )
    if len(parsed) != len(shortlists):
        raise InvalidResolution("missing_claim_ref")
    return parsed

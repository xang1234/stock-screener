"""Derive Economic Taxonomy benchmark labels mechanically from processor rows.

Every observed label comes from rows the processor wrote. Nothing here reads a
fixture's ``required`` or ``forbidden`` section.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from app.services.economic_exposure_extraction import canonical_response_hash, jsonable


@dataclass(frozen=True, slots=True)
class ThemeRow:
    theme_id: UUID
    display_name: str


@dataclass(frozen=True, slots=True)
class RelationshipRow:
    source_theme_id: UUID
    target_theme_id: UUID
    kind: str


@dataclass(frozen=True, slots=True)
class AssignmentRow:
    attempt_id: UUID
    theme_id: UUID
    evidence_spans: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AttemptRef:
    """The attempt ``default_attempt()`` served for one source."""

    source: str
    attempt_id: UUID
    attempt_step: str


@dataclass(frozen=True, slots=True)
class SelectionRow:
    source: str
    family: str
    attempt_id: UUID
    attempt_step: str
    packet_step: str


@dataclass(frozen=True, slots=True)
class CaseRows:
    """What one case's run left behind, with ids mapped to scenario aliases."""

    claim_anchors: Mapping[str, str]  # claim alias -> phrase in the post text
    themes: tuple[ThemeRow, ...]  # the generation's taxonomy, in creation order
    relationships: tuple[RelationshipRow, ...]
    assignments: tuple[AssignmentRow, ...]  # every attempt's, selected or not
    selections: tuple[SelectionRow, ...]  # the generation's interpretation set
    served: tuple[tuple[AttemptRef, ...], ...]  # after each step, in step order
    held_claim_spans: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    identities: list[str]
    relationships: list[str]
    assignments: list[str]
    interpretation_selections: list[str]
    retractions: list[str]


def _slug(display_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", display_name.casefold()).strip("-")


def _theme_labels(themes: Iterable[ThemeRow]) -> dict[UUID, str]:
    seen: Counter[str] = Counter()
    labels = {}
    for theme in themes:
        slug = _slug(theme.display_name)
        labels[theme.theme_id] = f"theme:{slug}" + ("-duplicate" if seen[slug] else "")
        seen[slug] += 1
    return labels


def _claim_aliases(anchors: Mapping[str, str], spans: Iterable[str]) -> list[str]:
    quoted = [span.casefold() for span in spans]
    return [
        alias
        for alias, phrase in anchors.items()
        if any(phrase.casefold() in span for span in quoted)
    ]


def _identities(_rows: CaseRows, themes: Mapping[UUID, str]) -> Iterable[str]:
    return themes.values()


# ponytail: specialization rows run narrower -> broader because
# EconomicTaxonomyRepository.add_specialization is their only writer.
_RELATIONSHIP_LABELS: dict[str, Callable[[str, str], tuple[str, ...]]] = {
    "specialization": lambda s, t: (
        f"{s}|{t}|specialization",
        f"{s}|{t}|narrower",
        f"{t}|{s}|broader",
    ),
    "distinct": lambda s, t: (f"{s}|{t}|distinct", f"{t}|{s}|distinct"),
    "equivalent": lambda s, t: (f"{s}|{t}|equivalent", f"{t}|{s}|equivalent"),
}


def _relationships(rows: CaseRows, themes: Mapping[UUID, str]) -> Iterator[str]:
    for row in rows.relationships:
        yield from _RELATIONSHIP_LABELS[row.kind](
            themes[row.source_theme_id], themes[row.target_theme_id]
        )


def _assignments(rows: CaseRows, themes: Mapping[UUID, str]) -> Iterator[str]:
    selected = {row.attempt_id for row in rows.selections}
    for row in rows.assignments:
        if row.attempt_id in selected:
            for alias in _claim_aliases(rows.claim_anchors, row.evidence_spans):
                yield f"claim:{alias}->{themes[row.theme_id]}"


def _interpretation_selections(rows: CaseRows, _themes) -> Iterator[str]:
    families = Counter(row.family for row in rows.selections)
    for row in rows.selections:
        yield f"source:{row.source}->attempt:{row.attempt_step}"
        yield f"source:{row.source}->packet:{row.packet_step}"
        if families[row.family] == 1:
            yield f"source-family:{row.family}->one-current-interpretation"


def _retractions(rows: CaseRows, _themes) -> Iterator[str]:
    retracted = [*rows.held_claim_spans]
    final = {ref.attempt_id for ref in rows.served[-1]} if rows.served else set()
    for ref in {ref for step in rows.served[:-1] for ref in step}:
        if ref.attempt_id not in final:
            yield f"source:{ref.source}->attempt:{ref.attempt_step}"
            retracted += [
                row.evidence_spans
                for row in rows.assignments
                if row.attempt_id == ref.attempt_id
            ]
    for spans in retracted:
        yield from (f"claim:{alias}" for alias in _claim_aliases(rows.claim_anchors, spans))


# One rule per CaseOutcome field; CaseOutcome(**...) rejects a missing or extra one.
_RULES: dict[str, Callable[[CaseRows, Mapping[UUID, str]], Iterable[str]]] = {
    "identities": _identities,
    "relationships": _relationships,
    "assignments": _assignments,
    "interpretation_selections": _interpretation_selections,
    "retractions": _retractions,
}


def label_case(rows: CaseRows) -> CaseOutcome:
    themes = _theme_labels(rows.themes)
    return CaseOutcome(
        **{category: sorted(set(rule(rows, themes))) for category, rule in _RULES.items()}
    )


class CassetteMiss(BaseException):
    """A replayed provider call has no recorded response.

    It derives from BaseException because the extractor and reviewer turn
    every Exception from a provider into a recorded terminal failure, which
    the task service then counts as an ordinary per-request outcome. A miss
    must stop the run instead.
    """


def _cassette_key(operation: str, request: Mapping[str, Any]) -> str:
    return canonical_response_hash({"operation": operation, "request": request})


def _keyed_request(request: Mapping[str, Any]) -> dict[str, Any]:
    keyed = jsonable(request)
    # A fresh database mints a new packet id for the same evidence.
    keyed.get("evidence", {}).pop("evidence_packet_id", None)
    return keyed


class CassetteProvider:
    """Replay recorded extraction and review responses, never calling a provider.

    Given ``record_with``, it calls that provider instead and records each
    request and response in ``entries``.
    """

    def __init__(self, entries: Iterable[Mapping[str, Any]] = (), *, record_with=None):
        self.entries = [dict(entry) for entry in entries]
        self._recorder = record_with
        self._responses: dict[str, Any] = {}
        for entry in self.entries:
            key = _cassette_key(entry["operation"], entry["request"])
            self._responses.setdefault(key, entry["response"])

    def extract(self, **request):
        return self._respond("extract", request)

    def review(self, **request):
        return self._respond("review", request)

    def _respond(self, operation: str, request: Mapping[str, Any]):
        keyed = _keyed_request(request)
        key = _cassette_key(operation, keyed)
        if self._recorder is not None:
            response = jsonable(getattr(self._recorder, operation)(**request))
            self.entries.append(
                {"operation": operation, "request": keyed, "response": response}
            )
            self._responses.setdefault(key, response)
        if key not in self._responses:
            raise CassetteMiss(f"{operation}:{key}")
        # Record and replay hand the pipeline the same JSON-shaped response.
        return copy.deepcopy(self._responses[key])

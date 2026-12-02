"""Derive Economic Taxonomy benchmark labels mechanically from processor rows.

Every observed label comes from rows the processor wrote. Nothing here reads a
fixture's ``required`` or ``forbidden`` section.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import func, select

from app.domain.economic_taxonomy.contracts import AdminPrincipal
from app.domain.economic_taxonomy.policy import DEPLOYED_POLICY_VERSIONS
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    OPERATOR_REQUEUE_REASON,
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy import (
    EconomicTheme,
    EconomicThemeRelationship,
    EconomicThemeRevision,
)
from app.models.economic_taxonomy_runtime import (
    ClaimAssignment,
    ClaimReviewArtifact,
    ClassificationAttempt,
    EvidencePacket,
    ExtractionArtifact,
    ProcessingRequest,
    SourceLineage,
    TaxonomyAuthority,
)
from app.services import economic_taxonomy_llm_provider as llm_provider
from app.services import social_anthropic_llm
from app.services.economic_exposure_extraction import canonical_response_hash, jsonable
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_benchmark_store import benchmark_anchor_version
from app.services.economic_taxonomy_fence import producer_write
from app.services.economic_taxonomy_interpretations import (
    EconomicTaxonomyInterpretationService,
)
from app.services.economic_taxonomy_processor import EconomicTaxonomyProcessor
from app.tasks.economic_taxonomy_tasks import (
    MAX_BATCH_SIZE,
    POLICY_BUNDLE_VERSION,
    EconomicExtractionReviewPipeline,
    EconomicTaxonomyTaskService,
    build_default_economic_taxonomy_pipeline,
)


@dataclass(frozen=True, slots=True)
class ThemeRow:
    theme_id: UUID
    display_name: str
    in_anchor: bool = False  # the anchor the case started from already held it
    retired: bool = False


@dataclass(frozen=True, slots=True)
class RelationshipRow:
    source_theme_id: UUID
    target_theme_id: UUID
    kind: str
    in_anchor: bool = False
    row_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class AssignmentRow:
    attempt_id: UUID
    theme_id: UUID
    evidence_spans: tuple[str, ...]
    row_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class HeldClaim:
    review_id: UUID  # the claim review artifact that held it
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
    themes: tuple[ThemeRow, ...]  # the processing head's taxonomy, in creation order
    relationships: tuple[RelationshipRow, ...]
    assignments: tuple[AssignmentRow, ...]  # every case attempt's, selected or not
    selections: tuple[SelectionRow, ...]  # the default attempt of each case lineage
    served: tuple[tuple[AttemptRef, ...], ...]  # after each step, in step order
    held_claims: tuple[HeldClaim, ...]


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
    # Retired themes get no label: labeling one would mark a live theme of the
    # same name, created after it, as a duplicate. A case that reaches one
    # through a claim or relationship fails loudly; an unreached one is skipped.
    for theme in (row for row in themes if not row.retired):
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


_Label = tuple[str, UUID | None]  # a label and the id of the row it came from


def _selected_assignments(rows: CaseRows) -> list[AssignmentRow]:
    selected = {row.attempt_id for row in rows.selections}
    return [row for row in rows.assignments if row.attempt_id in selected]


def _identities(rows: CaseRows, themes: Mapping[UUID, str]) -> Iterator[_Label]:
    # On a clone the anchor holds the live themes. A case observes the themes
    # it created plus the anchor themes its claims or relationships reached.
    reached = [
        theme.theme_id
        for theme in rows.themes
        if not theme.in_anchor and not theme.retired
    ]
    reached += [row.theme_id for row in _selected_assignments(rows)]
    reached += [
        end
        for row in rows.relationships
        if not row.in_anchor
        for end in (row.source_theme_id, row.target_theme_id)
    ]
    return ((themes[theme_id], theme_id) for theme_id in reached)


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


def _relationships(rows: CaseRows, themes: Mapping[UUID, str]) -> Iterator[_Label]:
    for row in rows.relationships:
        if not row.in_anchor:
            for label in _RELATIONSHIP_LABELS[row.kind](
                themes[row.source_theme_id], themes[row.target_theme_id]
            ):
                yield label, row.row_id


def _assignments(rows: CaseRows, themes: Mapping[UUID, str]) -> Iterator[_Label]:
    for row in _selected_assignments(rows):
        for alias in _claim_aliases(rows.claim_anchors, row.evidence_spans):
            yield f"claim:{alias}->{themes[row.theme_id]}", row.row_id


def _interpretation_selections(rows: CaseRows, _themes) -> Iterator[_Label]:
    families = Counter(row.family for row in rows.selections)
    for row in rows.selections:
        yield f"source:{row.source}->attempt:{row.attempt_step}", row.attempt_id
        yield f"source:{row.source}->packet:{row.packet_step}", row.attempt_id
        if families[row.family] == 1:
            yield (
                f"source-family:{row.family}->one-current-interpretation",
                row.attempt_id,
            )


def _retractions(rows: CaseRows, _themes) -> Iterator[_Label]:
    retracted = [(claim.evidence_spans, claim.review_id) for claim in rows.held_claims]
    held_ids = {claim.review_id for claim in rows.held_claims}
    final = {ref.attempt_id for ref in rows.served[-1]} if rows.served else set()
    for ref in {ref for step in rows.served[:-1] for ref in step}:
        if ref.attempt_id not in final:
            yield f"source:{ref.source}->attempt:{ref.attempt_step}", ref.attempt_id
            retracted += [
                (row.evidence_spans, row.row_id)
                for row in rows.assignments
                if row.attempt_id == ref.attempt_id
            ]
    assigned = {
        alias
        for row in _selected_assignments(rows)
        for alias in _claim_aliases(rows.claim_anchors, row.evidence_spans)
    }
    for spans, row_id in retracted:
        for alias in _claim_aliases(rows.claim_anchors, spans):
            if alias not in assigned or row_id in held_ids:
                yield f"claim:{alias}", row_id


# One rule per CaseOutcome field; CaseOutcome(**...) rejects a missing or extra one.
_RULES: dict[str, Callable[[CaseRows, Mapping[UUID, str]], Iterable[_Label]]] = {
    "identities": _identities,
    "relationships": _relationships,
    "assignments": _assignments,
    "interpretation_selections": _interpretation_selections,
    "retractions": _retractions,
}


def collect_labels(rules, rows, themes: Mapping[UUID, str]) -> dict[str, dict[str, list[str]]]:
    """Run each category's rule; map every label it yields to its rows' ids."""

    labels = {}
    for category, rule in rules.items():
        found: defaultdict[str, set[str]] = defaultdict(set)
        for label, row_id in rule(rows, themes):
            found[label].add(str(row_id))
        labels[category] = {label: sorted(found[label]) for label in sorted(found)}
    return labels


def label_evidence(rows: CaseRows) -> dict[str, Any]:
    """Each label with the ids of the rows behind it, and the claims no anchor quotes."""

    labels = collect_labels(_RULES, rows, _theme_labels(rows.themes))
    claims = [(row.evidence_spans, row.row_id) for row in rows.assignments]
    claims += [(claim.evidence_spans, claim.review_id) for claim in rows.held_claims]
    unlabeled = sorted(
        str(row_id)
        for spans, row_id in claims
        if not _claim_aliases(rows.claim_anchors, spans)
    )
    return {"labels": labels, "unlabeled": unlabeled}


def label_case(rows: CaseRows) -> CaseOutcome:
    labels = label_evidence(rows)["labels"]
    return CaseOutcome(**{category: list(found) for category, found in labels.items()})


class CassetteMiss(BaseException):
    """A replayed provider call has no recorded response.

    It derives from BaseException because the extractor, reviewer and resolver
    turn every Exception from a provider into a recorded terminal failure, which
    the task service then counts as an ordinary per-request outcome. A miss
    must stop the run instead.
    """


def _cassette_key(operation: str, request: Mapping[str, Any]) -> str:
    return canonical_response_hash({"operation": operation, "request": request})


def recording_provider(operation: str) -> dict[str, Any]:
    """What a recorded answer depends on beyond its request.

    Each cassette entry stores it, so a prompt or model change misses instead
    of replaying an answer to a different prompt.
    """

    system = {
        "extract": llm_provider._EXTRACTION_SYSTEM,
        "review": llm_provider._REVIEW_SYSTEM,
        "resolve": llm_provider._RESOLVE_SYSTEM,
    }[operation]
    return {
        "model": llm_provider.CLAUDE_HAIKU_55.model_id,
        "effort": social_anthropic_llm.EFFORT,
        "max_output_tokens": llm_provider.MAX_OUTPUT_TOKENS,
        "system_sha256": sha256(system.encode()).hexdigest(),
    }


def _keyed_request(operation: str, request: Mapping[str, Any]) -> dict[str, Any]:
    keyed = jsonable(request)
    # A fresh database mints a new packet id for the same evidence.
    keyed.get("evidence", {}).pop("evidence_packet_id", None)
    keyed["provider"] = recording_provider(operation)
    return keyed


class CassetteProvider:
    """Replay recorded extraction, review and resolve responses, never calling a provider.

    Given ``record_with``, it calls that provider instead and records each
    request and response in ``entries``.
    """

    def __init__(self, entries: Iterable[Mapping[str, Any]] = (), *, record_with=None):
        self.entries = [dict(entry) for entry in entries]
        self._recorder = record_with
        self._entries: dict[str, dict[str, Any]] = {}
        self._used: dict[str, dict[str, Any]] = {}
        for entry in self.entries:
            key = _cassette_key(entry["operation"], entry["request"])
            self._entries.setdefault(key, entry)

    def extract(self, **request):
        return self._respond("extract", request)

    def review(self, **request):
        return self._respond("review", request)

    def resolve(self, **request):
        return self._respond("resolve", request)

    def _respond(self, operation: str, request: Mapping[str, Any]):
        keyed = _keyed_request(operation, request)
        key = _cassette_key(operation, keyed)
        if key not in self._entries:
            if self._recorder is None:
                raise CassetteMiss(f"{operation}:{key}")
            response = jsonable(getattr(self._recorder, operation)(**request))
            entry = {"operation": operation, "request": keyed, "response": response}
            self.entries.append(entry)
            self._entries[key] = entry
        self._used.setdefault(key, self._entries[key])
        # Record and replay hand the pipeline the same JSON-shaped response.
        return copy.deepcopy(self._entries[key]["response"])

    def used_entries(self) -> list[dict[str, Any]]:
        """The entries this provider served, recorded or replayed, in first-use order."""

        return list(self._used.values())


@dataclass(frozen=True, slots=True)
class ScenarioStep:
    alias: str
    source: str  # alias of the step's source lineage
    family: str  # alias of the step's source family
    admission: EvidenceAdmission | None  # None on a requeue step
    # Reprocess the source's latest packet, so a later policy writes a second attempt.
    requeue: bool = False
    resolver: bool = True  # False: the deterministic pass alone resolves claims


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    claim_anchors: Mapping[str, str]
    steps: tuple[ScenarioStep, ...]


_TUPLE_ADMISSION_FIELDS = ("evidence_channels", "attachment_hashes", "extracted_text_hashes")
_STEP_KEYS = {"alias", "source", "family", "admission", "requeue", "resolver"}
_RESOLVER = {"on": True, "off": False}


def _scenario_step(raw: Mapping[str, Any]) -> ScenarioStep:
    requeue = raw.get("requeue", False)
    if (
        set(raw) - _STEP_KEYS
        or not isinstance(requeue, bool)
        or requeue == ("admission" in raw)
        or (requeue and "family" in raw)
        or not isinstance(raw.get("resolver", "on"), str)
        or raw.get("resolver", "on") not in _RESOLVER
    ):
        raise ValueError(f"invalid benchmark step: {raw.get('alias')}")
    admission = None if requeue else EvidenceAdmission(
        **{
            key: tuple(value) if key in _TUPLE_ADMISSION_FIELDS else value
            for key, value in raw["admission"].items()
        }
    )
    return ScenarioStep(
        alias=raw["alias"],
        source=raw["source"],
        family=raw.get("family", raw["source"]),
        admission=admission,
        requeue=requeue,
        resolver=_RESOLVER[raw.get("resolver", "on")],
    )


def read_scenario_inputs(path: Path) -> dict[str, Any]:
    """Read a benchmark input file, refusing one that names any outcome label."""

    text = Path(path).read_text(encoding="utf-8")
    if "theme:" in text:
        raise ValueError("benchmark scenarios must not carry outcome labels (theme:)")
    raw = json.loads(text)
    if raw.get("scenario_version") != 1:
        raise ValueError("unsupported benchmark scenario_version")
    return raw


def load_scenarios(path: Path) -> dict[str, Scenario]:
    """Parse benchmark inputs, refusing a file that names any outcome label."""

    scenarios: dict[str, Scenario] = {}
    for case in read_scenario_inputs(path)["cases"]:
        steps = tuple(_scenario_step(step) for step in case["steps"])
        if case["name"] in scenarios or len({step.alias for step in steps}) < len(steps):
            raise ValueError(f"duplicate benchmark case or step alias: {case['name']}")
        admitted: set[str] = set()
        for step in steps:
            if step.requeue and step.source not in admitted:
                raise ValueError(f"invalid benchmark step: {step.alias} requeues no admitted source")
            admitted.add(step.source)
        scenarios[case["name"]] = Scenario(
            case["name"], dict(case["claim_anchors"]), steps
        )
    return scenarios


PRINCIPAL = AdminPrincipal(
    subject="benchmark:economic-taxonomy-exporter",
    auth_method="service_principal",
    roles=frozenset({"taxonomy:review"}),
)
_PROCESSING_MODES = {"shadow", "dual", "economic"}


def point_head_at_anchor(session_factory) -> str:
    """Move the processing head back to its benchmark anchor; return the anchor's hash.

    Fixture posts then resolve against the anchor, not the live themes that
    processor catch-up added since. Use a clone only: the append-only head keeps
    every theme a case creates. It refuses an anchor whose rows no longer give
    its sealed semantic hash, and changes nothing when the head is the anchor.
    """

    with session_factory() as session:
        epoch = session.get(TaxonomyAuthority, 1).authority_epoch
        with producer_write(
            session, expected_epoch=epoch, allowed_modes=_PROCESSING_MODES
        ) as authority:
            anchor = benchmark_anchor_version(
                session, authority.processing_taxonomy_version_id
            )
            anchor_id, anchor_hash = anchor.id, anchor.semantic_hash
            recomputed = EconomicTaxonomyRepository(session).semantic_hash(anchor_id)
            if recomputed != anchor_hash:
                raise RuntimeError(
                    f"anchor_hash_mismatch: sealed {anchor_hash}, rows give {recomputed}"
                )
            if authority.processing_taxonomy_version_id != anchor_id:
                authority.processing_taxonomy_version_id = anchor_id
                # Work observed against the old head goes stale, as after any head move.
                authority.processing_head_revision += 1
            session.commit()
    return anchor_hash


@dataclass(frozen=True, slots=True)
class CaseRun:
    outcome: CaseOutcome
    taxonomy_hash: str  # semantic hash of the processing head's anchor
    evidence: dict[str, Any]  # per-step ids, label -> row ids, unlabeled rows


@dataclass(slots=True)
class _Trail:
    """Which scenario step first produced each row a case leaves behind."""

    packets: dict[UUID, str] = field(default_factory=dict)
    attempts: dict[UUID, str] = field(default_factory=dict)
    sources: dict[UUID, str] = field(default_factory=dict)  # lineage -> alias
    families: dict[UUID, str] = field(default_factory=dict)  # family -> alias
    served: list[tuple[AttemptRef, ...]] = field(default_factory=list)
    steps: list[dict[str, str]] = field(default_factory=list)


def _case_attempts(lineage_ids: Iterable[UUID]):
    return (
        select(ClassificationAttempt)
        .join(
            ProcessingRequest,
            ProcessingRequest.id == ClassificationAttempt.processing_request_id,
        )
        .where(ProcessingRequest.source_lineage_id.in_(tuple(lineage_ids)))
    )


def run_case(
    session_factory, scenario: Scenario, *, provider, reservations=None
) -> CaseRun:
    """Run each step through the deployed pipeline, then label the case's rows.

    Discovery and processing see only the case's lineages, so other work in the
    database, such as a clone's live backlog, is never claimed or sent to the
    provider. A recording run passes the provider's budget ``reservations``.
    """

    pipeline = build_default_economic_taxonomy_pipeline(
        session_factory, provider=provider, reservations=reservations
    )
    ran = {
        "extraction": pipeline.extractor.extraction_policy_version,
        "claim_review": pipeline.reviewer.claim_review_policy_version,
        **{
            key: getattr(pipeline.processor, f"{key}_policy_version")
            for key in ("resolver", "naming", "derivation", "lifecycle")
        },
    }
    # The report records DEPLOYED_POLICY_VERSIONS, so refuse to run under any other set.
    if ran != DEPLOYED_POLICY_VERSIONS:
        raise ValueError(f"benchmark_pipeline_policy_versions_differ:{ran}")
    services = {
        True: EconomicTaxonomyTaskService(session_factory, pipeline=pipeline),
        False: EconomicTaxonomyTaskService(
            session_factory, pipeline=_without_resolver(session_factory, pipeline)
        ),
    }
    interpretations = EconomicTaxonomyInterpretationService(session_factory)
    with session_factory() as session:
        head_id = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
        anchor_id = benchmark_anchor_version(session, head_id).id
    with session_factory() as session:
        case_started = session.scalar(select(func.now()))
    trail = _Trail()
    for step in scenario.steps:
        if step.requeue:
            _requeue_step(session_factory, step, trail)
        else:
            _admit_step(session_factory, step, trail, case_started=case_started)
        service = services[step.resolver]
        scope = tuple(trail.sources)
        with session_factory() as session:
            held_before = _review_held_requests(session, trail.packets)
        discovered = service.discover(limit=MAX_BATCH_SIZE, source_lineage_ids=scope)
        result = service.process(
            limit=MAX_BATCH_SIZE, worker_id=PRINCIPAL.subject, source_lineage_ids=scope
        )
        # A claimed request that was retried or failed leaves the cassette
        # without its provider calls and the case without its rows. A claim
        # review hold is an outcome: its review artifact names the held claims.
        with session_factory() as session:
            review_held = _review_held_requests(session, trail.packets) - held_before
        if (
            discovered["status"] != "ok"
            or result["status"] != "ok"
            or result["processed"] + review_held != result["claimed"]
        ):
            raise RuntimeError(
                f"benchmark step {step.alias} did not settle: {discovered} {result}"
            )
        with session_factory() as session:
            for attempt in session.scalars(_case_attempts(scope)):
                trail.attempts.setdefault(attempt.id, step.alias)
            served = (
                (source, interpretations.default_attempt(session, lineage_id))
                for lineage_id, source in trail.sources.items()
            )
            trail.served.append(
                tuple(
                    AttemptRef(source, attempt.id, trail.attempts[attempt.id])
                    for source, attempt in served
                    if attempt is not None
                )
            )
    with session_factory() as session:
        rows, version_id = _read_rows(
            session, scenario, trail, interpretations, anchor_id=anchor_id
        )
        evidence = {
            "anchor_taxonomy_version_id": str(anchor_id),
            "taxonomy_version_id": str(version_id),
            "steps": [_step_evidence(session, step) for step in trail.steps],
            **label_evidence(rows),
        }
        taxonomy_hash = benchmark_anchor_version(session, version_id).semantic_hash
    return CaseRun(label_case(rows), taxonomy_hash, evidence)


def _without_resolver(session_factory, pipeline) -> EconomicExtractionReviewPipeline:
    """The deployed pipeline with no resolver provider, under a resolver policy of its own."""

    deployed = pipeline.processor
    return EconomicExtractionReviewPipeline(
        session_factory,
        extractor=pipeline.extractor,
        reviewer=pipeline.reviewer,
        processor=EconomicTaxonomyProcessor(
            session_factory,
            resolver_policy_version="economic-resolver-deterministic",
            naming_policy_version=deployed.naming_policy_version,
            derivation_policy_version=deployed.derivation_policy_version,
            lifecycle_policy_version=deployed.lifecycle_policy_version,
        ),
    )


def _admit_step(session_factory, step: ScenarioStep, trail: _Trail, *, case_started) -> None:
    with session_factory() as session:
        admitted = EconomicSourceAdmissionService(session).admit_content(step.admission)
        session.commit()
        # Admission can reuse an identical packet, so age is the test.
        earlier = session.scalar(
            select(EvidencePacket.id).where(
                EvidencePacket.source_lineage_id == admitted.source_lineage_id,
                EvidencePacket.created_at < case_started,
            )
        )
    if earlier is not None:
        # Its earlier packets and their artifacts would be labeled as this case's.
        raise RuntimeError(
            f"benchmark step {step.alias} source already has history in the clone"
        )
    trail.packets.setdefault(admitted.packet_id, step.alias)
    trail.sources.setdefault(admitted.source_lineage_id, step.source)
    trail.families.setdefault(admitted.source_family_id, step.family)
    trail.steps.append(
        {
            "alias": step.alias,
            "source": step.source,
            "lineage_id": str(admitted.source_lineage_id),
            "packet_id": str(admitted.packet_id),
            "precedence_state": admitted.precedence_state,
        }
    )


def _requeue_step(session_factory, step: ScenarioStep, trail: _Trail) -> None:
    """Requeue the settled request of the source's latest packet through the work repository."""

    latest = next(row for row in reversed(trail.steps) if row["source"] == step.source)
    with session_factory() as session:
        epoch = session.get(TaxonomyAuthority, 1).authority_epoch
        with producer_write(session, expected_epoch=epoch, allowed_modes=_PROCESSING_MODES):
            request_id = session.scalar(
                select(ProcessingRequest.id).where(
                    ProcessingRequest.evidence_packet_id == UUID(latest["packet_id"]),
                    ProcessingRequest.policy_bundle_version == POLICY_BUNDLE_VERSION,
                )
            )
            status = session.get(ProcessingRequest, request_id).status
            if status not in {"completed", "terminal_failure"}:
                raise RuntimeError(f"benchmark step {step.alias} requeues a {status} request")
            EconomicTaxonomyWorkRepository(session).retry(
                request_id, reason=OPERATOR_REQUEUE_REASON
            )
            session.commit()
    trail.steps.append({**latest, "alias": step.alias})


def _review_held_requests(session, packets: Iterable[UUID]) -> int:
    """Count the case's requests that claim review held after storing its review."""

    return session.scalar(
        select(func.count(func.distinct(ProcessingRequest.id)))
        .join(
            ExtractionArtifact,
            ExtractionArtifact.evidence_packet_id == ProcessingRequest.evidence_packet_id,
        )
        .join(
            ClaimReviewArtifact,
            ClaimReviewArtifact.extraction_artifact_id == ExtractionArtifact.id,
        )
        .where(
            ProcessingRequest.evidence_packet_id.in_(tuple(packets)),
            ProcessingRequest.policy_bundle_version == POLICY_BUNDLE_VERSION,
            ProcessingRequest.status == "terminal_failure",
            ProcessingRequest.completion_code == "claim_review_not_accepted",
        )
    )


def _step_evidence(session, step: Mapping[str, str]) -> dict[str, Any]:
    request = session.scalar(
        select(ProcessingRequest).where(
            ProcessingRequest.evidence_packet_id == UUID(step["packet_id"]),
            ProcessingRequest.policy_bundle_version == POLICY_BUNDLE_VERSION,
        )
    )
    attempts = (
        session.scalars(
            select(ClassificationAttempt.id)
            .where(ClassificationAttempt.processing_request_id == request.id)
            .order_by(ClassificationAttempt.created_at, ClassificationAttempt.id)
        ).all()
        if request is not None
        else []
    )
    reviews = session.scalars(
        select(ClaimReviewArtifact.id)
        .join(
            ExtractionArtifact,
            ExtractionArtifact.id == ClaimReviewArtifact.extraction_artifact_id,
        )
        .where(ExtractionArtifact.evidence_packet_id == UUID(step["packet_id"]))
        .order_by(ClaimReviewArtifact.created_at, ClaimReviewArtifact.id)
    ).all()
    return {
        **step,
        "request_id": str(request.id) if request is not None else None,
        "request_status": request.status if request is not None else None,
        "completion_code": request.completion_code if request is not None else None,
        "attempt_ids": [str(attempt_id) for attempt_id in attempts],
        "review_artifact_ids": [str(review_id) for review_id in reviews],
    }


def _read_rows(
    session, scenario: Scenario, trail: _Trail, interpretations, *, anchor_id: UUID
) -> tuple[CaseRows, UUID]:
    version_id = session.get(TaxonomyAuthority, 1).processing_taxonomy_version_id
    anchor_themes = set(
        session.scalars(
            select(EconomicThemeRevision.theme_id).where(
                EconomicThemeRevision.taxonomy_version_id == anchor_id
            )
        )
    )
    anchor_relationships = {
        tuple(row)
        for row in session.execute(
            select(
                EconomicThemeRelationship.source_theme_id,
                EconomicThemeRelationship.target_theme_id,
                EconomicThemeRelationship.kind,
            ).where(EconomicThemeRelationship.taxonomy_version_id == anchor_id)
        )
    }
    themes = session.execute(
        select(
            EconomicThemeRevision.theme_id,
            EconomicThemeRevision.display_name,
            EconomicThemeRevision.lifecycle,
        )
        .join(EconomicTheme, EconomicTheme.id == EconomicThemeRevision.theme_id)
        .where(EconomicThemeRevision.taxonomy_version_id == version_id)
        .order_by(EconomicTheme.created_at, EconomicTheme.id)
    )
    relationships = session.scalars(
        select(EconomicThemeRelationship).where(
            EconomicThemeRelationship.taxonomy_version_id == version_id
        )
    )
    attempt_ids = [attempt.id for attempt in session.scalars(_case_attempts(trail.sources))]
    held_claims = []
    for review, extraction in session.execute(
        select(ClaimReviewArtifact, ExtractionArtifact)
        .join(
            ExtractionArtifact,
            ExtractionArtifact.id == ClaimReviewArtifact.extraction_artifact_id,
        )
        .where(ExtractionArtifact.evidence_packet_id.in_(tuple(trail.packets)))
    ):
        held = {row["candidate_key"] for row in review.result_payload.get("held") or []}
        held_claims += [
            HeldClaim(review.id, tuple(candidate.get("evidence_spans") or ()))
            for candidate in extraction.result_payload.get("candidates") or []
            if candidate["candidate_key"] in held
        ]
    selections = []
    for lineage_id, source in trail.sources.items():
        attempt = interpretations.default_attempt(session, lineage_id)
        if attempt is None:
            continue
        packet = interpretations.packet_for_attempt(session, attempt)
        family_id = session.get(SourceLineage, lineage_id).source_family_id
        selections.append(
            SelectionRow(
                source=source,
                family=trail.families[family_id],
                attempt_id=attempt.id,
                attempt_step=trail.attempts[attempt.id],
                packet_step=trail.packets[packet.id],
            )
        )
    rows = CaseRows(
        claim_anchors=scenario.claim_anchors,
        themes=tuple(
            ThemeRow(theme_id, name, theme_id in anchor_themes, lifecycle == "retired")
            for theme_id, name, lifecycle in themes
        ),
        relationships=tuple(
            RelationshipRow(
                row.source_theme_id,
                row.target_theme_id,
                row.kind,
                (row.source_theme_id, row.target_theme_id, row.kind)
                in anchor_relationships,
                row.id,
            )
            for row in relationships
        ),
        assignments=tuple(
            AssignmentRow(
                row.classification_attempt_id,
                row.economic_theme_id,
                tuple(row.claim_payload.get("evidence_spans") or ()),
                row.id,
            )
            for row in session.scalars(
                select(ClaimAssignment).where(
                    ClaimAssignment.classification_attempt_id.in_(attempt_ids)
                )
            )
        ),
        selections=tuple(selections),
        served=tuple(trail.served),
        held_claims=tuple(held_claims),
    )
    return rows, version_id


def benchmark_actual(taxonomy_hash: str, outcomes: Mapping[str, CaseOutcome]) -> dict[str, Any]:
    """The ``benchmark-actual.json`` payload the benchmark evaluator reads."""

    return {
        "taxonomy_hash": taxonomy_hash,
        "policy_bundle": POLICY_BUNDLE_VERSION,
        "policy_versions": dict(DEPLOYED_POLICY_VERSIONS),
        "cases": {name: asdict(outcome) for name, outcome in outcomes.items()},
    }

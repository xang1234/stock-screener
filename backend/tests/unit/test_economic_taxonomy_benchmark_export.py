from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.database import SessionLocal
from app.infra.db.repositories.economic_taxonomy_repo import EconomicTaxonomyRepository
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy_runtime import TaxonomyAuthority
from app.services.economic_exposure_extraction import EconomicExposureExtractor
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_benchmark_export import (
    AssignmentRow,
    AttemptRef,
    CaseRows,
    CassetteMiss,
    CassetteProvider,
    HeldClaim,
    RelationshipRow,
    SelectionRow,
    ThemeRow,
    label_case,
    label_evidence,
    load_scenarios,
)
from app.services.economic_taxonomy_migration_benchmark import load_migration_scenarios
from app.services.llm.config import ModelConfig
from app.tasks.economic_taxonomy_tasks import build_default_economic_taxonomy_pipeline

NOW = datetime(2026, 9, 21, 8, 0, tzinfo=timezone.utc)
COPPER = ThemeRow(theme_id=uuid4(), display_name="Copper")
MINERS = ThemeRow(theme_id=uuid4(), display_name="Copper Miners")
EMPTY = CaseRows(
    claim_anchors={},
    themes=(COPPER, MINERS),
    relationships=(),
    assignments=(),
    selections=(),
    served=(),
    held_claims=(),
)


def test_identities_slug_display_names_and_mark_a_repeated_slug():
    repeat = ThemeRow(theme_id=uuid4(), display_name="copper miners")

    outcome = label_case(replace(EMPTY, themes=(COPPER, MINERS, repeat)))

    assert outcome.identities == [
        "theme:copper",
        "theme:copper-miners",
        "theme:copper-miners-duplicate",
    ]


def test_specialization_reads_narrower_to_broader_and_others_read_both_ways():
    specialization = RelationshipRow(MINERS.theme_id, COPPER.theme_id, "specialization")
    distinct = RelationshipRow(COPPER.theme_id, MINERS.theme_id, "distinct")

    assert label_case(replace(EMPTY, relationships=(specialization,))).relationships == [
        "theme:copper-miners|theme:copper|narrower",
        "theme:copper-miners|theme:copper|specialization",
        "theme:copper|theme:copper-miners|broader",
    ]
    assert label_case(replace(EMPTY, relationships=(distinct,))).relationships == [
        "theme:copper-miners|theme:copper|distinct",
        "theme:copper|theme:copper-miners|distinct",
    ]


def test_assignments_label_only_selected_claims_that_quote_an_anchor():
    selected, superseded = uuid4(), uuid4()
    rows = replace(
        EMPTY,
        claim_anchors={"miners": "Copper miners are expanding", "copper": "copper demand"},
        assignments=(
            AssignmentRow(selected, MINERS.theme_id, ("Copper miners are expanding output.",)),
            AssignmentRow(selected, COPPER.theme_id, ("An unrelated sentence.",)),
            AssignmentRow(superseded, COPPER.theme_id, ("Copper demand is rising.",)),
        ),
        selections=(SelectionRow("s1", "f1", selected, "step-2", "step-2"),),
    )

    assert label_case(rows).assignments == ["claim:miners->theme:copper-miners"]


def test_selections_label_attempt_and_packet_and_a_family_with_one_interpretation():
    rows = replace(
        EMPTY,
        selections=(
            SelectionRow("44", "post-44", uuid4(), "corrected-empty", "corrected-empty"),
            SelectionRow("45a", "post-45", uuid4(), "reprocess", "capture"),
            SelectionRow("45b", "post-45", uuid4(), "capture-2", "capture-2"),
        ),
    )

    assert label_case(rows).interpretation_selections == [
        "source-family:post-44->one-current-interpretation",
        "source:44->attempt:corrected-empty",
        "source:44->packet:corrected-empty",
        "source:45a->attempt:reprocess",
        "source:45a->packet:capture",
        "source:45b->attempt:capture-2",
        "source:45b->packet:capture-2",
    ]


def test_retractions_cover_held_claims_and_attempts_no_longer_served():
    old, empty = uuid4(), uuid4()
    rows = replace(
        EMPTY,
        claim_anchors={
            "pseudo-theme": "my watchlist",
            "old-ai-memory": "memory prices",
        },
        assignments=(AssignmentRow(old, COPPER.theme_id, ("Memory prices rose.",)),),
        served=(
            (AttemptRef("43", old, "old"),),
            (AttemptRef("43", empty, "empty"),),
        ),
        held_claims=(HeldClaim(uuid4(), ("Adding to my watchlist today.",)),),
    )

    assert label_case(rows).retractions == [
        "claim:old-ai-memory",
        "claim:pseudo-theme",
        "source:43->attempt:old",
    ]


def test_a_claim_the_final_selection_still_assigns_is_not_retracted():
    old, new = uuid4(), uuid4()
    spans = ("Memory prices rose.",)
    rows = replace(
        EMPTY,
        claim_anchors={"ai-memory": "memory prices"},
        assignments=(
            AssignmentRow(old, COPPER.theme_id, spans),
            AssignmentRow(new, COPPER.theme_id, spans),
        ),
        selections=(SelectionRow("45", "45", new, "complete", "complete"),),
        served=((AttemptRef("45", old, "first"),), (AttemptRef("45", new, "complete"),)),
    )

    outcome = label_case(rows)

    assert outcome.retractions == ["source:45->attempt:first"]
    assert outcome.assignments == ["claim:ai-memory->theme:copper"]


def test_anchor_themes_and_relationships_count_only_when_the_case_reaches_them():
    copper = replace(COPPER, in_anchor=True)
    gold = ThemeRow(uuid4(), "Gold", in_anchor=True)
    attempt = uuid4()
    rows = replace(
        EMPTY,
        claim_anchors={"miners": "Copper miners"},
        themes=(copper, gold, MINERS),
        relationships=(
            RelationshipRow(gold.theme_id, copper.theme_id, "distinct", in_anchor=True),
            RelationshipRow(MINERS.theme_id, copper.theme_id, "specialization"),
        ),
        assignments=(AssignmentRow(attempt, copper.theme_id, ("Copper miners expand.",)),),
        selections=(SelectionRow("s", "f", attempt, "a", "a"),),
    )

    outcome = label_case(rows)

    assert outcome.identities == ["theme:copper", "theme:copper-miners"]
    assert outcome.relationships == [
        "theme:copper-miners|theme:copper|narrower",
        "theme:copper-miners|theme:copper|specialization",
        "theme:copper|theme:copper-miners|broader",
    ]


def test_a_case_theme_named_like_an_anchor_theme_is_its_duplicate():
    anchor = ThemeRow(uuid4(), "AI Memory", in_anchor=True)
    created = ThemeRow(uuid4(), "AI memory")

    assert label_case(replace(EMPTY, themes=(anchor, created))).identities == [
        "theme:ai-memory-duplicate"
    ]


def test_a_retired_theme_never_takes_a_live_theme_label():
    # A merge retires same-name themes, and they were created first.
    retired = ThemeRow(uuid4(), "Artificial Intelligence", in_anchor=True, retired=True)
    live = ThemeRow(uuid4(), "Artificial Intelligence", in_anchor=True)
    created = ThemeRow(uuid4(), "Accelerator")
    rows = replace(
        EMPTY,
        themes=(retired, live, created),
        relationships=(
            RelationshipRow(created.theme_id, live.theme_id, "specialization"),
        ),
    )

    assert label_case(rows).identities == [
        "theme:accelerator",
        "theme:artificial-intelligence",
    ]


def test_a_case_that_reaches_a_retired_theme_fails_loudly():
    retired = ThemeRow(uuid4(), "Artificial Intelligence", in_anchor=True, retired=True)
    created = ThemeRow(uuid4(), "Accelerator")
    rows = replace(
        EMPTY,
        themes=(retired, created),
        relationships=(
            RelationshipRow(created.theme_id, retired.theme_id, "specialization"),
        ),
    )

    with pytest.raises(KeyError):
        label_case(rows)


def test_an_unreached_retired_theme_does_not_break_the_export():
    retired = ThemeRow(uuid4(), "Stale Theme", retired=True)
    created = ThemeRow(uuid4(), "Accelerator")

    labels = label_case(replace(EMPTY, themes=(retired, created)))

    assert "theme:accelerator" in labels.identities
    assert all("stale" not in label for label in labels.identities)


def test_label_evidence_maps_labels_to_rows_and_lists_claims_no_anchor_quotes():
    attempt, quoted, unquoted, review = uuid4(), uuid4(), uuid4(), uuid4()
    rows = replace(
        EMPTY,
        claim_anchors={"miners": "Copper miners"},
        assignments=(
            AssignmentRow(attempt, MINERS.theme_id, ("Copper miners expand.",), quoted),
            AssignmentRow(attempt, COPPER.theme_id, ("Prices rose.",), unquoted),
        ),
        selections=(SelectionRow("s", "f", attempt, "a", "a"),),
        held_claims=(HeldClaim(review, ("Not an exposure.",)),),
    )

    evidence = label_evidence(rows)

    assert evidence["labels"]["assignments"] == {
        "claim:miners->theme:copper-miners": [str(quoted)]
    }
    assert evidence["labels"]["identities"]["theme:copper-miners"] == [
        str(MINERS.theme_id)
    ]
    assert evidence["labels"]["interpretation_selections"]["source:s->attempt:a"] == [
        str(attempt)
    ]
    assert evidence["unlabeled"] == sorted([str(unquoted), str(review)])


class LiveProvider:
    def __init__(self):
        self.calls = 0

    def extract(self, *, evidence, policy_version, answer_schema):
        self.calls += 1
        return {
            "status": "successful_empty",
            "candidates": [],
            "provider_request_id": f"live-{self.calls}",
            "actual_cost": Decimal("0.002"),
        }


def _extract_request(packet_id, text="Copper demand is rising."):
    return {
        "evidence": {"evidence_packet_id": packet_id, "original_text": text},
        "policy_version": "economic-extraction-v2",
        "answer_schema": {"type": "object"},
    }


def test_replay_serves_the_recorded_response_for_any_packet_id():
    live = LiveProvider()
    recorder = CassetteProvider(record_with=live)
    recorded = recorder.extract(**_extract_request("packet-a"))

    replayed = CassetteProvider(recorder.entries).extract(**_extract_request("packet-b"))

    assert replayed == recorded
    assert replayed["provider_request_id"] == "live-1"
    assert live.calls == 1


def test_recording_replays_a_request_it_already_holds():
    live = LiveProvider()
    recorder = CassetteProvider(record_with=live)
    first = recorder.extract(**_extract_request("packet-a"))

    again = recorder.extract(**_extract_request("packet-b"))

    assert again == first
    assert live.calls == 1
    assert len(recorder.entries) == 1


def test_recording_keeps_only_the_entries_this_run_used():
    live = LiveProvider()
    held = CassetteProvider(record_with=live)
    held.extract(**_extract_request("packet-a"))
    held.extract(**_extract_request("packet-a", text="Stale post."))

    rerun = CassetteProvider(held.entries, record_with=live)
    rerun.extract(**_extract_request("packet-b"))
    rerun.extract(**_extract_request("packet-b", text="New post."))

    assert live.calls == 3
    texts = [e["request"]["evidence"]["original_text"] for e in rerun.used_entries()]
    assert texts == ["Copper demand is rising.", "New post."]


def test_replay_miss_raises_for_an_unrecorded_request():
    recorder = CassetteProvider(record_with=LiveProvider())
    recorder.extract(**_extract_request("packet-a"))

    with pytest.raises(CassetteMiss):
        CassetteProvider(recorder.entries).extract(
            **_extract_request("packet-a", text="Copper miners are expanding.")
        )


@pytest.mark.parametrize(
    ("module", "name", "value"),
    [
        ("app.services.economic_taxonomy_llm_provider", "_EXTRACTION_SYSTEM", "new prompt"),
        ("app.services.economic_taxonomy_llm_provider", "MAX_OUTPUT_TOKENS", 16_000),
        (
            "app.services.economic_taxonomy_llm_provider",
            "CLAUDE_HAIKU_55",
            ModelConfig(model_id="anthropic/claude-sonnet-5-5"),
        ),
        ("app.services.social_anthropic_llm", "EFFORT", "high"),
    ],
)
def test_replay_misses_after_the_prompt_or_model_settings_change(
    monkeypatch, module, name, value
):
    recorder = CassetteProvider(record_with=LiveProvider())
    recorder.extract(**_extract_request("packet-a"))
    monkeypatch.setattr(f"{module}.{name}", value)

    with pytest.raises(CassetteMiss):
        CassetteProvider(recorder.entries).extract(**_extract_request("packet-a"))


@pytest.mark.parametrize(
    ("operation", "prompt", "request_"),
    [
        (
            "review",
            "_REVIEW_SYSTEM",
            {
                "extraction": {"candidates": []},
                "policy_version": "claim-review-v1",
                "facet_catalog_semantic_hash": "facets",
            },
        ),
        (
            "resolve",
            "_RESOLVE_SYSTEM",
            {
                "claims": [{"claim_ref": "k1", "candidates": [{"ref": "c1"}]}],
                "policy_version": "economic-resolver-v2",
                "answer_schema": {"type": "object"},
            },
        ),
    ],
)
def test_replay_misses_after_the_review_or_resolve_prompt_changes(
    monkeypatch, operation, prompt, request_
):
    recorder = CassetteProvider(record_with=Mock(**{operation: Mock(return_value={})}))
    getattr(recorder, operation)(**request_)
    assert getattr(CassetteProvider(recorder.entries), operation)(**request_) == {}
    monkeypatch.setattr(f"app.services.economic_taxonomy_llm_provider.{prompt}", "new")

    with pytest.raises(CassetteMiss):
        getattr(CassetteProvider(recorder.entries), operation)(**request_)


def test_replay_miss_escapes_the_extractor_instead_of_becoming_a_provider_failure(
    db_session,
):
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="shadow",
            processing_head_revision=1,
            authority_epoch=1,
            writes_fenced=False,
            rollback_state="ready",
        )
    )
    db_session.flush()
    admitted = EconomicSourceAdmissionService(db_session).admit_content(
        EvidenceAdmission(
            provider="news",
            canonical_item_id="benchmark-miss",
            capture_route="benchmark",
            original_text="Copper demand is rising.",
            preparation_version="benchmark-v1",
            captured_at=NOW,
            available_at=NOW,
            evidence_channels=("fundamental",),
        )
    )
    request = EconomicTaxonomyWorkRepository(db_session).enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    db_session.commit()
    extractor = EconomicExposureExtractor(
        SessionLocal,
        provider=CassetteProvider([]),
        extraction_policy_version="economic-extraction-v2",
        approved_dimensions={"commodity"},
    )

    with pytest.raises(CassetteMiss):
        extractor.extract(request.id)


def test_supplied_provider_keeps_the_deployed_pipeline_policies(db_session, monkeypatch):
    repository = EconomicTaxonomyRepository(db_session)
    taxonomy = repository.seal_draft(
        repository.create_draft(actor="benchmark:test", reason="pipeline").id
    )
    db_session.add(
        TaxonomyAuthority(
            id=1,
            mode="shadow",
            processing_taxonomy_version_id=taxonomy.id,
            processing_head_revision=1,
            authority_epoch=1,
            writes_fenced=False,
            rollback_state="ready",
        )
    )
    db_session.commit()
    monkeypatch.setattr(
        "app.services.economic_taxonomy_llm_provider.build_economic_taxonomy_provider",
        lambda _session_factory: (Mock(), Mock()),
    )
    deployed = build_default_economic_taxonomy_pipeline(SessionLocal)
    monkeypatch.setattr(
        "app.services.economic_taxonomy_llm_provider.build_economic_taxonomy_provider",
        Mock(side_effect=AssertionError("a supplied provider needs no credentials")),
    )
    provider = CassetteProvider([])

    supplied = build_default_economic_taxonomy_pipeline(SessionLocal, provider=provider)

    assert supplied.extractor.provider is provider
    assert supplied.reviewer.provider is provider
    assert supplied.extractor.reservations is None
    assert supplied.reviewer.reservations is None
    assert supplied.processor.provider is provider

    def policies(pipeline):
        processor = pipeline.processor
        return (
            pipeline.extractor.extraction_policy_version,
            pipeline.reviewer.claim_review_policy_version,
            processor.resolver_policy_version,
            processor.naming_policy_version,
            processor.derivation_policy_version,
            processor.lifecycle_policy_version,
        )

    assert policies(supplied) == policies(deployed)


FIXTURES = Path(__file__).parents[1] / "fixtures" / "economic_taxonomy"


def test_scenario_loader_rejects_a_file_that_carries_a_theme_label(tmp_path):
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenario_version": 1, "cases": [{"name": "theme:copper"}]}))

    with pytest.raises(ValueError, match="outcome"):
        load_scenarios(path)


POST_42 = {
    "alias": "policy-v1",
    "source": "42",
    "admission": {
        "provider": "news",
        "canonical_item_id": "benchmark-post-42",
        "capture_route": "benchmark",
        "original_text": "AI memory demand is rising.",
        "preparation_version": "benchmark-v1",
    },
}
REQUEUE_42 = {"alias": "policy-v2", "source": "42", "requeue": True}


def _scenario_file(tmp_path, steps):
    case = {"name": "x", "claim_anchors": {}, "steps": steps}
    path = tmp_path / "scenarios.json"
    path.write_text(json.dumps({"scenario_version": 1, "cases": [case]}))
    return path


def test_a_requeue_step_admits_nothing_and_resolver_off_is_parsed(tmp_path):
    steps = [{**POST_42, "resolver": "off"}, REQUEUE_42]

    first, requeue = load_scenarios(_scenario_file(tmp_path, steps))["x"].steps

    assert (first.requeue, first.resolver) == (False, False)
    assert (requeue.requeue, requeue.resolver, requeue.admission) == (True, True, None)


@pytest.mark.parametrize(
    "steps",
    [
        [POST_42, {**POST_42, "alias": "policy-v2", "requeue": True}],
        [{"alias": "policy-v1", "source": "42"}],
        [REQUEUE_42],
        [{**POST_42, "requeue": 1}],
        [{**POST_42, "resolver": "auto"}],
        [{**POST_42, "reqeue": True}],
    ],
    ids=[
        "requeue_with_admission",
        "no_admission",
        "requeue_before_admission",
        "requeue_not_bool",
        "unknown_resolver",
        "unknown_key",
    ],
)
def test_scenario_loader_rejects_an_invalid_step(tmp_path, steps):
    with pytest.raises(ValueError, match="invalid benchmark step"):
        load_scenarios(_scenario_file(tmp_path, steps))


PRODUCIBLE_CASES = {
    "copper_relationship_direction",
    "pseudo_theme_rejection",
    "ai_memory_cooccurrence",
    "successful_empty_correction",
    "late_archive_after_corrected_empty_benchmark",
    "less_complete_recapture",
    "duplicate_route_deduplication",
    "tanker_segmentation",
    "ai_security_mechanism_contrast",
    "ai_memory_hbm_specificity",
    "same_source_reclassification",
}


def test_migration_scenarios_cover_exactly_the_migration_producer_cases(tmp_path):
    fixtures = json.loads((FIXTURES / "contract_cases.json").read_text())
    scenarios = load_migration_scenarios(FIXTURES / "migration_benchmark_scenarios.json")
    path = tmp_path / "scenarios.json"
    case = {"name": "x", "themes": {}, "steps": [{"kind": "requeue"}]}
    path.write_text(json.dumps({"scenario_version": 1, "cases": [case]}))

    assert set(scenarios) == {
        row["name"] for row in fixtures["benchmark_cases"] if row.get("producer") == "migration"
    }
    assert not set(scenarios) & PRODUCIBLE_CASES
    with pytest.raises(ValueError, match="unknown step kind"):
        load_migration_scenarios(path)


def test_every_producible_case_has_a_scenario_whose_anchors_quote_its_posts():
    scenarios = load_scenarios(FIXTURES / "benchmark_scenarios.json")

    assert set(scenarios) == PRODUCIBLE_CASES
    for scenario in scenarios.values():
        texts = [
            step.admission.original_text.casefold()
            for step in scenario.steps
            if step.admission is not None
        ]
        for alias, phrase in scenario.claim_anchors.items():
            assert any(phrase.casefold() in text for text in texts), (scenario.name, alias)


def test_every_scenario_names_a_benchmark_case_and_admits_its_steps_in_order():
    scenarios = load_scenarios(FIXTURES / "benchmark_scenarios.json")
    fixtures = json.loads((FIXTURES / "contract_cases.json").read_text())

    assert set(scenarios) <= {case["name"] for case in fixtures["benchmark_cases"]}
    copper = scenarios["copper_relationship_direction"]
    assert [step.alias for step in copper.steps] == ["copper-demand", "copper-miners"]
    assert all(isinstance(step.admission, EvidenceAdmission) for step in copper.steps)

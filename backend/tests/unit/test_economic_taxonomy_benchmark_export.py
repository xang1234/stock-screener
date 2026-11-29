from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

from app.services.economic_taxonomy_benchmark_export import (
    AssignmentRow,
    AttemptRef,
    CaseRows,
    RelationshipRow,
    SelectionRow,
    ThemeRow,
    label_case,
)

COPPER = ThemeRow(theme_id=uuid4(), display_name="Copper")
MINERS = ThemeRow(theme_id=uuid4(), display_name="Copper Miners")
EMPTY = CaseRows(
    claim_anchors={},
    themes=(COPPER, MINERS),
    relationships=(),
    assignments=(),
    selections=(),
    served=(),
    held_claim_spans=(),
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
        held_claim_spans=(("Adding to my watchlist today.",),),
    )

    assert label_case(rows).retractions == [
        "claim:old-ai-memory",
        "claim:pseudo-theme",
        "source:43->attempt:old",
    ]

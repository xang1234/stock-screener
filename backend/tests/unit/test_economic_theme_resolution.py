from __future__ import annotations

from uuid import uuid4

from app.services.economic_theme_resolution import (
    ResolutionCandidate,
    resolve_candidate,
)


def _existing(name: str) -> ResolutionCandidate:
    return ResolutionCandidate(
        theme_id=uuid4(),
        display_name=name,
        definition=f"{name} exposure.",
        mechanism=f"{name} economics.",
        normalized_facets={},
    )


def test_proposed_copper_is_broader_than_existing_copper_miners():
    result = resolve_candidate(
        proposed={"display_name": "Copper", "normalized_facets": {}},
        existing=_existing("Copper Miners"),
    )

    assert result.outcome == "broader"


def test_proposed_copper_miners_is_specialization_of_existing_copper():
    result = resolve_candidate(
        proposed={"display_name": "Copper Miners", "normalized_facets": {}},
        existing=_existing("Copper"),
    )

    assert result.outcome == "specialization"


def test_similarity_alone_does_not_authorize_equivalence():
    result = resolve_candidate(
        proposed={"display_name": "AI Memory", "normalized_facets": {}},
        existing=_existing("Memory"),
    )

    assert result.outcome == "specialization"


def test_exact_alias_with_compatible_new_facet_reuses_identity():
    existing = ResolutionCandidate(
        theme_id=uuid4(),
        display_name="Memory",
        definition="Memory exposure.",
        mechanism="Memory economics.",
        normalized_facets={"industry": "memory_semiconductors"},
        aliases=("DRAM",),
    )

    result = resolve_candidate(
        proposed={
            "display_name": "DRAM",
            "normalized_facets": {
                "industry": "memory_semiconductors",
                "end_market": "artificial_intelligence",
            },
        },
        existing=existing,
    )

    assert result.outcome == "equivalent"
    assert result.target_theme_id == existing.theme_id


def _faceted(name: str, infrastructure: str) -> ResolutionCandidate:
    return ResolutionCandidate(
        theme_id=uuid4(),
        display_name=name,
        definition=f"{name} exposure.",
        mechanism=f"{name} economics.",
        normalized_facets={"infrastructure": infrastructure},
    )


def test_plural_spelling_resolves_to_the_singular_theme():
    existing = _faceted("Data Center", "data_center")

    result = resolve_candidate(
        proposed={
            "display_name": "Data Centers",
            "normalized_facets": {"infrastructure": "data_centers"},
        },
        existing=existing,
    )

    assert result.outcome == "equivalent"
    assert result.target_theme_id == existing.theme_id


def test_plurals_resolve_to_the_singular_theme():
    for plural, singular in (
        ("TPUs", "TPU"),
        ("GPUs", "GPU"),
        ("EVs", "EV"),
        ("PCs", "PC"),
        ("LLMs", "LLM"),
        ("Chips", "Chip"),
        ("Modules", "Module"),
        ("Substrates", "Substrate"),
    ):
        result = resolve_candidate(
            proposed={"display_name": plural, "normalized_facets": {}},
            existing=_existing(singular),
        )

        assert result.outcome == "equivalent", plural


def test_words_ending_in_s_that_are_not_plurals_stay_distinct():
    # "Gas" is not the plural of gallium's symbol, and "Glass" keeps its "ss".
    for proposed, existing in (
        ("Gas", "Ga"),
        ("Glass", "Glas"),
        ("Bus", "Bu"),
        ("EMS", "EM"),
        ("CMOS", "CMO"),
        ("BIOS", "BIO"),
        ("RTOS", "RTO"),
        ("ITS", "IT"),
        ("H2S", "H2"),
        ("Arms", "Arm"),
        ("News", "New"),
    ):
        result = resolve_candidate(
            proposed={"display_name": proposed, "normalized_facets": {}},
            existing=_existing(existing),
        )

        assert result.outcome == "distinct", proposed


def test_reordered_or_missing_facet_words_are_a_conflict():
    existing = _faceted("Memory Chip", "memory_chip")

    for value in ("chip_memory", None):
        result = resolve_candidate(
            proposed={
                "display_name": "Memory Chip",
                "normalized_facets": {"infrastructure": value},
            },
            existing=existing,
        )

        assert result.outcome == "distinct", value

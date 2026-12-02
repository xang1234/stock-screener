from __future__ import annotations

from app.services.economic_taxonomy_seed import INITIAL_DIMENSIONS
from app.services.economic_theme_naming import name_candidate


def _snapshot():
    return {
        "dimensions": [{"key": key} for key in INITIAL_DIMENSIONS],
        "facet_values": [
            {
                "dimension_key": "end_market",
                "normalized_value": "artificial_intelligence",
                "display_value": "AI",
            },
            {
                "dimension_key": "industry",
                "normalized_value": "memory_semiconductors",
                "display_value": "Memory",
            },
            {
                "dimension_key": "product",
                "normalized_value": "hbm",
                "display_value": "HBM",
            },
            {
                "dimension_key": "technology",
                "normalized_value": "artificial_intelligence",
                "display_value": "Artificial Intelligence",
            },
        ],
    }


def test_ai_memory_uses_end_market_and_industry():
    result = name_candidate(
        facets={"end_market": "AI", "industry": "Memory", "product": None},
        snapshot=_snapshot(),
    )

    assert result.display_name == "AI Memory"
    assert result.normalized_facets == {
        "end_market": "artificial_intelligence",
        "industry": "memory_semiconductors",
    }
    assert "technology" not in result.normalized_facets


def test_hbm_names_a_claim_that_also_names_ai_memory():
    result = name_candidate(
        facets={"end_market": "AI", "industry": "Memory", "product": "HBM"},
        snapshot=_snapshot(),
    )

    assert result.display_name == "HBM"
    assert result.normalized_facets["product"] == "hbm"


def test_hbm_outranks_plain_memory():
    result = name_candidate(
        facets={"industry": "Memory", "product": "high-bandwidth memory"},
        snapshot=_snapshot(),
    )

    assert result.display_name == "HBM"


def test_ai_with_hbm_but_no_memory_industry_is_hbm():
    result = name_candidate(
        facets={"end_market": "AI", "product": "HBM"},
        snapshot=_snapshot(),
    )

    assert result.display_name == "HBM"


def test_ai_technology_within_an_industry_names_the_ai_compound():
    def named(facets):
        return name_candidate(facets=facets, snapshot=_snapshot())

    security = named({"technology": "AI", "industry": "security", "product": "model firewalls"})

    assert (security.display_name, security.defining_facets) == (
        "AI Security",
        {"technology": "artificial_intelligence", "industry": "security"},
    )
    assert named({"technology": "AI"}).display_name == "Artificial Intelligence"
    assert named({"technology": "AI", "industry": "memory"}).display_name == "AI Memory"


def test_an_industry_that_restates_ai_or_memory_never_doubles_the_name():
    def named(industry):
        return name_candidate(
            facets={"technology": "AI", "industry": industry}, snapshot=_snapshot()
        ).display_name

    assert named("AI chip") == "AI Chip"
    assert named("AI") == "Artificial Intelligence"
    assert named("artificial intelligence") == "Artificial Intelligence"
    assert named("HBM suppliers") == "Artificial Intelligence"
    assert named("AI memory") == "Artificial Intelligence"


def test_ai_industry_spellings_share_one_defining_facet():
    def named(industry):
        result = name_candidate(
            facets={"technology": "AI", "industry": industry}, snapshot=_snapshot()
        )
        return result.display_name, result.defining_facets

    assert named("AI chip") == named("chip") == (
        "AI Chip",
        {"technology": "artificial_intelligence", "industry": "chip"},
    )


def test_ai_technology_in_the_memory_industry_is_ai_memory():
    named = name_candidate(
        facets={"technology": "AI", "industry": "memory"}, snapshot=_snapshot()
    )

    assert (named.display_name, named.defining_facets) == (
        "AI Memory",
        {"industry": "memory_semiconductors"},
    )


def test_an_ai_product_names_the_product_whichever_facet_holds_ai():
    for ai_facet in ("end_market", "technology"):
        named = name_candidate(
            facets={ai_facet: "AI", "product": "accelerator"}, snapshot=_snapshot()
        )

        assert (named.display_name, named.defining_facets) == (
            "Accelerator",
            {"product": "accelerator"},
        )


def test_a_memory_product_names_the_theme_over_the_memory_industry():
    # Owner decision on #833: the most specific facet names the theme.
    for facets in (
        {"industry": "memory", "product": "DRAM", "supply_chain": "inventories"},
        {"end_market": "AI", "industry": "memory", "product": "DRAM"},
        {"technology": "AI", "industry": "memory", "product": "DRAM"},
    ):
        named = name_candidate(facets=facets, snapshot=_snapshot())

        assert (named.display_name, named.defining_facets) == (
            "DRAM",
            {"product": "dram"},
        )


def test_a_product_or_technology_names_the_theme_over_industry_and_end_market():
    # Owner decision on #833, as a general rule: the most specific facet names
    # the theme. A product outranks a technology, and both outrank the
    # industry and the end market, memory included.
    for facets, expected in (
        (
            {"industry": "semiconductors", "technology": "co-packaged optics"},
            ("Co Packaged Optics", {"technology": "co_packaged_optics"}),
        ),
        (
            {"end_market": "AI", "technology": "co-packaged optics"},
            ("Co Packaged Optics", {"technology": "co_packaged_optics"}),
        ),
        (
            {"industry": "memory", "technology": "NAND flash"},
            ("NAND Flash", {"technology": "nand_flash"}),
        ),
        (
            {"end_market": "AI", "industry": "memory", "technology": "NAND flash"},
            ("NAND Flash", {"technology": "nand_flash"}),
        ),
        (
            {
                "industry": "semiconductors",
                "product": "optical transceivers",
                "technology": "co-packaged optics",
            },
            ("Optical Transceivers", {"product": "optical_transceivers"}),
        ),
        (
            {"end_market": "AI", "industry": "memory", "product": "DRAM", "technology": "EUV"},
            ("DRAM", {"product": "dram"}),
        ),
    ):
        for ordered in (facets, dict(reversed(facets.items()))):
            named = name_candidate(facets=ordered, snapshot=_snapshot())

            assert (named.display_name, named.defining_facets) == expected, ordered


def test_compounds_keep_naming_over_a_specific_facet():
    def named(facets):
        return name_candidate(facets=facets, snapshot=_snapshot()).display_name

    assert named({"technology": "AI", "industry": "security", "product": "model firewalls"}) == "AI Security"
    assert named({"commodity": "copper", "industry": "miners", "technology": "SX-EW"}) == "Copper Miners"


def test_a_product_that_only_restates_memory_keeps_the_memory_name():
    for facets, expected in (
        ({"end_market": "AI", "industry": "memory", "product": "memory"}, "AI Memory"),
        ({"industry": "memory", "product": "memory semiconductors"}, "Memory"),
        ({"industry": "memory", "product": "memory chips"}, "Memory"),
        ({"industry": "memory", "technology": "semiconductor memories"}, "Memory"),
        ({"end_market": "AI", "industry": "memory", "product": "AI memory"}, "AI Memory"),
        ({"industry": "memory", "product": "AI memory chips"}, "AI Memory"),
        ({"industry": "memory", "technology": "AI memory"}, "AI Memory"),
    ):
        named = name_candidate(facets=facets, snapshot=_snapshot())

        assert (named.display_name, named.defining_facets) == (
            expected,
            {"industry": "memory_semiconductors"},
        ), facets


def test_a_specific_memory_product_names_the_theme():
    for raw, expected in (
        ("DRAM", "DRAM"),
        ("NAND flash", "NAND Flash"),
        ("DRAM memory", "DRAM Memory"),
        ("HBM3E", "HBM3E"),
    ):
        named = name_candidate(
            facets={"end_market": "AI", "industry": "memory", "product": raw},
            snapshot=_snapshot(),
        )

        assert (named.display_name, list(named.defining_facets)) == (expected, ["product"])


def test_commodity_and_industry_name_the_compound():
    for industry in ("miners", "Copper miners"):
        result = name_candidate(
            facets={"commodity": "Copper", "industry": industry},
            snapshot=_snapshot(),
        )

        assert result.display_name == "Copper Miners"


def test_commodity_alone_names_the_commodity():
    result = name_candidate(
        facets={"commodity": "copper", "infrastructure": "grid buildouts"},
        snapshot=_snapshot(),
    )

    assert result.display_name == "Copper"


def test_unknown_dimension_preserves_candidate_and_opens_proposal():
    result = name_candidate(facets={"moon_phase": "waxing"}, snapshot=_snapshot())

    assert result.candidate is not None
    assert result.candidate.raw_facets == {"moon_phase": "waxing"}
    assert result.failure_code == "unknown_dimension"
    assert result.proposal.dimension_key == "moon_phase"
    assert result.proposal.raw_value == "waxing"


def test_provider_receives_only_validated_facets_and_mechanism():
    received = {}

    def provider_namer(*, mechanism, facets):
        received["mechanism"] = mechanism
        received["facets"] = dict(facets)
        return "AI Memory"

    result = name_candidate(
        facets={"end_market": "AI", "industry": "Memory"},
        mechanism="AI demand increases memory intensity",
        snapshot=_snapshot(),
        provider_namer=provider_namer,
    )

    assert result.display_name == "AI Memory"
    assert received == {
        "mechanism": "AI demand increases memory intensity",
        "facets": {
            "end_market": "artificial_intelligence",
            "industry": "memory_semiconductors",
        },
    }


def test_provider_is_not_called_without_a_validated_mechanism():
    called = False

    def provider_namer(**_inputs):
        nonlocal called
        called = True
        return "Memory"

    result = name_candidate(
        facets={"industry": "Memory"},
        mechanism="  ",
        snapshot=_snapshot(),
        provider_namer=provider_namer,
    )

    assert called is False
    assert result.failure_code == "requires_naming_review"


def test_provider_cannot_introduce_unsupported_hbm_specificity():
    result = name_candidate(
        facets={"end_market": "AI", "industry": "Memory"},
        mechanism="AI demand increases memory intensity",
        snapshot=_snapshot(),
        provider_namer=lambda **_inputs: "AI HBM",
    )

    assert result.display_name is None
    assert result.failure_code == "requires_naming_review"
    assert result.candidate is not None


def test_provider_returned_facets_must_equal_validated_input():
    result = name_candidate(
        facets={"industry": "Memory"},
        mechanism="Memory supply and demand",
        snapshot=_snapshot(),
        provider_namer=lambda **_inputs: {
            "display_name": "AI Memory",
            "facets": {
                "industry": "memory_semiconductors",
                "end_market": "artificial_intelligence",
            },
        },
    )

    assert result.failure_code == "requires_naming_review"
    assert result.display_name is None


def _existing(name, facets):
    from uuid import uuid4

    from app.services.economic_theme_resolution import ResolutionCandidate

    return ResolutionCandidate(uuid4(), name, "", "", facets)


def _resolve(facets, existing):
    from app.services.economic_theme_resolution import resolve_candidate

    named = name_candidate(facets=facets, snapshot=_snapshot())
    return resolve_candidate(
        proposed={
            "display_name": named.display_name,
            "normalized_facets": named.defining_facets,
        },
        candidates=[existing],
    )


def test_an_hbm_claim_in_another_end_market_joins_the_hbm_theme():
    existing = _existing("HBM", {"product": "hbm", "end_market": "high_performance_computing"})

    result = _resolve({"end_market": "AI", "industry": "memory", "product": "HBM"}, existing)

    assert (result.outcome, result.target_theme_id) == ("equivalent", existing.theme_id)


def test_a_dram_claim_joins_the_dram_theme_instead_of_becoming_its_parent():
    # #833: named "Memory" from the industry, this claim made Memory Dram's parent.
    dram = _existing("Dram", {"product": "dram"})

    result = _resolve(
        {"industry": "memory", "product": "DRAM", "supply_chain": "inventories"}, dram
    )

    assert (result.outcome, result.target_theme_id) == ("equivalent", dram.theme_id)


def test_a_generic_ai_memory_product_joins_the_ai_memory_theme():
    # Named from the product "AI memory", the claim conflicted with this
    # theme's product facet and split AI Memory in two.
    existing = _existing(
        "AI Memory",
        {"end_market": "artificial_intelligence", "industry": "memory_semiconductors", "product": "nand"},
    )

    result = _resolve({"end_market": "AI", "industry": "memory", "product": "AI memory"}, existing)

    assert (result.outcome, result.target_theme_id) == ("equivalent", existing.theme_id)


def test_ai_technology_memory_joins_an_ai_memory_theme_from_ai_demand():
    existing = _existing(
        "AI Memory",
        {
            "end_market": "data_centers",
            "technology": "artificial_intelligence",
            "industry": "memory_semiconductors",
        },
    )

    result = _resolve({"end_market": "AI", "industry": "memory"}, existing)

    assert (result.outcome, result.target_theme_id) == ("equivalent", existing.theme_id)


def test_both_copper_miner_spellings_join_one_theme():
    first = name_candidate(facets={"commodity": "Copper", "industry": "Copper miners"}, snapshot=_snapshot())
    existing = _existing(first.display_name, first.defining_facets)

    result = _resolve({"commodity": "copper", "industry": "miners"}, existing)

    assert (result.outcome, result.target_theme_id) == ("equivalent", existing.theme_id)


def test_different_commodities_stay_distinct():
    existing = _existing("Copper Miners", {"commodity": "copper", "industry": "miners"})

    result = _resolve({"commodity": "gold", "industry": "miners"}, existing)

    assert result.outcome == "distinct"


def test_name_keeps_the_acronym_casing_the_claim_wrote():
    for raw, expected in (
        ("BTM", "BTM"),
        ("FC-BGA substrates", "FC-BGA Substrates"),
        ("AEC cables", "AEC Cables"),
        ("TPUs", "TPUs"),
    ):
        result = name_candidate(facets={"product": raw}, snapshot=_snapshot())

        assert result.display_name == expected
        assert result.normalized_facets["product"] == raw.casefold().replace(
            "-", "_"
        ).replace(" ", "_")


def test_an_all_caps_phrase_of_acronyms_keeps_them():
    result = name_candidate(facets={"product": "AI GPU"}, snapshot=_snapshot())

    assert result.display_name == "AI GPU"


def test_shouted_words_are_not_read_as_acronyms():
    for facets, expected in (
        ({"infrastructure": "DATA CENTERS"}, "Data Centers"),
        ({"infrastructure": "DATA-CENTERS"}, "Data Centers"),
        ({"commodity": "COPPER"}, "Copper"),
        ({"industry": "MEMORY"}, "Memory"),
    ):
        result = name_candidate(facets=facets, snapshot=_snapshot())

        assert result.display_name == expected, facets


def test_only_the_facets_the_name_stands_for_set_its_casing():
    result = name_candidate(
        facets={"product": "Gas turbines", "end_market": "GAS utilities"},
        snapshot=_snapshot(),
    )

    assert result.display_name == "Gas Turbines"

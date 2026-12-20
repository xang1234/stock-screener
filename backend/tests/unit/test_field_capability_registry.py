"""Unit tests for screening-field capability registry."""

from __future__ import annotations

import pytest

from app.services.field_capability_registry import (
    FieldCapabilityRegistryService,
    FALLBACK_BEHAVIOR_COMPUTED,
    FALLBACK_BEHAVIOR_FALLBACK,
    FALLBACK_BEHAVIOR_POLICY_EXCLUDED,
    FALLBACK_BEHAVIOR_PRIMARY,
    REASON_CODE_MISSING_SUPPORTED,
    REASON_CODE_NON_US_GAP,
    REASON_CODE_POLICY_EXCLUDED,
    SOURCE_TECHNICALS,
    SUPPORT_STATE_AVAILABLE,
    SUPPORT_STATE_COMPUTED,
    SUPPORT_STATE_MISSING,
    SUPPORT_STATE_PARTIAL,
    SUPPORT_STATE_SUPPORTED,
    SUPPORT_STATE_UNSUPPORTED,
    field_capability_registry,
)
from app.domain.providers.data_plan import (
    DATASET_FUNDAMENTALS,
    ProviderDataPlanRegistry,
    ProviderPlanStep,
)
from app.services.fundamentals_completeness import (
    field_source_map,
    field_tier_map,
    screening_fields,
)
from app.services.provider_routing_policy import (
    KNOWN_MARKETS,
    MARKET_AU,
    MARKET_CA,
    MARKET_CN,
    MARKET_DE,
    MARKET_HK,
    MARKET_IN,
    MARKET_JP,
    MARKET_KR,
    MARKET_MY,
    MARKET_SG,
    MARKET_TW,
    MARKET_US,
    POLICY_VERSION,
    PROVIDER_FINVIZ,
    PROVIDER_AKSHARE,
    PROVIDER_BAOSTOCK,
    PROVIDER_KRX,
    PROVIDER_OPENDART,
    PROVIDER_YFINANCE,
)


def _field_map(artifact: dict) -> dict:
    return {entry["field"]: entry for entry in artifact["fields"]}


def test_registry_is_versioned_and_shape_is_deterministic():
    artifact = field_capability_registry.artifact()

    assert artifact["registry_version"] == "2026.05.30.1"
    assert artifact["routing_policy_version"] == POLICY_VERSION
    assert artifact["markets"] == [
        MARKET_US,
        MARKET_HK,
        MARKET_IN,
        MARKET_JP,
        MARKET_KR,
        MARKET_TW,
        MARKET_CN,
        MARKET_CA,
        MARKET_DE,
        MARKET_SG,
        MARKET_AU,
        MARKET_MY,
    ]
    assert artifact["providers"] == [
        "finviz",
        "akshare",
        "baostock",
        "krx",
        "opendart",
        "yfinance",
        "technicals",
    ]
    assert artifact["field_count"] == len(artifact["fields"])
    assert artifact["field_count"] == len(screening_fields())


def test_registry_consumes_injected_provider_plan_registry():
    provider_plan_registry = ProviderDataPlanRegistry(
        plans={
            (MARKET_US, DATASET_FUNDAMENTALS): (
                ProviderPlanStep(PROVIDER_YFINANCE),
            ),
            (MARKET_HK, DATASET_FUNDAMENTALS): (
                ProviderPlanStep(PROVIDER_FINVIZ),
                ProviderPlanStep(PROVIDER_YFINANCE),
            ),
        },
        version="test-provider-plan-v1",
    )
    service = FieldCapabilityRegistryService(
        provider_plan_registry=provider_plan_registry,
        market_order=(MARKET_US, MARKET_HK),
    )

    artifact = service.artifact()
    market_cap = _field_map(artifact)["market_cap"]["markets"][MARKET_HK]

    assert artifact["provider_plan_version"] == "test-provider-plan-v1"
    assert artifact["providers"] == [PROVIDER_YFINANCE, PROVIDER_FINVIZ, SOURCE_TECHNICALS]
    assert market_cap["policy_provider_chain"] == [PROVIDER_FINVIZ, PROVIDER_YFINANCE]
    assert market_cap["fallback_behavior"] == FALLBACK_BEHAVIOR_FALLBACK
    assert market_cap["providers_before_canonical"] == [PROVIDER_FINVIZ]


def test_registry_enumerates_all_screening_fields_with_tier_and_source():
    artifact = field_capability_registry.artifact()
    by_field = _field_map(artifact)

    tiers = field_tier_map()
    sources = field_source_map()

    assert set(by_field.keys()) == set(screening_fields())
    for field in screening_fields():
        assert by_field[field]["tier"] == tiers[field]
        assert by_field[field]["canonical_source"] == sources[field]


def test_yfinance_core_field_is_partial_for_us_and_supported_for_asia():
    artifact = field_capability_registry.artifact()
    market_cap = _field_map(artifact)["market_cap"]["markets"]

    us = market_cap[MARKET_US]
    assert us["canonical_provider"] == PROVIDER_YFINANCE
    assert us["support_state"] == SUPPORT_STATE_PARTIAL
    assert us["fallback_behavior"] == FALLBACK_BEHAVIOR_FALLBACK
    assert us["canonical_provider_position"] == 1
    assert us["providers_before_canonical"] == [PROVIDER_FINVIZ]
    assert us["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL
    # Finviz can also supply market_cap in US and is primary in the chain.
    assert us["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_SUPPORTED

    for market in (
        MARKET_HK,
        MARKET_IN,
        MARKET_JP,
        MARKET_TW,
        MARKET_CA,
        MARKET_DE,
        MARKET_SG,
        MARKET_AU,
        MARKET_MY,
    ):
        row = market_cap[market]
        assert row["canonical_provider"] == PROVIDER_YFINANCE
        assert row["support_state"] == SUPPORT_STATE_SUPPORTED
        assert row["fallback_behavior"] == FALLBACK_BEHAVIOR_PRIMARY
        assert row["canonical_provider_position"] == 0
        assert row["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_SUPPORTED
        assert row["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_UNSUPPORTED

    kr = market_cap[MARKET_KR]
    assert kr["policy_provider_chain"] == [PROVIDER_KRX, PROVIDER_OPENDART, PROVIDER_YFINANCE]
    assert kr["provider_states"][PROVIDER_KRX] == SUPPORT_STATE_SUPPORTED
    assert kr["provider_states"][PROVIDER_OPENDART] == SUPPORT_STATE_UNSUPPORTED
    assert kr["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL

    cn = market_cap[MARKET_CN]
    assert cn["policy_provider_chain"] == [PROVIDER_AKSHARE, PROVIDER_YFINANCE, PROVIDER_BAOSTOCK]
    assert cn["provider_states"][PROVIDER_AKSHARE] == SUPPORT_STATE_SUPPORTED
    assert cn["provider_states"][PROVIDER_BAOSTOCK] == SUPPORT_STATE_PARTIAL
    assert cn["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL


def test_finviz_only_field_is_unsupported_for_non_us_markets():
    artifact = field_capability_registry.artifact()
    short_interest = _field_map(artifact)["short_interest"]["markets"]

    us = short_interest[MARKET_US]
    assert us["canonical_provider"] == PROVIDER_FINVIZ
    assert us["support_state"] == SUPPORT_STATE_SUPPORTED
    assert us["fallback_behavior"] == FALLBACK_BEHAVIOR_PRIMARY
    assert us["canonical_provider_position"] == 0

    for market in (
        MARKET_HK,
        MARKET_IN,
        MARKET_JP,
        MARKET_KR,
        MARKET_TW,
        MARKET_CN,
        MARKET_CA,
        MARKET_DE,
        MARKET_SG,
        MARKET_AU,
        MARKET_MY,
    ):
        row = short_interest[market]
        assert row["canonical_provider"] == PROVIDER_FINVIZ
        assert row["support_state"] == SUPPORT_STATE_UNSUPPORTED
        assert row["fallback_behavior"] == FALLBACK_BEHAVIOR_POLICY_EXCLUDED
        assert row["canonical_provider_position"] is None
        assert row["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_UNSUPPORTED


def test_technical_fields_are_computed_for_all_markets():
    artifact = field_capability_registry.artifact()
    rsi = _field_map(artifact)["rsi_14"]["markets"]

    us = rsi[MARKET_US]
    assert us["canonical_provider"] == SOURCE_TECHNICALS
    assert us["support_state"] == SUPPORT_STATE_COMPUTED
    assert us["fallback_behavior"] == FALLBACK_BEHAVIOR_COMPUTED
    assert us["canonical_provider_position"] is None
    assert us["provider_states"][SOURCE_TECHNICALS] == SUPPORT_STATE_COMPUTED
    # Finviz can provide RSI in US but technicals remain canonical.
    assert us["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_SUPPORTED
    assert us["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_UNSUPPORTED

    for market in (
        MARKET_HK,
        MARKET_IN,
        MARKET_JP,
        MARKET_KR,
        MARKET_TW,
        MARKET_CN,
        MARKET_CA,
        MARKET_DE,
        MARKET_SG,
        MARKET_AU,
        MARKET_MY,
    ):
        row = rsi[market]
        assert row["canonical_provider"] == SOURCE_TECHNICALS
        assert row["support_state"] == SUPPORT_STATE_COMPUTED
        assert row["fallback_behavior"] == FALLBACK_BEHAVIOR_COMPUTED
        assert row["canonical_provider_position"] is None
        assert row["provider_states"][SOURCE_TECHNICALS] == SUPPORT_STATE_COMPUTED
        assert row["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_UNSUPPORTED
        assert row["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_UNSUPPORTED


def test_registry_artifact_is_repeatable():
    first = field_capability_registry.artifact()
    second = field_capability_registry.artifact()
    assert first == second


def test_auxiliary_scan_field_is_enumerated():
    artifact = field_capability_registry.artifact()
    first_trade_date = _field_map(artifact)["first_trade_date"]["markets"]
    assert _field_map(artifact)["first_trade_date"]["tier"] == "auxiliary"

    us = first_trade_date[MARKET_US]
    assert us["canonical_provider"] == PROVIDER_YFINANCE
    assert us["support_state"] == SUPPORT_STATE_PARTIAL
    assert us["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL
    assert us["provider_states"][PROVIDER_FINVIZ] == SUPPORT_STATE_UNSUPPORTED

    for market in (
        MARKET_HK,
        MARKET_IN,
        MARKET_JP,
        MARKET_TW,
        MARKET_CA,
        MARKET_DE,
        MARKET_SG,
        MARKET_AU,
        MARKET_MY,
    ):
        row = first_trade_date[market]
        assert row["support_state"] == SUPPORT_STATE_SUPPORTED
        assert row["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_SUPPORTED

    kr = first_trade_date[MARKET_KR]
    assert kr["support_state"] == SUPPORT_STATE_PARTIAL
    assert kr["providers_before_canonical"] == [PROVIDER_KRX, PROVIDER_OPENDART]
    assert kr["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL

    cn = first_trade_date[MARKET_CN]
    assert cn["support_state"] == SUPPORT_STATE_PARTIAL
    assert cn["providers_before_canonical"] == [PROVIDER_AKSHARE]
    assert cn["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL


def test_china_native_core_and_statement_fields_are_explicitly_supported():
    artifact = field_capability_registry.artifact()
    by_field = _field_map(artifact)

    for field in ("market_cap", "shares_outstanding", "pe_ratio", "price_to_book", "eps_current"):
        row = by_field[field]["markets"][MARKET_CN]
        assert row["provider_states"][PROVIDER_AKSHARE] == SUPPORT_STATE_SUPPORTED
        assert row["provider_states"][PROVIDER_BAOSTOCK] in {
            SUPPORT_STATE_SUPPORTED,
            SUPPORT_STATE_PARTIAL,
        }

    for field in ("profit_margin", "gross_margin", "current_ratio", "quick_ratio"):
        states = by_field[field]["markets"][MARKET_CN]["provider_states"]
        assert states[PROVIDER_AKSHARE] == SUPPORT_STATE_SUPPORTED
        assert states[PROVIDER_BAOSTOCK] == SUPPORT_STATE_PARTIAL

    for field in ("roe", "roa", "debt_to_equity"):  # no comparable Chinese figure (#938)
        states = by_field[field]["markets"][MARKET_CN]["provider_states"]
        assert states[PROVIDER_AKSHARE] == states[PROVIDER_BAOSTOCK] == SUPPORT_STATE_UNSUPPORTED


def test_korea_opendart_statement_fields_are_explicitly_supported():
    artifact = field_capability_registry.artifact()
    revenue = _field_map(artifact)["revenue_current"]["markets"][MARKET_KR]

    assert revenue["policy_provider_chain"] == [PROVIDER_KRX, PROVIDER_OPENDART, PROVIDER_YFINANCE]
    assert revenue["provider_states"][PROVIDER_OPENDART] == SUPPORT_STATE_SUPPORTED
    assert revenue["provider_states"][PROVIDER_YFINANCE] == SUPPORT_STATE_PARTIAL

    by_field = _field_map(artifact)
    for field in ("revenue_growth", "quick_ratio"):
        if field in by_field:
            row = by_field[field]["markets"][MARKET_KR]
            assert row["provider_states"][PROVIDER_OPENDART] == SUPPORT_STATE_UNSUPPORTED


def test_non_us_missing_ownership_fields_surface_explicit_reason_codes():
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_HK,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP
    assert availability["insider_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["insider_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP
    assert availability["short_interest"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["short_interest"]["reason_code"] == REASON_CODE_POLICY_EXCLUDED


def test_present_non_us_ownership_field_is_marked_available():
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={"institutional_ownership": 42.5},
        market=MARKET_JP,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_AVAILABLE
    assert availability["institutional_ownership"]["reason_code"] is None


def test_us_missing_supported_ownership_field_is_marked_missing():
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_US,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_MISSING
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_MISSING_SUPPORTED


@pytest.mark.parametrize("market", sorted(KNOWN_MARKETS))
def test_derive_ownership_sentiment_availability_covers_every_known_market(market):
    """Regression for the weekly-ref DE workflow failure: when a new market
    was added to ``routing_policy.KNOWN_MARKETS`` but not to
    ``FieldCapabilityRegistryService.MARKET_ORDER``, ``entry.markets[market]``
    raised ``KeyError`` inside ``derive_ownership_sentiment_availability``.
    That cascaded through ``fundamentals_cache.store`` and the persistence
    step recorded 100% failure with empty ``provider_error_counts``, blocking
    the coverage gate.

    Iterating over ``KNOWN_MARKETS`` keeps the next added market from
    silently regressing — any market in the routing policy must also resolve
    in the capability registry."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=market,
    )
    assert isinstance(availability, dict)
    # Every entry must report a status; missing markets used to crash with
    # KeyError before this regression was filed.
    for field_name, info in availability.items():
        assert info.get("status"), (
            f"market={market} field={field_name} info={info}"
        )


def test_de_missing_ownership_fields_surface_non_us_gap_reason():
    """DE routes to yfinance only (no Finviz), so ownership/sentiment fields
    that are unavailable from Yahoo for non-US should surface the
    non-US-gap reason code rather than the US-style ``missing_supported``."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_DE,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP


def test_ca_missing_ownership_fields_surface_non_us_gap_reason():
    """CA routes to yfinance only — same non-US-gap classification as DE/HK."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_CA,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP


def test_sg_missing_ownership_fields_surface_non_us_gap_reason():
    """SG routes to yfinance only — same non-US-gap classification as DE/HK."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_SG,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP


def test_au_missing_ownership_fields_surface_non_us_gap_reason():
    """AU routes to yfinance only — same non-US-gap classification as SG/DE/HK."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_AU,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP


def test_my_missing_ownership_fields_surface_non_us_gap_reason():
    """MY routes to yfinance only — same non-US-gap classification as SG/DE/HK."""
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_MY,
    )
    assert availability["institutional_ownership"]["status"] == SUPPORT_STATE_UNSUPPORTED
    assert availability["institutional_ownership"]["reason_code"] == REASON_CODE_NON_US_GAP


def test_runtime_field_availability_omits_provider_execution_details():
    availability = field_capability_registry.derive_ownership_sentiment_availability(
        data={},
        market=MARKET_HK,
    )

    assert set(availability["institutional_ownership"]) == {
        "status",
        "reason_code",
        "support_state",
    }

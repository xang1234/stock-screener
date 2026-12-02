from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import unicodedata

from app.database import SessionLocal
from app.domain.economic_taxonomy.policy import DEPLOYED_POLICY_VERSIONS
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy_runtime import ProviderAttempt, TaxonomyAuthority
from app.services.economic_exposure_claim_review import EconomicExposureClaimReviewer
from app.services.economic_exposure_extraction import EconomicExposureExtractor
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_benchmark_export import CassetteProvider
from app.services.economic_taxonomy_seed import INITIAL_DIMENSIONS
import pytest
from sqlalchemy import select

NOW = datetime(2026, 9, 21, 8, 0, tzinfo=timezone.utc)
CASSETTE = (
    Path(__file__).parents[1] / "fixtures" / "economic_taxonomy" / "claim_review_cassette.json"
)


class Provider:
    def __init__(self, extraction, *reviews):
        self.extraction = extraction
        self.reviews = list(reviews)
        self.extract_count = 0
        self.review_count = 0

    def extract(self, *, evidence, policy_version, answer_schema=None):
        self.extract_count += 1
        return self.extraction

    def review(self, *, extraction, policy_version, facet_catalog_semantic_hash):
        self.review_count += 1
        return (
            self.reviews.pop(0)
            if self.reviews
            else {
                "decisions": [
                    {"candidate_key": row["candidate_key"], "decision": "accepted"}
                    for row in extraction["candidates"]
                ],
                "provider_request_id": f"review-{self.review_count}",
                "actual_cost": "0.01",
            }
        )


def _candidate(
    *,
    key="memory",
    name="Memory",
    facets=None,
    candidate_kind="economic_exposure",
    securities=None,
):
    return {
        "candidate_key": key,
        "display_name": name,
        "raw_facets": facets or {"industry": "Memory"},
        "mechanism": "Demand changes industry economics.",
        "evidence_spans": ["Memory pricing rose."],
        "relationship_evidence": [],
        "exposure_support": "direct",
        "development_support": "present",
        "candidate_kind": candidate_kind,
        "securities": (
            [{"security_id": 42, "symbol": "MU"}] if securities is None else securities
        ),
    }


def _provider_payload(candidate):
    return {
        "status": "accepted_candidates",
        "candidates": [candidate],
        "provider_request_id": "extract-1",
        "actual_cost": "0.01",
    }


class RecordedReview(Provider):
    """Scripted extraction; claim review answers come from Haiku's recorded responses."""

    def __init__(self, extraction):
        super().__init__(extraction)
        self.recorded = CassetteProvider(json.loads(CASSETTE.read_text())["entries"])

    def review(self, **request):
        return self.recorded.review(**request)


def _extraction(db_session, provider, grounding=None, text="Memory pricing rose."):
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
            provider="x",
            canonical_item_id="review-post",
            capture_route="legacy",
            original_text=text,
            preparation_version="prep-v1",
            grounding_snapshot=grounding
            or {"companies": [{"security_id": 42, "symbol": "MU"}]},
            captured_at=NOW,
            available_at=NOW,
        )
    )
    request = EconomicTaxonomyWorkRepository(db_session).enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    db_session.commit()
    extraction = EconomicExposureExtractor(
        SessionLocal,
        provider=provider,
        extraction_policy_version="extract-v1",
        approved_dimensions=INITIAL_DIMENSIONS,
    ).extract(request)
    return request, extraction


def _reviewer(provider, policy="review-v1"):
    return EconomicExposureClaimReviewer(
        SessionLocal,
        provider=provider,
        claim_review_policy_version=policy,
        approved_dimensions=INITIAL_DIMENSIONS,
    )


def test_dimension_definition_change_invalidates_claim_review_artifact(db_session):
    provider = Provider(_provider_payload(_candidate()))
    _request, extraction = _extraction(db_session, provider)
    reviewer = _reviewer(provider)

    first = reviewer.review(extraction, facet_hash="catalog-definition-v1")
    second = reviewer.review(extraction, facet_hash="catalog-definition-v2")

    assert first.id != second.id
    assert provider.review_count == 2


def test_exact_review_key_reuses_artifact_without_provider_call(db_session):
    provider = Provider(_provider_payload(_candidate()))
    _request, extraction = _extraction(db_session, provider)
    reviewer = _reviewer(provider)

    first = reviewer.review(extraction, facet_hash="catalog-v1")
    second = reviewer.review(extraction, facet_hash="catalog-v1")

    assert first.id == second.id
    assert provider.review_count == 1


def test_review_attempt_is_attributed_to_active_processing_request(db_session):
    provider = Provider(_provider_payload(_candidate()))
    first_request, extraction = _extraction(db_session, provider)
    with SessionLocal.begin() as session:
        active_request = EconomicTaxonomyWorkRepository(session).enqueue_request(
            source_lineage_id=first_request.source_lineage_id,
            evidence_packet_id=first_request.evidence_packet_id,
            policy_bundle_version="bundle-v2",
            available_at=NOW,
        )
        active_request_id = active_request.id

    _reviewer(provider).review(
        extraction,
        request_id=active_request_id,
        facet_hash="catalog-v2",
    )

    with SessionLocal() as session:
        attempt = session.scalar(
            select(ProviderAttempt).where(
                ProviderAttempt.operation_kind == "claim_review"
            )
        )
        assert attempt.logical_request_id == active_request_id


def test_taxonomy_head_only_change_reuses_both_artifacts(db_session):
    provider = Provider(_provider_payload(_candidate()))
    request, extraction = _extraction(db_session, provider)
    reviewer = _reviewer(provider)
    first = reviewer.review(extraction, facet_hash="catalog-v1")
    with SessionLocal.begin() as session:
        session.get(TaxonomyAuthority, 1).processing_head_revision = 2

    extracted_again = EconomicExposureExtractor(
        SessionLocal,
        provider=provider,
        extraction_policy_version="extract-v1",
        approved_dimensions=INITIAL_DIMENSIONS,
    ).extract(request)
    reviewed_again = reviewer.review(extracted_again, facet_hash="catalog-v1")

    assert extracted_again.id == extraction.id
    assert reviewed_again.id == first.id
    assert provider.extract_count == 1
    assert provider.review_count == 1


def test_technical_setup_is_held_as_not_an_economic_theme(db_session):
    provider = Provider(
        _provider_payload(
            _candidate(
                key="vcp",
                name="VCP Breakout",
                facets={"industry": "Memory"},
                candidate_kind="technical_setup",
            )
        )
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "review_required"
    assert result.result_payload["held"][0]["reason"] == "technical_setup_not_theme"
    assert provider.review_count == 0


def test_technical_name_is_held_even_when_provider_mislabels_kind(db_session):
    provider = Provider(
        _provider_payload(
            _candidate(
                key="vcp",
                name="VCP Breakout",
                facets={"industry": "Memory"},
                candidate_kind="economic_exposure",
            )
        )
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "review_required"
    assert result.result_payload["held"][0]["reason"] == "technical_setup_not_theme"
    assert provider.review_count == 0


def test_narrowest_specificity_must_be_supported(db_session):
    provider = Provider(
        _provider_payload(
            _candidate(
                key="ai-hbm",
                name="AI HBM",
                facets={"end_market": "AI", "industry": "Memory"},
            )
        )
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "review_required"
    assert result.result_payload["held"][0]["reason"] == "unsupported_specificity"


def test_ungrounded_security_is_held(db_session):
    provider = Provider(_provider_payload(_candidate(securities=[{"symbol": "MU"}])))
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "review_required"
    assert result.result_payload["held"][0]["reason"] == "security_grounding_required"


@pytest.mark.parametrize(
    ("facets", "reason", "status"),
    [
        # A value with no ASCII slug names no theme, so the claim is dropped. Chinese
        # and Korean posts carry no translation, so a copied term has no ASCII slug.
        ({"industry": "半导体"}, "facet_value_not_normalizable", "successful_empty"),
        ({"industry": "   "}, "facet_value_not_normalizable", "successful_empty"),
        # A slug drops accented letters, so "avancées" would become "avanc_es", or
        # "avance_es" when é is spelled e plus a combining accent (NFD).
        *(
            (
                {"product": unicodedata.normalize(form, "puces les plus avancées")},
                "facet_value_not_normalizable",
                "successful_empty",
            )
            for form in ("NFC", "NFD")
        ),
        # Naming needs at least one facet, and an extraction without one is held.
        ({"industry": None}, "facet_required", "review_required"),
    ],
)
def test_candidate_whose_facets_cannot_name_a_theme_is_not_accepted(
    db_session, facets, reason, status
):
    provider = Provider(
        _provider_payload(_candidate(key="chips", name="Chips", facets=facets))
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == status
    assert result.result_payload["accepted"] == []
    assert result.result_payload["held"][0]["reason"] == reason
    assert provider.review_count == 0


def test_claim_that_names_no_theme_does_not_hold_the_other_claims(db_session):
    provider = Provider(
        {
            "status": "accepted_candidates",
            "candidates": [
                _candidate(key="chips", name="Chips", facets={"industry": "半导体"}),
                _candidate(),
            ],
        }
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "accepted_candidates"
    assert [row["candidate_key"] for row in result.result_payload["accepted"]] == ["memory"]
    assert result.result_payload["held"] == [
        {"candidate_key": "chips", "reason": "facet_value_not_normalizable"}
    ]


def test_claim_review_rejects_facet_values_that_are_not_economic_themes(db_session):
    # Every claim is supported by its quote. Under review v1, Haiku accepted
    # "biggest customer", "all regions" and "chine" as themes. A macro value, a
    # region scoping an industry, and a generic word qualifying a category ("AI
    # capex") are themes. The cassette holds Haiku's answer under the deployed
    # review prompt and policy; changing either misses it, so it must be re-recorded.
    post = (
        "Micron says HBM sales doubled as its biggest customer raised orders, "
        "and free cash flow hit a record. Demand rose across all regions. "
        "Les ventes en Chine ont doublé. "
        "Innolight shipped twice as many 800G optical modules. "
        "Sticky inflation kept rates high, lifting Schwab's interest income. "
        "TSMC said semiconductors from Taiwan sold out. "
        "Hyperscalers raised AI capex again, lifting Vertiv's orders."
    )
    claims = [
        ("customer", "Biggest Customer", {"customer": "biggest customer"},
         "its biggest customer raised orders", "Its biggest customer ordered more from Micron.", 42),
        ("cash", "Free Cash Flow", {"macro": "free cash flow"},
         "free cash flow hit a record", "Record free cash flow strengthens Micron.", 42),
        ("regions", "All Regions", {"geography": "all regions"},
         "Demand rose across all regions", "Demand in every region lifts Micron's sales.", 42),
        ("chine", "Chine", {"geography": "chine"},
         "Les ventes en Chine ont doublé", "Sales in China doubled for Micron.", 42),
        ("hbm", "HBM", {"product": "HBM"},
         "Micron says HBM sales doubled", "Doubling HBM sales lift Micron's revenue.", 42),
        ("optics", "800G Optical Modules", {"product": "800G optical modules"},
         "Innolight shipped twice as many 800G optical modules",
         "Doubling 800G optical module shipments lift Innolight's revenue.", 43),
        ("inflation", "Inflation", {"macro": "inflation"},
         "Sticky inflation kept rates high, lifting Schwab's interest income",
         "Higher rates from sticky inflation lift Schwab's interest income.", 44),
        ("taiwan", "Taiwan Semiconductors", {"industry": "semiconductors", "geography": "taiwan"},
         "TSMC said semiconductors from Taiwan sold out",
         "Sold-out Taiwan semiconductor supply lifts TSMC's revenue.", 45),
        ("capex", "AI Capex", {"end_market": "AI", "macro": "capex"},
         "Hyperscalers raised AI capex again, lifting Vertiv's orders",
         "Rising AI capex lifts Vertiv's data center equipment orders.", 46),
    ]
    provider = RecordedReview(
        {
            "status": "accepted_candidates",
            "candidates": [
                {
                    **_candidate(key=key, name=name, facets=facets),
                    "evidence_spans": [span],
                    "relationship_evidence": [span] if len(facets) > 1 else [],
                    "mechanism": mechanism,
                    "securities": [{"security_id": security_id}],
                }
                for key, name, facets, span, mechanism, security_id in claims
            ],
        }
    )
    _request, extraction = _extraction(
        db_session,
        provider,
        grounding={
            "companies": [
                {"security_id": 42, "symbol": "MU"},
                {"security_id": 43, "symbol": "300308"},
                {"security_id": 44, "symbol": "SCHW"},
                {"security_id": 45, "symbol": "TSM"},
                {"security_id": 46, "symbol": "VRT"},
            ]
        },
        text=post,
    )

    result = _reviewer(provider, DEPLOYED_POLICY_VERSIONS["claim_review"]).review(
        extraction, facet_hash="catalog-v1"
    )

    # A claim that names no theme is dropped; the post's other claims proceed.
    assert result.result_status == "accepted_candidates"
    assert {row["candidate_key"] for row in result.result_payload["accepted"]} == {
        "hbm",
        "optics",
        "inflation",
        "taiwan",
        "capex",
    }
    # Haiku follows the reason code with its explanation.
    assert {
        row["candidate_key"]: row["reason"].split(":")[0]
        for row in result.result_payload["held"]
    } == dict.fromkeys(("customer", "cash", "regions", "chine"), "not_economic_theme")


def test_security_grounded_by_social_ticker_resolution_is_accepted(db_session):
    # Social grounding stores resolved security ids as strings.
    provider = Provider(_provider_payload(_candidate()))
    _request, extraction = _extraction(
        db_session,
        provider,
        grounding={
            "company_resolutions": [
                {"raw_token": "MU", "security_id": "42", "status": "resolved"},
                {"raw_token": "TSMC", "security_id": None, "status": "unresolved"},
            ]
        },
    )

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "accepted_candidates"


def test_security_id_outside_frozen_grounding_is_held(db_session):
    provider = Provider(
        _provider_payload(
            _candidate(securities=[{"security_id": 99, "symbol": "UNGROUNDED"}])
        )
    )
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert result.result_status == "review_required"
    assert result.result_payload["held"][0]["reason"] == "security_grounding_required"


def test_provider_response_hash_is_retained(db_session):
    provider = Provider(_provider_payload(_candidate()))
    _request, extraction = _extraction(db_session, provider)

    result = _reviewer(provider).review(extraction, facet_hash="catalog-v1")

    assert extraction.provider_response_hash
    assert result.provider_response_hash
    assert result.result_status == "accepted_candidates"

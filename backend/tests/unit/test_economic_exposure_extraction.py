from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pytest
from app.database import SessionLocal
from app.domain.economic_taxonomy.contracts import DevelopmentSupport, ExposureSupport
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    EconomicTaxonomyWorkRepository,
)
from app.models.economic_taxonomy_runtime import (
    DimensionProposal,
    ProviderAttempt,
    TaxonomyAuthority,
)
from app.services.economic_exposure_extraction import (
    EconomicExposureExtractor,
    EvidenceSchemaError,
    RetryableProviderError,
    RetryableProviderFailure,
)
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_seed import INITIAL_DIMENSIONS
from jsonschema import Draft202012Validator
from sqlalchemy import select

NOW = datetime(2026, 9, 21, 8, 0, tzinfo=timezone.utc)


class FakeProvider:
    def __init__(self, *effects):
        self.effects = list(effects)
        self.call_count = 0

    def extract(self, *, evidence, policy_version, answer_schema=None):
        self.call_count += 1
        self.answer_schema = answer_schema
        effect = self.effects.pop(0)
        if isinstance(effect, Exception):
            raise effect
        return effect


class FakeReservation:
    def __init__(self):
        self.state = "reserved"

    def mark_dispatched(self):
        self.state = "dispatched"

    def release_pre_dispatch(self):
        self.state = "released"

    def reconcile(self, *, actual_cost, provider_request_id):
        self.actual_cost = actual_cost
        self.provider_request_id = provider_request_id
        self.state = "uncertain" if actual_cost is None else "reconciled"


class FakeReservations:
    def __init__(self):
        self.reservations = []

    @property
    def reservation_count(self):
        return len(self.reservations)

    def reserve(self, *, attempt_key, logical_request_id, operation_kind):
        reservation = FakeReservation()
        reservation.attempt_key = attempt_key
        reservation.logical_request_id = logical_request_id
        reservation.operation_kind = operation_kind
        self.reservations.append(reservation)
        return reservation


def _candidate(
    name="Memory",
    *,
    facets=None,
    spans=None,
    relationship_evidence=None,
    exposure_support="direct",
    development_support="present",
):
    return {
        "candidate_key": name.casefold().replace(" ", "-"),
        "display_name": name,
        "raw_facets": facets or {"industry": "Memory"},
        "mechanism": "Demand changes industry economics.",
        "evidence_spans": spans or ["Memory pricing rose."],
        "relationship_evidence": relationship_evidence or [],
        "exposure_support": exposure_support,
        "development_support": development_support,
        "securities": [{"security_id": 42, "symbol": "MU"}],
    }


def _payload(*candidates, status="accepted_candidates"):
    return {
        "status": status,
        "candidates": list(candidates),
        "provider_request_id": "provider-1",
        "actual_cost": Decimal("0.01"),
    }


def _request(
    db_session,
    *,
    text="Memory pricing rose.",
    source_metadata=None,
    grounding_snapshot=None,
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
            provider="x",
            canonical_item_id="extraction-post",
            capture_route="legacy",
            original_text=text,
            preparation_version="prep-v1",
            captured_at=NOW,
            available_at=NOW,
            evidence_channels=("narrative",),
            source_metadata=source_metadata or {},
            grounding_snapshot=grounding_snapshot or {},
        )
    )
    request = EconomicTaxonomyWorkRepository(db_session).enqueue_request(
        source_lineage_id=admitted.source_lineage_id,
        evidence_packet_id=admitted.packet_id,
        policy_bundle_version="bundle-v1",
        available_at=NOW,
    )
    db_session.commit()
    return request


def test_social_candidate_preserves_explicit_source_membership_link(db_session):
    request = _request(
        db_session,
        source_metadata={
            "social_memberships": [
                {
                    "membership_key": "hbm_memory:42",
                    "theme_key": "hbm_memory",
                    "security_id": 42,
                    "state": "accepted",
                }
            ]
        },
    )
    candidate = _candidate("High Bandwidth Memory")
    candidate["source_membership_keys"] = ["hbm_memory:42"]

    result = _extractor(FakeProvider(_payload(candidate))).extract(request)

    assert result.result_payload["candidates"][0]["source_membership_keys"] == [
        "hbm_memory:42"
    ]


def test_social_candidate_without_source_membership_link_requires_review(db_session):
    request = _request(
        db_session,
        source_metadata={
            "social_memberships": [
                {
                    "membership_key": "hbm_memory:42",
                    "theme_key": "hbm_memory",
                    "security_id": 42,
                    "state": "accepted",
                }
            ]
        },
    )

    result = _extractor(
        FakeProvider(_payload(_candidate("High Bandwidth Memory")))
    ).extract(request)

    assert result.result_status == "review_required"
    assert "social_membership_link_required" in result.result_payload["candidates"][
        0
    ]["review_reasons"]


def _extractor(provider, reservations=None):
    return EconomicExposureExtractor(
        SessionLocal,
        provider=provider,
        extraction_policy_version="extract-v1",
        approved_dimensions=INITIAL_DIMENSIONS,
        reservations=reservations,
    )


def test_ai_and_memory_cooccurrence_without_link_is_not_ai_memory(db_session):
    request = _request(
        db_session,
        text="AI spending rose. Memory pricing rose independently.",
    )
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={"end_market": "AI", "industry": "Memory"},
                spans=["AI spending rose.", "Memory pricing rose independently."],
            )
        )
    )

    result = _extractor(provider).extract(request)

    assert result.result_status == "review_required"
    assert "AI Memory" not in result.result_payload["accepted_names"]
    assert (
        "compound_relationship_evidence_required"
        in result.result_payload["candidates"][0]["review_reasons"]
    )


def test_compound_relationship_quote_must_come_from_frozen_packet(db_session):
    request = _request(
        db_session,
        text="AI spending rose. Memory pricing rose independently.",
    )
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={"end_market": "AI", "industry": "Memory"},
                spans=["AI spending rose.", "Memory pricing rose independently."],
                relationship_evidence=["AI directly increased memory demand."],
            )
        )
    )

    result = _extractor(provider).extract(request)

    assert result.result_status == "review_required"
    assert (
        "relationship_evidence_not_in_packet"
        in result.result_payload["candidates"][0]["review_reasons"]
    )


def test_incidental_facet_outside_relationship_quote_is_dropped(db_session):
    request = _request(
        db_session,
        text=(
            "Data center operators are lifting AI memory demand again, and "
            "Micron ($MU) is adding memory capacity to supply it."
        ),
    )
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={
                    "end_market": "AI",
                    "industry": "memory",
                    "product": "memory capacity",
                },
                spans=["lifting AI memory demand"],
                relationship_evidence=["lifting AI memory demand"],
            )
        )
    )

    result = _extractor(provider).extract(request)

    candidate = result.result_payload["candidates"][0]
    assert result.result_status == "accepted_candidates"
    assert candidate["review_reasons"] == []
    assert candidate["raw_facets"] == {
        "end_market": "AI",
        "industry": "memory",
        "product": None,
    }
    assert candidate["dropped_facets"] == ["product"]


HBM_POST = (
    "HBM demand is the fastest-growing part of AI memory, and Micron ($MU) says "
    "its HBM output is sold out through 2027."
)
MU_GROUNDING = {
    "company_resolutions": [
        {"raw_token": "$MU", "symbol": "MU", "security_id": "42", "status": "resolved"}
    ]
}


def _hbm_spans(db_session, spans, grounding=MU_GROUNDING, text=HBM_POST, **fields):
    request = _request(db_session, text=text, grounding_snapshot=grounding)
    candidate = {**_candidate("HBM Memory"), "evidence_spans": spans, **fields}
    result = _extractor(FakeProvider(_payload(candidate))).extract(request)
    return result.result_payload["candidates"][0]


def test_listed_security_gets_the_sentence_that_names_it(db_session):
    candidate = _hbm_spans(
        db_session,
        [
            "HBM demand is the fastest-growing part of AI memory",
            "its HBM output is sold out through 2027",
        ],
    )

    assert candidate["evidence_spans"] == [
        "HBM demand is the fastest-growing part of AI memory",
        "its HBM output is sold out through 2027",
        HBM_POST,
    ]
    assert "evidence_span_not_in_packet" not in candidate["review_reasons"]


def test_span_already_naming_the_ticker_adds_nothing(db_session):
    spans = ["Micron ($MU) says its HBM output is sold out through 2027."]

    assert _hbm_spans(db_session, spans)["evidence_spans"] == spans


def test_security_whose_token_is_not_in_the_text_adds_nothing(db_session):
    spans = ["its HBM output is sold out through 2027"]
    grounding = {
        "company_resolutions": [
            {
                "raw_token": "$NVDA",
                "symbol": "NVDA",
                "security_id": "42",
                "status": "resolved",
            }
        ]
    }

    assert _hbm_spans(db_session, spans, grounding)["evidence_spans"] == spans


def test_security_sentence_never_stands_in_for_missing_spans(db_session):
    candidate = _hbm_spans(db_session, [])

    assert candidate["evidence_spans"] == []
    assert "quoted_evidence_required" in candidate["review_reasons"]


def test_securities_that_are_not_a_list_add_no_quote(db_session):
    spans = ["its HBM output is sold out through 2027"]

    assert _hbm_spans(db_session, spans, securities=42)["evidence_spans"] == spans


@pytest.mark.parametrize(
    ("span", "text", "token", "quote"),
    [
        (
            "HBM demand rose.",
            "HBM demand rose.\n关注$MU，HBM产能售罄。",
            "$MU",
            "关注$MU，HBM产能售罄。",
        ),
        (
            "HBM demand rose.",
            "HBM demand rose. Traders bought $MU.T today. Micron ($MU) sold out.",
            "$MU",
            "Micron ($MU) sold out.",
        ),
        (
            "AI demand rose.",
            "AI demand rose. Acme ($AI) is hiring.",
            "$AI",
            "Acme ($AI) is hiring.",
        ),
        (
            "Miners rallied.",
            "Miners rallied. $BHP-AU rose in Sydney. BHP ($BHP) lifted output.",
            "$BHP",
            "BHP ($BHP) lifted output.",
        ),
    ],
    ids=[
        "cjk_before_token",
        "exchange_suffix_is_another_token",
        "bare_symbol",
        "hyphen_suffix_is_another_token",
    ],
)
def test_security_quote_matches_only_the_grounded_token(
    db_session, span, text, token, quote
):
    grounding = {
        "company_resolutions": [
            {
                "raw_token": token,
                "symbol": token[1:],
                "security_id": "42",
                "status": "resolved",
            }
        ]
    }

    candidate = _hbm_spans(db_session, [span], grounding, text=text)

    assert candidate["evidence_spans"] == [span, quote]


def test_facet_value_inside_another_word_is_not_quoted(db_session):
    request = _request(
        db_session, text="Management said margins rose. AI chips sold out."
    )
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Chips",
                facets={"end_market": "AI", "product": "chips"},
                spans=["AI chips sold out."],
                relationship_evidence=["Management said margins rose"],
            )
        )
    )

    candidate = _extractor(provider).extract(request).result_payload["candidates"][0]

    assert "relationship_evidence_not_in_packet" in candidate["review_reasons"]
    assert candidate["raw_facets"] == {"end_market": "AI", "product": "chips"}


def test_a_quote_clipped_from_inside_a_word_is_not_quoted(db_session):
    request = _request(db_session, text="Management said margins rose.")
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Chips",
                facets={"end_market": "AI", "product": "chips"},
                spans=["Management said margins rose."],
                relationship_evidence=["ai"],
            )
        )
    )

    candidate = _extractor(provider).extract(request).result_payload["candidates"][0]

    assert "relationship_evidence_not_in_packet" in candidate["review_reasons"]
    assert candidate["raw_facets"] == {"end_market": "AI", "product": "chips"}


def test_a_hyphenated_word_still_quotes_its_facet(db_session):
    request = _request(db_session, text="AI-driven memory demand rose.")
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={"end_market": "AI", "industry": "memory"},
                spans=["AI-driven memory demand rose."],
                relationship_evidence=["AI-driven memory demand rose."],
            )
        )
    )

    candidate = _extractor(provider).extract(request).result_payload["candidates"][0]

    assert candidate["review_reasons"] == []
    assert candidate["dropped_facets"] == []


def test_quotes_tied_on_different_facets_are_held(db_session):
    text = "HBM supplies AI accelerators. AI memory demand rose."
    request = _request(db_session, text=text)
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={"end_market": "AI", "industry": "memory", "product": "HBM"},
                spans=[text],
                relationship_evidence=[
                    "HBM supplies AI accelerators",
                    "AI memory demand rose",
                ],
            )
        )
    )

    candidate = _extractor(provider).extract(request).result_payload["candidates"][0]

    assert "relationship_evidence_not_in_packet" in candidate["review_reasons"]
    assert candidate["dropped_facets"] == []


def test_relationship_quote_supporting_no_facet_is_still_held(db_session):
    request = _request(
        db_session,
        text="Operators keep spending. AI spending rose. Memory pricing rose.",
    )
    provider = FakeProvider(
        _payload(
            _candidate(
                "AI Memory",
                facets={"end_market": "AI", "industry": "Memory"},
                spans=["AI spending rose.", "Memory pricing rose."],
                relationship_evidence=["Operators keep spending."],
            )
        )
    )

    result = _extractor(provider).extract(request)

    candidate = result.result_payload["candidates"][0]
    assert result.result_status == "review_required"
    assert "relationship_evidence_not_in_packet" in candidate["review_reasons"]
    assert candidate["raw_facets"] == {"end_market": "AI", "industry": "Memory"}


def test_unknown_dimension_is_review_required_not_parse_failure(db_session):
    request = _request(db_session)
    provider = FakeProvider(
        _payload(_candidate("Edge AI", facets={"deployment_model": "edge"}))
    )

    result = _extractor(provider).extract(request)

    assert result.result_status == "review_required"
    assert result.result_payload["candidates"][0]["raw_facets"] == {
        "deployment_model": "edge"
    }
    with SessionLocal() as session:
        proposal = session.scalar(select(DimensionProposal))
        assert proposal.dimension_key == "deployment_model"


def test_successful_empty_is_distinct_from_failure(db_session):
    request = _request(db_session, text="No investable exposure.")
    provider = FakeProvider(_payload(status="successful_empty"))

    result = _extractor(provider).extract(request)

    assert result.result_status == "successful_empty"
    assert result.result_payload["candidates"] == []


def test_retryable_failure_then_success_preserves_attempts_and_reuses_success(
    db_session,
):
    request = _request(db_session)
    provider = FakeProvider(
        RetryableProviderError(
            "temporary failure",
            provider_request_id="r1",
            actual_cost=Decimal(0),
        ),
        _payload(_candidate()),
    )
    reservations = FakeReservations()
    extractor = _extractor(provider, reservations)

    with pytest.raises(RetryableProviderFailure):
        extractor.extract(request)
    succeeded = extractor.extract(request)
    repeated = extractor.extract(request)

    with SessionLocal() as session:
        attempts = session.scalars(
            select(ProviderAttempt).order_by(ProviderAttempt.attempt_number)
        ).all()
        assert [attempt.outcome for attempt in attempts] == [
            "retryable_failure",
            "success",
        ]
    assert succeeded.id == repeated.id
    assert provider.call_count == 2
    assert reservations.reservation_count == 2


def test_uncertain_timeout_differs_from_known_pre_dispatch_failure(db_session):
    request = _request(db_session)
    extractor = _extractor(FakeProvider(_payload(_candidate())))

    uncertain = extractor.record_timeout(request.id, provider_dispatch_confirmed=True)
    pre_dispatch = extractor.record_failure(
        request.id, provider_dispatch_confirmed=False
    )

    assert uncertain.attempt.state == "uncertain"
    assert uncertain.retry_allowed is False
    assert pre_dispatch.attempt.state == "released"
    assert pre_dispatch.retry_allowed is True


def test_exposure_and_development_support_use_distinct_enums(db_session):
    request = _request(db_session)
    provider = FakeProvider(
        _payload(
            _candidate(
                exposure_support="direct",
                development_support="absent",
            )
        )
    )
    accepted = _extractor(provider).extract(request)
    assert accepted.result_status == "accepted_candidates"
    assert accepted.result_payload["candidates"][0]["development_support"] == "absent"


def test_absent_is_not_an_exposure_support_state(db_session):
    request = _request(db_session)
    provider = FakeProvider(_payload(_candidate(exposure_support="absent")))

    with pytest.raises(EvidenceSchemaError, match="invalid_exposure_support"):
        _extractor(provider).extract(request)


def _schema_shaped(candidate, dimensions=INITIAL_DIMENSIONS):
    """The candidate with every field the answer schema asks for."""
    return {
        **candidate,
        "raw_facets": {key: candidate["raw_facets"].get(key) for key in dimensions},
        "candidate_kind": "economic_exposure",
        "securities": [{"security_id": 42}],
        "source_membership_keys": [],
    }


def _schema_errors(schema, candidate):
    answer = {"status": "accepted_candidates", "candidates": [candidate]}
    return sorted(
        "/".join(map(str, error.absolute_path))
        for error in Draft202012Validator(schema).iter_errors(answer)
    )


def test_answer_schema_names_exactly_the_approved_dimensions(db_session):
    provider = FakeProvider(_payload(_candidate()))
    EconomicExposureExtractor(
        SessionLocal,
        provider=provider,
        extraction_policy_version="extract-v1",
        approved_dimensions={"industry", "geography"},
    ).extract(_request(db_session))
    candidate = _schema_shaped(
        _candidate(facets={"industry": "Memory"}), dimensions=("industry", "geography")
    )

    assert _schema_errors(provider.answer_schema, candidate) == []
    candidate["raw_facets"]["technology"] = "DRAM"
    assert _schema_errors(provider.answer_schema, candidate) == ["candidates/0/raw_facets"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        *(("exposure_support", support.value) for support in ExposureSupport),
        *(("development_support", support.value) for support in DevelopmentSupport),
    ],
)
def test_every_support_value_the_schema_allows_is_accepted(db_session, field, value):
    candidate = _schema_shaped(_candidate(**{field: value}))
    provider = FakeProvider(_payload(candidate))

    result = _extractor(provider).extract(_request(db_session))

    assert _schema_errors(provider.answer_schema, candidate) == []
    assert result.result_payload["candidates"][0][field] == value


def test_answer_schema_rejects_support_written_as_prose(db_session):
    provider = FakeProvider(_payload(_candidate()))
    _extractor(provider).extract(_request(db_session))
    candidate = _schema_shaped(
        _candidate(exposure_support="Direct: the company builds the fabs.")
    )

    assert _schema_errors(provider.answer_schema, candidate) == [
        "candidates/0/exposure_support"
    ]

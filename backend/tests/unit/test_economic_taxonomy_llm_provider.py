from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from jsonschema import Draft202012Validator, validate
from sqlalchemy import select

from app.database import SessionLocal
from app.infra.db.models.social_analysis import SocialLLMAttempt
from app.infra.db.models.social_signals import SocialSourceRegistry
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    LEASE_DURATION,
    EconomicTaxonomyWorkRepository,
)
from app.models.app_settings import AppSetting
from app.models.economic_taxonomy_runtime import (
    ExtractionArtifact,
    ProcessingRequest,
    ProviderAttempt,
    TaxonomyAuthority,
)
from app.services import economic_taxonomy_llm_provider as provider_module
from app.services.economic_exposure_extraction import (
    EconomicExposureExtractor,
    RetryableProviderError,
)
from app.services.economic_source_admission import (
    EconomicSourceAdmissionService,
    EvidenceAdmission,
)
from app.services.economic_taxonomy_llm_provider import (
    EconomicTaxonomyLLMProvider,
    RoutedEconomicReservationManager,
    build_economic_taxonomy_provider,
)
from app.services.economic_theme_resolution import RESOLVE_ANSWER_SCHEMA
from app.services.llm.llm_service import LLMPreDispatchError, LLMService
from app.services.social_anthropic_llm import AnthropicMeteredLLM
from app.tasks.economic_taxonomy_tasks import (
    POLICY_BUNDLE_VERSION,
    EconomicTaxonomyTaskService,
)

HAIKU = "anthropic/claude-haiku-5-5"
ANSWER_SCHEMA = {"type": "object", "properties": {"status": {"enum": ["successful_empty"]}}}


class _LLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def completion(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _response(payload: str):
    return SimpleNamespace(
        id="request-1",
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload), finish_reason="stop")],
    )


def _anthropic_create(monkeypatch, create):
    async def close():
        return None

    monkeypatch.setattr(
        anthropic,
        "AsyncAnthropic",
        lambda **_kwargs: SimpleNamespace(messages=SimpleNamespace(create=create), close=close),
    )


def _credentials(monkeypatch, *, anthropic="", minimax="", zai="", opencode=""):
    settings = provider_module.settings
    monkeypatch.setattr(settings, "anthropic_api_key", anthropic)
    monkeypatch.setattr(settings, "minimax_api_key", minimax)
    monkeypatch.setattr(settings, "zai_api_key", zai)
    monkeypatch.setattr(settings, "zai_api_keys", "")
    monkeypatch.setattr(settings, "opencode_go_api_key", opencode)


def test_provider_uses_single_metered_json_dispatch():
    llm = _LLM(_response('{"status":"successful_empty","candidates":[]}'))

    result = EconomicTaxonomyLLMProvider(lambda **_: llm, model="minimax/MiniMax-M2.7").extract(
        evidence={"original_text": "No economic theme."},
        policy_version="economic-extraction-v2",
        answer_schema=ANSWER_SCHEMA,
    )

    assert result == {
        "status": "successful_empty",
        "candidates": [],
        "provider_request_id": "request-1",
        "actual_cost": 0,
    }
    assert len(llm.calls) == 1
    assert llm.calls[0]["metered"] is True
    assert llm.calls[0]["allow_fallbacks"] is False
    assert llm.calls[0]["num_retries"] == 0
    assert 0 < 3 * llm.calls[0]["timeout"] < LEASE_DURATION.total_seconds()


def test_resolve_sends_its_claims_and_answer_schema():
    llm = _LLM(_response('{"decisions":[]}'))
    schemas = []
    provider = EconomicTaxonomyLLMProvider(
        lambda output_schema: schemas.append(output_schema) or llm,
        model="minimax/MiniMax-M2.7",
    )
    claims = [{"claim_ref": "k1", "display_name": "HBM", "candidates": []}]

    provider.resolve(
        claims=claims,
        policy_version="economic-resolver-v2",
        answer_schema=RESOLVE_ANSWER_SCHEMA,
    )

    assert schemas == [RESOLVE_ANSWER_SCHEMA]
    decision = {
        "claim_ref": "k1",
        "outcome": "distinct",
        "target_ref": "none",
        "evidence_spans": [],
        "rationale": "No shortlisted theme matches.",
    }
    Draft202012Validator(RESOLVE_ANSWER_SCHEMA).validate({"decisions": [decision]})
    assert not Draft202012Validator(RESOLVE_ANSWER_SCHEMA).is_valid(
        {"decisions": [{**decision, "target_theme_id": "a uuid"}]}
    )
    assert json.loads(llm.calls[0]["messages"][1]["content"]) == {
        "policy_version": "economic-resolver-v2",
        "claims": claims,
    }


def test_provider_configuration_failure_is_retryable_before_dispatch():
    provider = EconomicTaxonomyLLMProvider(
        lambda **_: _LLM(LLMPreDispatchError("missing credentials")),
        model="minimax/MiniMax-M2.7",
    )

    with pytest.raises(RetryableProviderError) as error:
        provider.extract(
            evidence={}, policy_version="economic-extraction-v2", answer_schema=ANSWER_SCHEMA
        )

    assert error.value.dispatch_confirmed is False


@pytest.mark.parametrize(
    ("credentials", "expected"),
    [
        ({"anthropic": "a", "minimax": "m", "zai": "z", "opencode": "o"}, HAIKU),
        ({"minimax": "m", "zai": "z", "opencode": "o"}, "minimax/MiniMax-M2.7"),
        ({"zai": "z", "opencode": "o"}, "openai/glm-4.7-flash"),
        ({"opencode": "o"}, "opencode-go/deepseek-v4-flash"),
        ({"anthropic": "  "}, None),
    ],
)
def test_first_configured_credential_selects_the_provider(
    monkeypatch, credentials, expected
):
    _credentials(monkeypatch, **credentials)

    provider, reservations = build_economic_taxonomy_provider(SessionLocal)

    if expected is None:
        assert (provider, reservations) == (None, None)
        return
    assert provider.model == reservations.model == expected
    assert isinstance(
        provider.llm(output_schema=None), AnthropicMeteredLLM if expected == HAIKU else LLMService
    )


def test_haiku_extraction_sends_its_answer_schema_and_settles_social_cost(monkeypatch):
    _credentials(monkeypatch, anthropic="test-key", minimax="m")
    with SessionLocal.begin() as db:
        db.add(
            AppSetting(
                key="social_llm_pricing",
                category="social",
                value=json.dumps(
                    {
                        "version": "haiku-v1",
                        "models": {
                            HAIKU: {
                                "provider": "anthropic",
                                "actual_models": ["claude-haiku-5-5"],
                                "input_usd_per_million": "0.10",
                                "output_usd_per_million": "0.50",
                            }
                        },
                    }
                ),
            )
        )
    sent = {}

    async def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            id="msg_1",
            model="claude-haiku-5-5",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(
                    type="text",
                    text='```json\n{"status":"successful_empty","candidates":[]}\n```',
                ),
            ],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
            stop_reason="end_turn",
        )

    _anthropic_create(monkeypatch, create)
    provider, _reservations = build_economic_taxonomy_provider(SessionLocal)

    result = provider.extract(
        evidence={"original_text": "No economic theme."},
        policy_version="economic-extraction-v2",
        answer_schema=ANSWER_SCHEMA,
    )

    assert sent["model"] == "claude-haiku-5-5"
    assert sent["max_tokens"] == RoutedEconomicReservationManager.OUTPUT_TOKEN_LIMIT == 8_000
    assert sent["output_config"] == {
        "effort": "medium",
        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
    }
    assert 0 < 3 * sent["timeout"] < LEASE_DURATION.total_seconds()
    assert "temperature" not in sent and "response_format" not in sent
    assert result == {
        "status": "successful_empty",
        "candidates": [],
        "provider_request_id": "msg_1",
        "actual_cost": provider.budget.price(HAIKU).cost(1000, 200),
    }
    assert result["actual_cost"] == Decimal("0.0002")

    # Claim review answers a different shape, so Claude gets neither schema.
    provider.review(
        extraction={"candidates": []},
        policy_version="economic-claim-review-v1",
        facet_catalog_semantic_hash="catalog",
    )
    assert sent["output_config"] == {"effort": "medium"}


class _MessagesAPI(BaseHTTPRequestHandler):
    # Keep-alive lets the SDK pool the connection across dispatches.
    protocol_version = "HTTP/1.1"
    served = 0

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).served += 1
        body = json.dumps(
            {
                "id": f"msg_{self.served}",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": '{"status":"successful_empty","candidates":[]}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@pytest.fixture
def messages_api(monkeypatch):
    _MessagesAPI.served = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MessagesAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield _MessagesAPI
    server.shutdown()
    server.server_close()


def test_haiku_extract_then_review_both_reach_the_provider(monkeypatch, messages_api):
    _credentials(monkeypatch, anthropic="test-key")
    provider, _reservations = build_economic_taxonomy_provider(SessionLocal)

    extraction = provider.extract(
        evidence={"original_text": "x"}, policy_version="v1", answer_schema=ANSWER_SCHEMA
    )
    review = provider.review(
        extraction=extraction, policy_version="v1", facet_catalog_semantic_hash="h"
    )

    assert (extraction["provider_request_id"], review["provider_request_id"]) == (
        "msg_1",
        "msg_2",
    )
    assert messages_api.served == 2


def test_each_haiku_dispatch_closes_its_client(monkeypatch, messages_api):
    _credentials(monkeypatch, anthropic="test-key")
    closed = []
    original_close = anthropic.AsyncAnthropic.close

    async def close(self):
        closed.append(self)
        await original_close(self)

    monkeypatch.setattr(anthropic.AsyncAnthropic, "close", close)
    provider, _reservations = build_economic_taxonomy_provider(SessionLocal)

    extraction = provider.extract(
        evidence={"original_text": "x"}, policy_version="v1", answer_schema=ANSWER_SCHEMA
    )
    provider.review(extraction=extraction, policy_version="v1", facet_catalog_semantic_hash="h")

    assert len({id(client) for client in closed}) == 2


def test_a_failed_client_close_keeps_the_haiku_answer(monkeypatch, messages_api):
    _credentials(monkeypatch, anthropic="test-key")

    async def close(self):
        raise RuntimeError("close failed")

    monkeypatch.setattr(anthropic.AsyncAnthropic, "close", close)
    provider, _reservations = build_economic_taxonomy_provider(SessionLocal)

    extraction = provider.extract(
        evidence={"original_text": "x"}, policy_version="v1", answer_schema=ANSWER_SCHEMA
    )

    assert extraction["provider_request_id"] == "msg_1"


NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
HAIKU_PRICE = {
    "provider": "anthropic",
    "actual_models": ["claude-haiku-5-5"],
    "input_usd_per_million": "0.10",
    "output_usd_per_million": "0.50",
}


USAGE_LIMIT = "You have reached your specified API usage limits. You will regain access on 2026-12-01 at 00:00 UTC."


def status_error(status, message="refused"):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIStatusError(
        message, response=httpx2.Response(status, request=request), body=None
    )


def social_request(monkeypatch, *effects, posts=1, sent=None):
    """Social-backed processing requests served by a scripted Haiku client; returns the first.

    Each effect is an exception to raise, a JSON answer, text cut off at max_tokens,
    or a callable run during the call that returns one of those.
    Each request Haiku receives is appended to ``sent`` when given.
    """
    _credentials(monkeypatch, anthropic="test-key")
    with SessionLocal.begin() as db:
        db.add_all(
            [
                TaxonomyAuthority(
                    id=1,
                    mode="shadow",
                    processing_head_revision=1,
                    authority_epoch=7,
                    writes_fenced=False,
                    semantic_invalidation_revision=0,
                    cutover_catch_up_cursor=[],
                    rollback_state="ready",
                ),
                SocialSourceRegistry(id=1),
                AppSetting(
                    key="social_llm_pricing",
                    category="social",
                    value=json.dumps({"version": "haiku-v1", "models": {HAIKU: HAIKU_PRICE}}),
                ),
            ]
        )
    with SessionLocal.begin() as db:
        request_ids = []
        for post in range(posts):
            admitted = EconomicSourceAdmissionService(db).admit_content(
                EvidenceAdmission(
                    provider="x",
                    canonical_item_id=f"haiku-post-{post}",
                    capture_route="social",
                    original_text=f"Memory pricing rose {post}.",
                    preparation_version="social-v1",
                    available_at=NOW,
                    evidence_channels=("narrative",),
                    source_metadata={"social_work_id": 1},
                )
            )
            request_ids.append(
                EconomicTaxonomyWorkRepository(db).enqueue_request(
                    source_lineage_id=admitted.source_lineage_id,
                    evidence_packet_id=admitted.packet_id,
                    policy_bundle_version=POLICY_BUNDLE_VERSION,
                    available_at=NOW,
                ).id
            )

    effects = list(effects)

    async def create(**kwargs):
        if sent is not None:
            sent.append(kwargs)
        effect = effects.pop(0)
        if callable(effect):
            effect = effect()
        if isinstance(effect, BaseException):
            raise effect
        truncated = isinstance(effect, str)
        return SimpleNamespace(
            id="msg_ok",
            model="claude-haiku-5-5",
            content=[SimpleNamespace(type="text", text=effect if truncated else json.dumps(effect))],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
            stop_reason="max_tokens" if truncated else "end_turn",
        )

    _anthropic_create(monkeypatch, create)
    provider, reservations = build_economic_taxonomy_provider(SessionLocal)
    extractor = EconomicExposureExtractor(
        SessionLocal,
        provider=provider,
        extraction_policy_version="economic-extraction-v2",
        approved_dimensions={"industry"},
        reservations=reservations,
    )

    def process(rid, lease_token):
        extractor.extract(rid)
        with SessionLocal() as db:
            EconomicTaxonomyWorkRepository(db).complete(
                rid, lease_token=lease_token, result_payload={}
            )
            db.commit()

    service = EconomicTaxonomyTaskService(
        SessionLocal, pipeline=SimpleNamespace(process=process), clock=lambda: NOW
    )
    return request_ids[0], service


def outcomes(request_id):
    with SessionLocal() as db:
        request = db.get(ProcessingRequest, request_id)
        attempts = db.scalars(
            select(ProviderAttempt)
            .where(ProviderAttempt.logical_request_id == request_id)
            .order_by(ProviderAttempt.attempt_number)
        ).all()
        social = db.scalars(select(SocialLLMAttempt).order_by(SocialLLMAttempt.id)).all()
        return (
            (request.status, request.completion_code),
            [attempt.outcome for attempt in attempts],
            [(row.state, row.actual_usd) for row in social],
        )


CAPACITY_REFUSALS = pytest.mark.parametrize(
    "refusal",
    [lambda: status_error(429), lambda: status_error(400, USAGE_LIMIT)],
    ids=["rate_limit", "usage_limit"],
)


@CAPACITY_REFUSALS
def test_capacity_refused_haiku_dispatch_leaves_the_request_retryable_at_zero_cost(
    monkeypatch, refusal
):
    request_id, service = social_request(monkeypatch, refusal())

    result = service.process(limit=1, worker_id="worker:test")

    assert (result["retryable"], result["held"], result["terminal_failures"]) == (1, 0, 0)
    assert outcomes(request_id) == (
        ("retryable", "provider_retryable"),
        ["retryable_failure"],
        [("reconciled", Decimal("0"))],
    )


@CAPACITY_REFUSALS
def test_capacity_refusal_stops_the_batch(monkeypatch, refusal):
    _request_id, service = social_request(monkeypatch, refusal(), refusal(), posts=2)

    result = service.process(limit=2, worker_id="worker:test")

    assert (result["claimed"], result["retryable"], result.get("reason")) == (
        1,
        1,
        "provider_capacity_unavailable",
    )


def test_truncated_haiku_answer_ends_as_truncated_at_its_reported_cost(monkeypatch):
    request_id, service = social_request(monkeypatch, '{"status":"accepted_candidates","candi')

    result = service.process(limit=1, worker_id="worker:test")

    assert result["terminal_failures"] == 1
    assert outcomes(request_id) == (
        ("terminal_failure", "provider_output_truncated"),
        ["terminal_failure"],
        [("reconciled", Decimal("0.0002"))],
    )


# Claude Haiku 5.5's answer to a TSMC fab post under the extraction prompt that listed
# field names only, replayed 2026-11-29. The extractor failed it with
# candidate_facets_required, like 1,539 live Social packets.
HAIKU_ANSWER_TO_FIELD_NAMES = {
    "status": "accepted_candidates",
    "candidates": [
        {
            "candidate_key": "tsmc-1nm-taiwan-fab-buildout",
            "display_name": "TSMC 1nm fab buildout in Shalun, Tainan",
            "raw_facets": [
                "semiconductors",
                "advanced node fabs",
                "Taiwan manufacturing capacity",
                "TSMC",
            ],
            "mechanism": "TSMC plans to site 1nm fabs at the Shalun science park in Tainan, "
            "Taiwan. A major new advanced-node fab buildout would drive TSMC's capital "
            "spending and future advanced-chip capacity.",
            "evidence_spans": [
                (
                    "TSMC 1nm fabs are expected to land in the Shalun science park in "
                    "Tainan, south Taiwan"
                ),
                "development work is expected to begin next year",
            ],
            "relationship_evidence": [
                "The post names TSMC as the company building the 1nm fabs.",
            ],
            "exposure_support": "Direct: the named company, TSMC, is the party building "
            "the fabs, and the security is explicitly resolved to TSM.",
            "development_support": "Feasibility study and utility resource planning are "
            "complete, a second environmental impact study is underway, and development "
            "work is expected to begin next year.",
            "candidate_kind": "company_theme",
            "securities": [
                {"symbol": "TSM", "security_id": "5021", "market": "US", "security_kind": "stock"}
            ],
            "source_membership_keys": ["semiconductors:5021"],
        }
    ],
}
EMPTY_ANSWER = {"status": "successful_empty", "candidates": []}


def test_haiku_answer_schema_rejects_what_field_names_alone_produced(monkeypatch):
    sent = []
    _request_id, service = social_request(monkeypatch, EMPTY_ANSWER, sent=sent)
    service.process(limit=1, worker_id="worker:test")
    schema = sent[0]["output_config"]["format"]["schema"]
    rejected = {
        error.absolute_path[2]
        for error in Draft202012Validator(schema).iter_errors(HAIKU_ANSWER_TO_FIELD_NAMES)
    }
    one_string = {
        **HAIKU_ANSWER_TO_FIELD_NAMES["candidates"][0],
        "relationship_evidence": "The post names TSMC as the company building the 1nm fabs.",
    }

    assert {"raw_facets", "exposure_support", "development_support"} <= rejected
    assert "relationship_evidence" in {
        error.absolute_path[2]
        for error in Draft202012Validator(schema).iter_errors(
            {"status": "accepted_candidates", "candidates": [one_string]}
        )
    }


def test_a_haiku_answer_that_fits_the_sent_schema_becomes_a_candidate(monkeypatch):
    answer = {
        "status": "accepted_candidates",
        "candidates": [
            {
                "candidate_key": "memory-pricing",
                "display_name": "Memory pricing",
                "raw_facets": {"industry": "Memory"},
                "mechanism": "Higher memory prices lift producer margins.",
                "evidence_spans": ["Memory pricing rose 0."],
                "relationship_evidence": [],
                "exposure_support": "direct",
                "development_support": "present",
                "candidate_kind": "economic_exposure",
                "securities": [],
                "source_membership_keys": [],
            }
        ],
    }
    sent = []
    request_id, service = social_request(monkeypatch, answer, sent=sent)

    service.process(limit=1, worker_id="worker:test")

    validate(answer, sent[0]["output_config"]["format"]["schema"])
    with SessionLocal() as db:
        packet_id = db.get(ProcessingRequest, request_id).evidence_packet_id
        artifact = db.scalars(
            select(ExtractionArtifact).where(ExtractionArtifact.evidence_packet_id == packet_id)
        ).one()
    assert artifact.result_status == "accepted_candidates"
    assert artifact.result_payload["candidates"][0]["review_reasons"] == []


def test_litellm_providers_read_the_answer_schema_from_the_prompt():
    llm = _LLM(_response('{"status":"successful_empty","candidates":[]}'))

    EconomicTaxonomyLLMProvider(lambda **_: llm, model="minimax/MiniMax-M2.7").extract(
        evidence={"original_text": "No economic theme."},
        policy_version="economic-extraction-v2",
        answer_schema=ANSWER_SCHEMA,
    )

    assert json.dumps(ANSWER_SCHEMA, sort_keys=True) in llm.calls[0]["messages"][0]["content"]

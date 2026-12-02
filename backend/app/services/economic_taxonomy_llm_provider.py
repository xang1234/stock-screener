"""Sanctioned LLM and Social-budget adapters for Economic Taxonomy workers."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from decimal import Decimal
from http import HTTPStatus
from typing import Any

from sqlalchemy import func, select

from app.config import settings
from app.infra.db.repositories.economic_taxonomy_work_repo import (
    LEASE_DURATION,
    OPERATOR_REQUEUE_REASON,
)
from app.models.economic_taxonomy_runtime import (
    EvidencePacket,
    ProcessingRequest,
    ProcessingRequestEvent,
)
from app.services.economic_exposure_extraction import (
    CAPACITY_UNAVAILABLE,
    ProviderOutcomeUncertain,
    RetryableProviderError,
    TerminalProviderError,
    UncertainProviderError,
)
from app.services.economic_taxonomy_seed import INITIAL_DIMENSIONS
from app.services.llm.config import (
    MINIMAX_M27,
    OPENCODE_GO_DEEPSEEK_V4_FLASH,
    ZAI_GLM_47_FLASH,
    ModelConfig,
    ModelPreset,
)
from app.services.llm.llm_service import (
    LLMError,
    LLMPreDispatchError,
    LLMRateLimitError,
    LLMService,
)
from app.services.social_anthropic_llm import AnthropicMeteredLLM
from app.services.social_llm_budget_service import (
    AttemptOpen,
    SocialEconomicReservationManager,
    SocialLLMBudgetService,
)

logger = logging.getLogger(__name__)

_EXTRACTION_SYSTEM = """You extract investable economic themes from supplied evidence.
Return one JSON object that matches the JSON schema at the end of this prompt.
Use status successful_empty with candidates [] when no economic exposure is supported,
such as a bare chart or ticker mention. Otherwise use status accepted_candidates.
For each candidate:
- raw_facets gives the theme's value in each dimension, or null when the evidence names
  none. Write each value as a short English term, copied from the evidence when the
  evidence is in English. Set at least one facet.
- Name these categories with the evidence's shortest word for them, in this dimension:
  AI demand or AI technology is end_market or technology "AI", not "AI servers";
  memory chips are industry "memory" when the evidence says memory, even when product
  names the chip (DRAM, HBM);
  high-bandwidth memory is product, spelled as the evidence spells it.
- Apart from the categories above, keep a value's plural and the words that name its
  segment as the evidence writes them: "product tankers", not "product tanker" or
  "tankers". A segment of an industry is one industry value ("crude tankers"), not a
  commodity plus a product. Drop a leading or trailing word for demand or spending
  ("cybersecurity", not "cybersecurity spending"), and a leading "AI" when end_market
  or technology already says AI. What remains is still a verbatim substring.
- product is a specific good or service the companies sell. A category or market
  belongs in industry or end_market. When the evidence names the good behind a demand,
  set it as product next to the end market: "AI accelerator demand" is end_market "AI"
  with product "accelerator".
- When the evidence sets the theme apart from another named category ("separate from
  cybersecurity"), include that phrase in an evidence span.
- evidence_spans are verbatim substrings of original_text or translated_text.
- When two or more facets are set, relationship_evidence holds a verbatim substring
  that contains every set facet value.
- exposure_support says how directly the evidence supports the exposure.
  development_support says whether the evidence reports a concrete development.
- securities lists only security_id values from grounding_snapshot.
- For Social evidence, copy the relevant membership_key values from
  source_metadata.social_memberships into source_membership_keys.
- candidate_kind is technical_setup for a chart pattern or trade setup.
Do not invent securities or facts.

JSON schema:"""

_REVIEW_SYSTEM = f"""You review extracted economic-theme candidates against their evidence.
Return one JSON object only with decisions, one per candidate. Each decision has
candidate_key, decision (accepted, held, or rejected), and reason. Accept only claims
whose theme, mechanism, facets, securities, and quoted evidence are mutually supported.
Judge a candidate's facet values together as one theme. The theme must name an economic
category, which any of these dimensions can hold: {", ".join(INITIAL_DIMENSIONS)}.
Otherwise reject the candidate with reason not_economic_theme, even when the evidence
supports it. Reject:
- a generic business or financial word, or a count of customers or people, as the whole
  theme: customers, biggest customer, sales, free cash flow, acquisition, selloff,
  sector, capacity. Such a word can qualify a category, as in "AI capex";
- a region or country as the only facet. It can scope a theme;
- a value not written in English."""

_RESOLVE_SYSTEM = """You decide how each proposed economic theme relates to the existing themes
shortlisted for it. Return one JSON object that matches the JSON schema at the end of this
prompt, with exactly one decision per claim_ref. Decide by economic mechanism, not by the
words the names share:
- equivalent: the claim and target_ref are the same exposure.
- specialization: the claim is a narrower exposure within target_ref.
- broader: the claim is a broader exposure that contains target_ref.
- distinct: the claim is a separate exposure. When its evidence contrasts it with one of its
  candidates, target_ref names that candidate; otherwise target_ref is none.
- ambiguous: the evidence cannot settle the relationship; target_ref is none.
equivalent, specialization and broader name one candidate, never none. Decide in this order:
1. equivalent, when a candidate names the same exposure as the claim, even in other words;
2. otherwise distinct with the candidate the evidence sets the claim apart from;
3. otherwise, of the candidates that fit, prefer one the claim contains over one that
   contains it, then the one closest to the claim in scope;
4. when none fits, the claim is distinct.
A candidate's mechanism describes one example of its exposure, not the limit of it.
target_ref is one of that claim's own candidate refs (c1, c2, ...) or none.
evidence_spans are verbatim substrings of that claim's evidence_spans supporting the decision.

JSON schema:"""


CLAUDE_HAIKU_55 = ModelConfig(model_id="anthropic/claude-haiku-5-5")
# Extraction, review and resolution each dispatch inside one processing lease.
REQUEST_TIMEOUT_SECONDS = LEASE_DURATION.total_seconds() / 4
# Claude's thinking counts against this cap.
MAX_OUTPUT_TOKENS = 8_000

# The first entry whose credential is configured serves every call.
_PROVIDERS = (
    (lambda: bool((settings.anthropic_api_key or "").strip()), CLAUDE_HAIKU_55),
    (lambda: bool((settings.minimax_api_key or "").strip()), MINIMAX_M27),
    (lambda: bool(settings.zai_api_keys_list), ZAI_GLM_47_FLASH),
    (lambda: bool((settings.opencode_go_api_key or "").strip()), OPENCODE_GO_DEEPSEEK_V4_FLASH),
)


def _configured_model() -> ModelConfig | None:
    return next((model for configured, model in _PROVIDERS if configured()), None)


def _json_payload(text: str) -> dict[str, Any]:
    value = text.strip()
    if "```" in value:
        value = value.split("```", 1)[1]
        if value.lstrip().startswith("json"):
            value = value.lstrip()[4:]
        value = value.split("```", 1)[0]
    parsed = json.loads(value.strip())
    if not isinstance(parsed, dict):
        raise TypeError("provider_response_must_be_object")
    return parsed


async def _dispatch(llm, **kwargs):
    try:
        return await llm.completion(**kwargs)
    finally:
        if isinstance(llm, AnthropicMeteredLLM):
            try:
                await llm.client.close()
            except Exception as exc:  # cleanup must not replace the dispatch outcome
                logger.warning("Anthropic client close failed: %s", type(exc).__name__)


class EconomicTaxonomyLLMProvider:
    """One-dispatch JSON provider shared by extraction, claim review and resolution."""

    def __init__(
        self,
        llm: Callable[..., LLMService | AnthropicMeteredLLM],
        *,
        model: str,
        budget: SocialLLMBudgetService | None = None,
    ):
        self.llm = llm
        self.model = model
        self.budget = budget

    def extract(
        self,
        *,
        evidence: Mapping[str, Any],
        policy_version: str,
        answer_schema: Mapping[str, Any],
    ):
        return self._complete(
            system=f"{_EXTRACTION_SYSTEM}\n{json.dumps(answer_schema, sort_keys=True)}",
            payload={"policy_version": policy_version, "evidence": dict(evidence)},
            output_schema=answer_schema,
        )

    def review(
        self,
        *,
        extraction: Mapping[str, Any],
        policy_version: str,
        facet_catalog_semantic_hash: str,
    ):
        return self._complete(
            system=_REVIEW_SYSTEM,
            payload={
                "policy_version": policy_version,
                "facet_catalog_semantic_hash": facet_catalog_semantic_hash,
                "extraction": dict(extraction),
            },
            output_schema=None,
        )

    def resolve(
        self,
        *,
        claims: list[Mapping[str, Any]],
        policy_version: str,
        answer_schema: Mapping[str, Any],
    ):
        return self._complete(
            system=f"{_RESOLVE_SYSTEM}\n{json.dumps(answer_schema, sort_keys=True)}",
            payload={"policy_version": policy_version, "claims": list(claims)},
            output_schema=answer_schema,
        )

    def _complete(
        self,
        *,
        system: str,
        payload: Mapping[str, Any],
        output_schema: Mapping[str, Any] | None,
    ):
        try:
            # Each dispatch runs in its own event loop, and an async client stays
            # bound to the loop that first used it.
            response = asyncio.run(
                _dispatch(
                    self.llm(output_schema=output_schema),
                    messages=[
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": json.dumps(payload, sort_keys=True, default=str),
                        },
                    ],
                    model=self.model,
                    allow_fallbacks=False,
                    response_format={"type": "json_object"},
                    temperature=0,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                    num_retries=0,
                    metered=True,
                )
            )
        except LLMPreDispatchError as exc:
            raise RetryableProviderError(
                "provider_configuration_error", dispatch_confirmed=False
            ) from exc
        except LLMError as exc:
            # A rate or spend limit refuses the request before inference.
            if isinstance(exc, LLMRateLimitError) or (
                getattr(exc, "status_code", None) == HTTPStatus.PAYMENT_REQUIRED
            ):
                raise RetryableProviderError(
                    CAPACITY_UNAVAILABLE,
                    actual_cost=Decimal(0),
                    dispatch_confirmed=True,
                ) from exc
            raise UncertainProviderError(
                "provider_outcome_uncertain", dispatch_confirmed=True
            ) from exc

        request_id, actual_cost = self._response_metadata(response)
        if response.choices and response.choices[0].finish_reason == "length":
            raise TerminalProviderError(
                "provider_output_truncated",
                provider_request_id=request_id,
                actual_cost=actual_cost,
                dispatch_confirmed=True,
            )
        try:
            result = _json_payload(LLMService.extract_content(response))
        except (json.JSONDecodeError, TypeError) as exc:
            raise TerminalProviderError(
                "invalid_provider_json",
                provider_request_id=request_id,
                actual_cost=actual_cost,
                dispatch_confirmed=True,
            ) from exc
        result["provider_request_id"] = request_id
        result["actual_cost"] = actual_cost
        return result

    def _response_metadata(self, response) -> tuple[str | None, Decimal | None]:
        request_id = getattr(response, "id", None)
        if self.budget is None:
            return request_id, Decimal(0)
        price = self.budget.price(self.model)
        usage = getattr(response, "usage", None)
        inputs = getattr(usage, "prompt_tokens", None)
        outputs = getattr(usage, "completion_tokens", None)
        actual_model = getattr(response, "model", None)
        provider = (getattr(response, "_hidden_params", None) or {}).get(
            "custom_llm_provider"
        )
        if (
            price is None
            or provider != price.provider
            or actual_model not in price.actual_models
            or not isinstance(inputs, int)
            or not isinstance(outputs, int)
            or inputs < 0
            or outputs < 0
        ):
            return request_id, None
        return request_id, price.cost(inputs, outputs)


class _UnmeteredReservation:
    state = "reserved"

    def mark_dispatched(self) -> None:
        self.state = "dispatched"

    def release_pre_dispatch(self) -> None:
        self.state = "released"

    def reconcile(self, *, actual_cost, provider_request_id) -> None:
        self.state = "reconciled"


class RoutedEconomicReservationManager:
    """Use Social's durable budget only for evidence admitted from Social work."""

    INPUT_TOKEN_LIMIT = 20_000
    OUTPUT_TOKEN_LIMIT = MAX_OUTPUT_TOKENS

    def __init__(self, session_factory, *, budget: SocialLLMBudgetService, model: str):
        self.session_factory = session_factory
        self.budget = budget
        self.model = model

    def reserve(self, *, attempt_key, logical_request_id, operation_kind):
        with self.session_factory() as session:
            request = session.get(ProcessingRequest, logical_request_id)
            packet = (
                session.get(EvidencePacket, request.evidence_packet_id)
                if request is not None
                else None
            )
            social_work_id = (packet.source_metadata or {}).get("social_work_id") if packet else None
            # An operator requeue opens a new logical operation, so an uncertain
            # earlier attempt keeps its charge without blocking the retry.
            requeues = session.scalar(
                select(func.count(ProcessingRequestEvent.id)).where(
                    ProcessingRequestEvent.processing_request_id == logical_request_id,
                    ProcessingRequestEvent.event_type == "retry_scheduled",
                    ProcessingRequestEvent.event_payload["reason"].as_string()
                    == OPERATOR_REQUEUE_REASON,
                )
            )
        if social_work_id is None:
            return _UnmeteredReservation()
        if not isinstance(social_work_id, int) or isinstance(social_work_id, bool):
            return None
        price = self.budget.price(self.model)
        if price is None:
            return None
        try:
            return SocialEconomicReservationManager(
                self.budget,
                work_ids=(social_work_id,),
                maximum_usd=price.cost(self.INPUT_TOKEN_LIMIT, self.OUTPUT_TOKEN_LIMIT),
                now=datetime.now(timezone.utc),
                pricing_version=price.version,
                input_token_limit=self.INPUT_TOKEN_LIMIT,
                output_token_limit=self.OUTPUT_TOKEN_LIMIT,
            ).reserve(
                attempt_key=attempt_key,
                logical_request_id=(
                    f"{logical_request_id}:requeue-{requeues}" if requeues else logical_request_id
                ),
                operation_kind=operation_kind,
            )
        except AttemptOpen as open_attempt:
            # An attempt still dispatched when its request is claimed again was
            # almost always cut off with its worker. A live call that outlived the
            # lease only costs an operator requeue: a late answer still reconciles.
            if open_attempt.state == "dispatched":
                self.budget.mark_uncertain(open_attempt.attempt_id)
            raise ProviderOutcomeUncertain("provider_attempt_open") from open_attempt


def build_economic_taxonomy_provider(session_factory):
    model = _configured_model()
    if model is None:
        return None, None
    budget = SocialLLMBudgetService(
        session_factory,
        daily_limit_usd=settings.social_llm_daily_budget_usd,
        budget_timezone=settings.social_llm_budget_timezone,
    )
    # Claude enforces each call's answer schema; the other providers read it in the prompt.
    llm = (
        AnthropicMeteredLLM
        if model.model_id.startswith("anthropic/")
        else lambda output_schema: LLMService(
            use_case="extraction", preset=ModelPreset(primary=model)
        )
    )
    provider = EconomicTaxonomyLLMProvider(llm, model=model.model_id, budget=budget)
    reservations = RoutedEconomicReservationManager(
        session_factory, budget=budget, model=provider.model
    )
    return provider, reservations

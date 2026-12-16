"""Anthropic vision and translation with the Kimi adapters' prompts and checks."""

from __future__ import annotations

import json
import os

import anthropic

from .image_preparation import OpenCodeGoVision
from .kimi_client import http_failure
from .kimi_translation import OpenCodeGoTranslator
from .preparation_failures import PreparationFailure
from .preparation_models import ImageType

DEFAULT_MODEL = "claude-haiku-5-5"

_STRINGS = {"type": "array", "items": {"type": "string"}}
_IMAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "transcription": {"type": "string"},
        "observations": _STRINGS,
        "image_type": {"type": "string", "enum": [kind.value for kind in ImageType]},
        "uncertainties": _STRINGS,
    },
    "required": ["transcription", "observations", "image_type", "uncertainties"],
    "additionalProperties": False,
}
_TRANSLATION_SCHEMA = {
    "type": "object",
    "properties": {"translation": {"type": "string"}},
    "required": ["translation"],
    "additionalProperties": False,
}


def _block(part: dict) -> dict:
    """Convert the Kimi adapters' data-URL image part to an Anthropic image block."""
    if part["type"] != "image_url":
        return part
    header, data = part["image_url"]["url"].split(",", 1)
    media_type = header.removeprefix("data:").removesuffix(";base64")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
    }


class AnthropicJSON:
    """One schema-constrained Messages call per request; the worker owns retries."""

    provider = "anthropic"
    output_schema: dict

    def __init__(self, api_key: str, *, transport=None):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("anthropic_api_key_required")
        self.model = (
            os.environ.get("LIVE_ATTACHMENT_ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL
        )
        self._client = anthropic.Anthropic(
            api_key=api_key.strip(),
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=transport)
            if transport
            else None,
        )

    def complete_json(
        self, messages: list[dict], *, max_tokens: int, read_timeout=20.0
    ) -> dict:
        # Unlike the Kimi byte stream, the SDK has no raw byte cap; max_tokens bounds the reply.
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [
            {
                "role": m["role"],
                "content": m["content"]
                if isinstance(m["content"], str)
                else [_block(part) for part in m["content"]],
            }
            for m in messages
            if m["role"] != "system"
        ]
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                messages=turns,
                **({"system": system} if system else {}),
                thinking={"type": "disabled"},
                output_config={
                    "format": {"type": "json_schema", "schema": self.output_schema}
                },
                timeout=anthropic.Timeout(read_timeout, connect=5.0),
            )
        except anthropic.APIStatusError as exc:
            raise http_failure(
                exc.status_code, exc.response.headers.get("retry-after")
            ) from None
        except anthropic.APITimeoutError:
            raise PreparationFailure("model_timeout") from None
        except anthropic.APIConnectionError:
            raise PreparationFailure("model_connection_failed") from None
        if response.stop_reason != "end_turn":
            raise PreparationFailure("model_response_incomplete")
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            result = json.loads(text)
        except ValueError:
            raise PreparationFailure("model_json_invalid") from None
        if not isinstance(result, dict):
            raise PreparationFailure("model_response_invalid")
        return result


class AnthropicVision(AnthropicJSON):
    policy_version = OpenCodeGoVision.policy_version
    output_schema = _IMAGE_SCHEMA
    describe_image = OpenCodeGoVision.describe_image


class AnthropicTranslator(AnthropicJSON):
    policy_version = OpenCodeGoTranslator.policy_version
    output_schema = _TRANSLATION_SCHEMA
    __call__ = OpenCodeGoTranslator.__call__

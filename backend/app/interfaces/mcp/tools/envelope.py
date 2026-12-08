"""The response contract every tool shares: the envelope a handler returns and
the errors ``call_tool`` reports as ``isError`` responses.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from ..models import ToolCitation, ToolEnvelope, ToolFact, ToolFreshness


class InvalidToolArguments(ValueError):
    """A handler rejected the caller's input after argument parsing."""


class ToolSourceUnavailable(RuntimeError):
    """A canonical source could not answer; the tool must fail closed.

    Raised instead of returning a half-filled payload: a caller must not read
    a ``last_completed_trading_day`` or an ``available`` flag off a source that
    did not respond. ``call_tool`` turns this into an ``isError`` response with
    the given code and a message that carries no internal detail.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def envelope(
    summary: str,
    *,
    facts: list[ToolFact],
    citations: list[ToolCitation],
    next_actions: list[str],
    freshness: ToolFreshness,
    **extra: Any,
) -> ToolEnvelope:
    return ToolEnvelope(
        summary=summary,
        facts=facts,
        citations=citations,
        next_actions=next_actions,
        freshness=freshness,
        **extra,
    )


def facts_from(
    values: dict[str, Any],
    source: str,
    *,
    as_of: date | None = None,
    key_dates: dict[str, date] | None = None,
) -> list[ToolFact]:
    """Build one fact per value, keeping the dictionary's order."""
    return [
        fact(key, value, source, (key_dates or {}).get(key, as_of))
        for key, value in values.items()
    ]


def fact(key: str, value: Any, source: str, as_of: date | None = None) -> ToolFact:
    return ToolFact(
        key=key,
        value=value,
        source=source,
        as_of=as_of.isoformat() if isinstance(as_of, date) else None,
    )


def citation(
    source: str,
    label: str,
    reference: str,
    as_of: date | datetime | str | None = None,
) -> ToolCitation:
    return ToolCitation(
        source=source,
        label=label,
        reference=reference,
        as_of=_as_of_string(as_of),
    )


def _as_of_string(value: date | datetime | str | None) -> str | None:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        candidate = value[:10]
        try:
            return date.fromisoformat(candidate).isoformat()
        except ValueError:
            return None
    return None

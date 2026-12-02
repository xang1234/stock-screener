"""Deterministic and provider-assisted naming for governed theme candidates."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from app.services.economic_taxonomy_seed import normalize_facet


@dataclass(frozen=True, slots=True)
class ThemeNamingCandidate:
    raw_facets: dict[str, str | None]
    normalized_facets: dict[str, str]
    mechanism: str | None


@dataclass(frozen=True, slots=True)
class DimensionProposal:
    dimension_key: str
    raw_value: str


@dataclass(frozen=True, slots=True)
class NamingResult:
    display_name: str | None
    normalized_facets: dict[str, str]
    candidate: ThemeNamingCandidate
    failure_code: str | None = None
    proposal: DimensionProposal | None = None
    # The facets the name stands for; the rest only enrich the theme.
    defining_facets: dict[str, str] | None = None


ProviderNamer = Callable[..., str | Mapping[str, Any]]


def _approved_dimensions(snapshot) -> set[str]:
    dimensions = (
        snapshot.get("dimensions", [])
        if isinstance(snapshot, dict)
        else getattr(snapshot, "dimensions", [])
    )
    return {
        str(row.get("key") if isinstance(row, dict) else row.key)
        for row in dimensions
    }


def _display(value: str) -> str:
    labels = {
        "artificial_intelligence": "AI",
        "memory_semiconductors": "Memory",
        "hbm": "HBM",
    }
    return labels.get(value, value.replace("_", " ").title())


# A short uppercase word as written, such as "BTM", "FC-BGA" or "TPUs". Five
# characters a part is the longest cap that still reads "COPPER", "MEMORY" and
# "CENTERS" as shouted words; a shouted short word ("GOLD") passes as an acronym.
_ACRONYM = re.compile(r"[A-Z0-9]{1,5}(?:-[A-Z0-9]{1,5})*s?")


def _with_acronyms(name: str, raw_texts: Iterable[str]) -> str:
    """Restore the casing the claim wrote: "Fc Bga Substrates" becomes "FC-BGA Substrates"."""

    for text in raw_texts:
        words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", text)
        acronyms = [
            word
            for word in words
            if _ACRONYM.fullmatch(word) and sum(char.isupper() for char in word) >= 2
        ]
        if text.isupper() and len(acronyms) < len(words):
            continue  # "DATA CENTERS" is shouted; "AI GPU" is two acronyms
        for acronym in acronyms:
            titled = " ".join(re.findall(r"[a-z0-9]+", acronym.casefold())).title()
            name = re.sub(
                rf"(?<![A-Za-z0-9]){re.escape(titled)}(?![A-Za-z0-9])", acronym, name
            )
    return name


_AI_TOKENS = frozenset({"ai", "artificial", "intelligence"})
_MEMORY_TOKENS = frozenset({"memory", "hbm", "dram", "nand"})
# Words that restate the memory industry or AI, so "AI memory chips" is no more
# specific than the memory industry, while "DRAM memory" is.
_GENERIC_MEMORY_TOKENS = _AI_TOKENS | {
    "memory",
    "memories",
    "chip",
    "chips",
    "semiconductor",
    "semiconductors",
}


def _deterministic_name(facets: Mapping[str, str]) -> tuple[str, tuple[str, ...]] | None:
    """Return the name and the facets that define it.

    The most specific facet names the theme: a product, then a technology,
    outranks the industry and the end market. Resolution compares only the
    defining facets, so claims that share a name but differ in an incidental
    facet (end market, product) join one theme.
    """
    if facets.get("product") == "hbm":
        # HBM specializes AI Memory, so a claim that names HBM belongs to HBM.
        return "HBM", ("product",)
    if facets.get("industry") == "memory_semiconductors":
        words = {
            key: set(facets[key].split("_"))
            for key in ("product", "technology")
            if key in facets
        }
        for key, value in words.items():
            if not value <= _GENERIC_MEMORY_TOKENS:
                return _display(facets[key]), (key,)
        # Defined by industry alone, so AI demand and AI technology claims, and
        # their incidental facets, never split AI Memory in two.
        if facets.get("end_market") == "artificial_intelligence" or any(
            _AI_TOKENS & value for value in words.values()
        ):
            return "AI Memory", ("industry",)
        return "Memory", ("industry",)
    if facets.get("technology") == "artificial_intelligence":
        # AI is the generic technology tag, not a specific technology, so AI
        # technology inside an industry, such as AI Security, names the compound.
        # An industry that only restates AI ("ai_chip" keeps "chip") never doubles
        # the prefix, and memory words stay with the memory and HBM names.
        industry = [
            token
            for token in facets.get("industry", "").split("_")
            if token and token not in _AI_TOKENS
        ]
        if industry and not _MEMORY_TOKENS & set(industry):
            return f"AI {_display('_'.join(industry))}", ("technology", "industry")
        # An AI product, such as an accelerator, names the product, as it does
        # under AI demand. Only plain AI technology is Artificial Intelligence.
        if "product" not in facets:
            return "Artificial Intelligence", ("technology",)
    if facets.get("commodity") and facets.get("industry"):
        # ponytail: commodity plus industry is the only compound name; add pairs as contracts need them.
        return _display(f"{facets['commodity']}_{facets['industry']}"), (
            "commodity",
            "industry",
        )
    for key in (
        "product",
        "technology",
        "industry",
        "commodity",
        "infrastructure",
        "end_market",
        "supply_chain",
        "customer",
        "geography",
        "policy",
        "regulation",
        "macro",
    ):
        if key in facets:
            return _display(facets[key]), (key,)
    return None


def _without_tokens(industry: str, tokens) -> str:
    """'copper_miners' under commodity copper is the industry 'miners'."""

    remainder = [token for token in industry.split("_") if token not in tokens]
    return "_".join(remainder) or industry


def _implies_unsupported_specificity(
    display_name: str, facets: Mapping[str, str]
) -> bool:
    lowered = display_name.casefold()
    if ("hbm" in lowered or "high bandwidth memory" in lowered) and facets.get(
        "product"
    ) != "hbm":
        return True
    if "memory" in lowered and not (
        facets.get("industry") == "memory_semiconductors"
        or facets.get("product") == "hbm"
    ):
        return True
    return (
        "ai" in lowered.split() or "artificial intelligence" in lowered
    ) and not (
        facets.get("end_market") == "artificial_intelligence"
        or facets.get("technology") == "artificial_intelligence"
    )


def name_candidate(
    *,
    facets: Mapping[str, str | None],
    snapshot,
    mechanism: str | None = None,
    provider_namer: ProviderNamer | None = None,
) -> NamingResult:
    """Validate facets first, then name without inventing semantic specificity."""

    raw_facets = dict(facets)
    validated_mechanism = mechanism.strip() if mechanism and mechanism.strip() else None
    approved_dimensions = _approved_dimensions(snapshot)
    normalized: dict[str, str] = {}
    raw_text: dict[str, str] = {}
    for raw_key, raw_value in raw_facets.items():
        if raw_value is None:
            continue
        key = str(raw_key).strip().lower().replace(" ", "_")
        if key not in approved_dimensions:
            candidate = ThemeNamingCandidate(
                raw_facets, normalized, validated_mechanism
            )
            return NamingResult(
                display_name=None,
                normalized_facets=normalized,
                candidate=candidate,
                failure_code="unknown_dimension",
                proposal=DimensionProposal(key, str(raw_value)),
            )
        normalized[key] = normalize_facet(key, str(raw_value))
        raw_text[key] = str(raw_value)

    if "commodity" in normalized and "industry" in normalized:
        normalized["industry"] = _without_tokens(
            normalized["industry"], set(normalized["commodity"].split("_"))
        )
    if normalized.get("technology") == "artificial_intelligence" and "industry" in normalized:
        # The name and its defining facet agree: "AI chip" and "chip" are one industry.
        normalized["industry"] = _without_tokens(normalized["industry"], _AI_TOKENS)
    candidate = ThemeNamingCandidate(raw_facets, normalized, validated_mechanism)
    if provider_namer is None:
        named = _deterministic_name(normalized)
        return NamingResult(
            display_name=(
                _with_acronyms(named[0], (raw_text[key] for key in named[1]))
                if named
                else None
            ),
            normalized_facets=normalized,
            candidate=candidate,
            defining_facets={key: normalized[key] for key in named[1]} if named else None,
        )

    if validated_mechanism is None:
        return NamingResult(
            display_name=None,
            normalized_facets=normalized,
            candidate=candidate,
            failure_code="requires_naming_review",
        )

    provider_result = provider_namer(
        mechanism=validated_mechanism,
        facets=MappingProxyType(dict(normalized)),
    )
    returned_facets = normalized
    if isinstance(provider_result, str):
        display_name = provider_result.strip()
    elif isinstance(provider_result, Mapping):
        display_name = str(provider_result.get("display_name") or "").strip()
        proposed_facets = provider_result.get("facets", normalized)
        if not isinstance(proposed_facets, Mapping):
            display_name = ""
        else:
            returned_facets = dict(proposed_facets)
    else:
        display_name = ""

    if (
        not display_name
        or returned_facets != normalized
        or _implies_unsupported_specificity(display_name, normalized)
    ):
        return NamingResult(
            display_name=None,
            normalized_facets=normalized,
            candidate=candidate,
            failure_code="requires_naming_review",
        )
    return NamingResult(
        display_name=display_name,
        normalized_facets=normalized,
        candidate=candidate,
    )

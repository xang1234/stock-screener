"""Research list and detail views over one published Economic Theme generation.

The catalog snapshot is the source for every theme field. Ranking cohorts come
from the generation's sealed metric rows, the population the percentiles were
ranked in. A cohort the rows cannot reproduce is reported unknown, never
rebuilt from the themes the catalog happens to list.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from urllib.parse import urlsplit
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.economic_taxonomy_runtime import ThemeMetric
from app.services.economic_theme_metrics_service import (
    EconomicThemeMetricsService,
    MetricValue,
)
from app.services.economic_theme_read_service import EconomicThemeReader
from app.utils.datetime_utils import as_aware_utc

RESEARCH_CONTRACT_VERSION = "economic-theme-research-v1"
RANKING_VIEWS = (
    "broad_confirmation",
    "technical_attention",
    "fundamental_attention",
    "narrative_attention",
    "emerging",
)
_CHANNEL_VIEWS = {
    "technical": "technical_attention",
    "fundamental": "fundamental_attention",
    "narrative": "narrative_attention",
}
_PUBLISHED_FIELDS = (
    "aliases",
    "constituents",
    "deduplicated_source_family_count",
    "definition",
    "derived_observation_count",
    "developments",
    "direct_observation_count",
    "facets",
    "lifecycle",
    "mechanism",
    "metrics",
    "relationships",
    "signals",
)
_UNVERIFIED = "ranking_population_unverified"


def read_theme_research(db: Session, generation_id: UUID | None = None) -> ThemeResearch:
    """One catalog read and one metric-row read, whatever the theme count."""

    catalog = EconomicThemeReader(db).read_catalog(generation_id)
    population = db.execute(
        select(
            ThemeMetric.economic_theme_id,
            ThemeMetric.ranking_view,
            ThemeMetric.available,
            ThemeMetric.raw_value,
            ThemeMetric.percentile,
            ThemeMetric.components,
        ).where(ThemeMetric.metrics_revision_id == UUID(catalog["metrics_revision_id"]))
    ).all()
    return ThemeResearch(catalog, population)


class ThemeResearch:
    def __init__(self, catalog: dict, population) -> None:
        self.catalog = catalog
        self.themes = {row["economic_theme_id"]: row for row in catalog["themes"]}
        self.canonical = {
            str(row["source_theme_id"]): EconomicThemeReader.canonical_theme_id(
                catalog, str(row["source_theme_id"])
            )
            for row in catalog.get("redirects", [])
        }
        self.cohorts = {
            view: _cohort(
                view,
                catalog["themes"],
                [row for row in population if row.ranking_view == view],
            )
            for view in RANKING_VIEWS
        }

    def list_view(self) -> dict:
        return {
            **self._envelope(),
            "redirects": [
                {
                    "source_theme_id": str(row["source_theme_id"]),
                    "target_theme_id": str(row["target_theme_id"]),
                    "canonical_theme_id": self._live(str(row["source_theme_id"])),
                    "reason": row.get("reason"),
                }
                for row in self.catalog.get("redirects", [])
            ],
            "themes": [self._summary(theme) for theme in self.catalog["themes"]],
        }

    def detail_view(self, theme_id: str) -> dict | None:
        canonical = self._live(theme_id)
        if canonical is None:
            return None
        theme = self.themes[canonical]
        return {
            **self._envelope(),
            "requested_economic_theme_id": theme_id,
            "economic_theme_id": canonical,
            "theme": {
                **self._summary(theme),
                "definition": theme.get("definition"),
                "relationships": [
                    self._relationship(canonical, row)
                    for row in theme.get("relationships") or []
                ],
                "signals": _signals(theme.get("signals") or []),
                "exposures": _exposures(theme.get("constituents") or []),
                "developments": [
                    _development(row) for row in theme.get("developments") or []
                ],
            },
        }

    def _live(self, theme_id: str) -> str | None:
        canonical = self.canonical.get(theme_id, theme_id)
        return canonical if canonical in self.themes else None

    def _envelope(self) -> dict:
        catalog = self.catalog
        generation = catalog["generation"]
        return {
            "research_contract_version": RESEARCH_CONTRACT_VERSION,
            "generation_id": catalog["generation_id"],
            "published_at": _utc(generation.get("published_at")),
            "as_of": _utc(catalog.get("metrics_as_of")),
            "generation": generation,
            "taxonomy_version_id": catalog.get("taxonomy_version_id"),
            "metrics_revision_id": catalog.get("metrics_revision_id"),
            "metrics_formula_version": catalog.get("metrics_formula_version"),
            "ranking_cohorts": {
                view: {key: value for key, value in cohort.items() if key != "positions"}
                for view, cohort in self.cohorts.items()
            },
        }

    def _summary(self, theme: dict) -> dict:
        theme_id = theme["economic_theme_id"]
        metrics = theme.get("metrics") or {}
        developments = theme.get("developments")
        signals = theme.get("signals")
        constituents = theme.get("constituents")
        return {
            "economic_theme_id": theme_id,
            "display_name": theme.get("display_name"),
            "mechanism": theme.get("mechanism"),
            "lifecycle": theme.get("lifecycle"),
            "aliases": theme.get("aliases"),
            "facets": theme.get("facets"),
            "rankings": {
                view: self._ranking(theme_id, metrics.get(view), view)
                for view in RANKING_VIEWS
            },
            "evidence": {
                "direct_observation_count": theme.get("direct_observation_count"),
                "derived_observation_count": theme.get("derived_observation_count"),
                "source_family_count": theme.get("deduplicated_source_family_count"),
                "source_family_count_by_channel": {
                    channel: _family_count(metrics.get(view))
                    for channel, view in _CHANNEL_VIEWS.items()
                },
                "development_count": _count(developments),
                "development_support_counts": _tally(
                    developments, "development_support"
                ),
                "signal_count": _count(signals),
                "latest_signal_at": max(
                    filter(None, (_utc(row.get("available_at")) for row in signals or [])),
                    default=None,
                ),
            },
            "exposure": _exposure_summary(constituents),
            "relationship_count": _count(theme.get("relationships")),
            "absent_fields": [field for field in _PUBLISHED_FIELDS if field not in theme],
        }

    def _ranking(self, theme_id: str, published: dict | None, view: str) -> dict:
        published = published or {}
        eligible = published.get("availability") == "available"
        cohort = self.cohorts[view]
        position = (cohort.get("positions") or {}).get(theme_id) if eligible else None
        if not published:
            reason = "not_published"
        elif eligible:
            reason = None
        else:
            reason = (published.get("components") or {}).get("reason") or "unspecified"
        return {
            "eligible": eligible,
            "reason": reason,
            "raw_value": published.get("raw_value"),
            "percentile": published.get("percentile"),
            "rank": position[0] if position else None,
            "tied_count": position[1] if position else None,
            "rank_reason": None
            if position
            else "not_eligible"
            if not eligible
            else _UNVERIFIED,
        }

    def _relationship(self, own: str, row: dict) -> dict:
        role = "source" if str(row.get("source_theme_id")) == own else "target"
        related = str(
            row.get("target_theme_id") if role == "source" else row.get("source_theme_id")
        )
        canonical = self._live(related)
        return {
            "relationship_id": row.get("id"),
            "kind": row.get("kind"),
            "direction": row.get("direction"),
            "discriminator": row.get("discriminator"),
            "role": role,
            "related_theme_id": related,
            "related_canonical_theme_id": canonical,
            "related_display_name": (
                self.themes[canonical].get("display_name") if canonical else None
            ),
            "related_status": "unavailable"
            if canonical is None
            else "live"
            if canonical == related
            else "merged",
        }


def _cohort(view: str, themes: list[dict], rows: list) -> dict:
    """The view's ranked population, verified against the formula and catalog."""

    ranked = [row for row in rows if row.available and row.raw_value is not None]
    reranked = EconomicThemeMetricsService.rank(
        [MetricValue("available", float(row.raw_value)) for row in ranked]
    )
    by_theme = {str(row.economic_theme_id): row for row in rows}
    verified = all(
        _same(row.percentile, value.percentile) for row, value in zip(ranked, reranked)
    ) and all(
        _matches((theme.get("metrics") or {}).get(view), by_theme.get(theme["economic_theme_id"]))
        for theme in themes
    )
    if not verified:
        return {
            "status": "unknown",
            "size": None,
            "ineligible_reasons": None,
            "reason": _UNVERIFIED,
        }
    raws = sorted(float(row.raw_value) for row in ranked)
    return {
        "status": "known",
        "size": len(ranked),
        "ineligible_reasons": dict(
            Counter(
                (row.components or {}).get("reason") or "unspecified"
                for row in rows
                if not row.available
            )
        ),
        "reason": None,
        # Competition rank: one plus the themes ranked strictly higher.
        "positions": {
            str(row.economic_theme_id): (
                len(raws) - bisect_right(raws, float(row.raw_value)) + 1,
                bisect_right(raws, float(row.raw_value))
                - bisect_left(raws, float(row.raw_value)),
            )
            for row in ranked
        },
    }


def _matches(published: dict | None, row) -> bool:
    if row is None:
        return (published or {}).get("availability") != "available"
    published = published or {}
    return (
        (published.get("availability") == "available") == bool(row.available)
        and _same(published.get("raw_value"), row.raw_value)
        and _same(published.get("percentile"), row.percentile)
    )


def _same(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


def _family_count(published: dict | None) -> int | None:
    families = ((published or {}).get("components") or {}).get(
        "direct_source_family_ids"
    )
    return len(families) if isinstance(families, list) else None


def _count(rows) -> int | None:
    return len(rows) if isinstance(rows, list) else None


def _tally(rows, field: str) -> dict | None:
    return dict(Counter(row.get(field) for row in rows)) if isinstance(rows, list) else None


def _exposure_summary(rows) -> dict:
    if not isinstance(rows, list):
        return dict.fromkeys(
            (
                "exposure_count",
                "security_count",
                "unresolved_exposure_count",
                "markets",
                "exposure_kind_counts",
            )
        )
    return {
        "exposure_count": len(rows),
        "security_count": len(
            {row["security_id"] for row in rows if row.get("security_id") is not None}
        ),
        "unresolved_exposure_count": sum(
            1
            for row in rows
            if row.get("security_id") is None or not row.get("canonical_symbol")
        ),
        "markets": sorted({row["market"] for row in rows if row.get("market")}),
        "exposure_kind_counts": _tally(rows, "exposure_kind"),
    }


def _exposures(rows: list[dict]) -> list[dict]:
    """One group per published security, every exposure kind and strength kept."""

    groups: dict = {}
    for row in rows:
        security_id = row.get("security_id")
        key = security_id if security_id is not None else ("exposure", row.get("exposure_id"))
        group = groups.setdefault(
            key,
            {
                "security_id": security_id,
                "canonical_symbol": row.get("canonical_symbol"),
                "market": row.get("market"),
                "symbol_reason": None
                if row.get("canonical_symbol")
                else "symbol_unavailable",
                "exposures": [],
            },
        )
        strength = row.get("exposure_strength")
        payload = row.get("payload") or {}
        group["exposures"].append(
            {
                "exposure_id": row.get("exposure_id"),
                "exposure_kind": row.get("exposure_kind"),
                "exposure_strength": strength,
                "strength_reason": None if strength is not None else "not_rated",
                "directness": payload.get("directness"),
                "source_family_id": payload.get("source_family_id"),
            }
        )
    for group in groups.values():
        group["exposures"].sort(
            key=lambda value: (
                value["exposure_strength"] is None,
                -(value["exposure_strength"] or 0.0),
                str(value["exposure_id"]),
            )
        )
    return list(groups.values())


def _signals(rows: list[dict]) -> list[dict]:
    signals = [
        {
            "signal_id": row.get("signal_id"),
            "signal_kind": row.get("signal_kind"),
            "available_at": _utc(row.get("available_at")),
            "effective_at": _utc((row.get("payload") or {}).get("effective_at")),
            "security_id": row.get("security_id"),
            "canonical_symbol": row.get("canonical_symbol"),
            "market": row.get("market"),
        }
        for row in rows
    ]
    return sorted(
        signals,
        key=lambda row: (row["available_at"] or "", str(row["signal_id"])),
        reverse=True,
    )


def _development(row: dict) -> dict:
    return {
        "observation_id": row.get("observation_id"),
        "analysis_channel": row.get("analysis_channel"),
        "development_support": row.get("development_support"),
        "classification": row.get("classification"),
        "facts": row.get("facts"),
        "citations": [_citation(value) for value in row.get("citations") or []],
    }


def _citation(value) -> dict:
    if not isinstance(value, dict):
        return {
            "source_id": None,
            "quote": None,
            "url": None,
            "url_reason": "malformed_citation",
        }
    url = value.get("url")
    safe = _safe_url(url)
    return {
        "source_id": value.get("source_id"),
        "quote": value.get("quote"),
        "url": safe,
        "url_reason": None
        if safe
        else "url_unavailable"
        if url in (None, "")
        else "unsafe_url",
    }


def _safe_url(value) -> str | None:
    """An absolute http(s) link with a host and no credentials, else None."""

    if not isinstance(value, str) or any(
        ord(char) <= 0x20 or ord(char) == 0x7F or char == "\\" for char in value
    ):
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        return None
    return None if "@" in parts.netloc else value


def _utc(value) -> str | None:
    """Published timestamps as UTC ISO-8601; a naive one is already UTC."""

    if not value:
        return None
    return as_aware_utc(datetime.fromisoformat(str(value))).isoformat()

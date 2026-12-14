"""Research list and detail views over one published Economic Theme generation.

The catalog snapshot is the source for every theme field, except a market
list's price summaries (stored at publication) and rank history (captured
history), which are read as stored and never recomputed. Ranking cohorts come
from the generation's sealed metric rows, the population the percentiles were
ranked in. A cohort the rows cannot reproduce is reported unknown, never
rebuilt from the themes the catalog happens to list. A rank's ``tied_count``
includes the theme itself, so an untied theme has 1.
"""

from __future__ import annotations

import math
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime
from typing import NamedTuple
from urllib.parse import urlsplit
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.economic_taxonomy_runtime import ThemeMetric
from app.models.theme_history import EconomicThemeMarketSummary
from app.services.economic_theme_metrics_service import (
    EconomicThemeMetricsService,
    MetricValue,
)
from app.services.economic_theme_read_service import (
    EconomicThemeReader,
    ReaderSnapshotCoherenceError,
)
from app.utils.datetime_utils import as_aware_utc

RESEARCH_CONTRACT_VERSION = "economic-theme-research-v2"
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
_TOP_SYMBOLS = 5
_SUMMARY_FIELDS = (
    "market",
    "as_of_date",
    "benchmark_symbol",
    "eligible_count",
    "priced_count",
    "single_stock",
    "rel_return_5d",
    "rel_return_21d",
    "rel_return_63d",
    "median_rs_rating",
    "scan_id",
    "scan_is_stale",
    "reason",
)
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
# The snapshot builder publishes this reason for a theme with no metric row.
_NOT_COMPUTED = "not_computed"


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
    return ThemeResearch(catalog, population, db)


def read_theme_exposures(
    db: Session, symbols: list[str], generation_id: UUID | None = None
) -> dict:
    if generation_id is None:
        mode = EconomicThemeReader(db).select_authority().mode
        if mode != "economic":
            return {
                "research_contract_version": RESEARCH_CONTRACT_VERSION,
                "generation_id": None,
                "published_at": None,
                "authority_mode": mode,
                "exposures_by_symbol": {},
            }
    return read_theme_research(db, generation_id).exposures_by_symbol(symbols)


class ThemeResearch:
    def __init__(self, catalog: dict, population, db: Session | None = None) -> None:
        self.catalog = catalog
        self.db = db
        self.themes = {row["economic_theme_id"]: row for row in catalog["themes"]}
        self.canonical = _resolve_redirects(catalog.get("redirects", []))
        self.relationships = self._index_relationships()
        self.cohorts = {
            view: _verified_cohort(
                view,
                catalog["themes"],
                [row for row in population if row.ranking_view == view],
            )
            for view in RANKING_VIEWS
        }

    def list_view(self, market: str | None = None) -> dict:
        """The catalog's themes; with a market, also its price summaries and rank history.

        The market fields read stored rows only: summaries persisted when the
        generation published, and captured history.
        """

        view = {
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
            "themes": [
                {
                    **self._summary(theme),
                    "top_symbols": _top_symbols(theme.get("constituents"), market),
                }
                for theme in self.catalog["themes"]
            ],
        }
        if market is None or self.db is None:
            return view
        # theme_history imports this module.
        from app.services.theme_history import read_rank_context

        published_at = self._published_at()
        window, rank_change = read_rank_context(
            self.db,
            generation_id=self.catalog["generation_id"],
            published_at=published_at,
            ranks={
                theme["economic_theme_id"]: {
                    view_name: theme["rankings"][view_name]["rank"] for view_name in RANKING_VIEWS
                }
                for theme in view["themes"]
            },
            canonical=self.canonical,
        )
        first_seen = self._first_seen()
        summaries = _market_summaries(self.db, self.catalog["generation_id"], market)
        for theme in view["themes"]:
            theme_id = theme["economic_theme_id"]
            theme["market_summary"] = summaries.get(theme_id)
            theme["rank_change"] = rank_change.get(theme_id)
            theme["first_seen_at"] = first_seen.get(theme_id)
        return {**view, "market": market, "history_window": window}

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
                "first_seen_at": self._first_seen(
                    {canonical}
                    | {source for source, target in self.canonical.items() if target == canonical}
                ).get(canonical),
                "definition": theme.get("definition"),
                "relationships": self._relationships_of(theme),
                "signals": _signals(theme.get("signals")),
                "exposures": _exposures_by_security(theme.get("constituents")),
                "developments": (
                    list(map(_development, developments))
                    if isinstance(developments := theme.get("developments"), list)
                    else None
                ),
            },
        }

    def exposures_by_symbol(self, symbols: list[str]) -> dict:
        wanted = {symbol.casefold() for symbol in symbols}
        claims: dict[str, dict[str, list[dict]]] = {}
        for theme in self.catalog["themes"]:
            for row in theme.get("constituents") or []:
                key = str(row.get("canonical_symbol") or "").casefold()
                if key in wanted:
                    claims.setdefault(key, {}).setdefault(
                        theme["economic_theme_id"], []
                    ).append(row)
        positions = self.cohorts["broad_confirmation"].get("positions", {})

        def entry(theme_id: str, rows: list[dict]) -> dict:
            theme = self.themes[theme_id]
            return {
                "economic_theme_id": theme_id,
                "display_name": theme.get("display_name"),
                "lifecycle": theme.get("lifecycle"),
                "exposure_kinds": sorted(
                    {row["exposure_kind"] for row in rows if row.get("exposure_kind")}
                ),
                "max_strength": max(
                    (
                        row["exposure_strength"]
                        for row in rows
                        if row.get("exposure_strength") is not None
                    ),
                    default=None,
                ),
            }

        def order(row: dict) -> tuple:
            position = positions.get(row["economic_theme_id"])
            return (
                position is None,
                position.rank if position else 0,
                str(row["display_name"] or "").casefold(),
                row["economic_theme_id"],
            )

        found = {
            key: sorted((entry(*item) for item in themes.items()), key=order)
            for key, themes in claims.items()
        }
        generation = self.catalog["generation"]
        return {
            "research_contract_version": RESEARCH_CONTRACT_VERSION,
            "generation_id": self.catalog["generation_id"],
            "published_at": _utc(generation.get("published_at")),
            "authority_mode": generation.get("authority_mode"),
            "exposures_by_symbol": {
                symbol: found.get(symbol.casefold(), []) for symbol in symbols
            },
        }

    def _live(self, theme_id: str) -> str | None:
        canonical = self.canonical.get(theme_id, theme_id)
        return canonical if canonical in self.themes else None

    def _published_at(self) -> datetime | None:
        value = _utc(self.catalog["generation"].get("published_at"))
        return as_aware_utc(datetime.fromisoformat(value)) if value else None

    def _first_seen(self, theme_ids: set[str] | None = None) -> dict[str, str]:
        if self.db is None:
            return {}
        # theme_history imports this module.
        from app.services.theme_history import first_seen_at

        return first_seen_at(
            self.db,
            published_at=self._published_at(),
            canonical=self.canonical,
            theme_ids=theme_ids,
        )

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
                    channel: _channel_families(metrics.get(view))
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
            "channel_activity": {
                view: _daily_contribution_count(metrics.get(view))
                for view in _CHANNEL_VIEWS.values()
            },
            "relationship_count": _count(self._relationships_of(theme)),
            "absent_fields": [field for field in _PUBLISHED_FIELDS if field not in theme],
        }

    def _ranking(self, theme_id: str, published: dict | None, view: str) -> dict:
        eligible = _eligible(published)
        position = self.cohorts[view].get("positions", {}).get(theme_id) if eligible else None
        published = published or {}
        return {
            "eligible": eligible,
            "reason": None if eligible else _reason(published),
            "raw_value": published.get("raw_value"),
            "percentile": published.get("percentile"),
            "rank": position.rank if position else None,
            "tied_count": position.tied_count if position else None,
            "rank_reason": None
            if position
            else _UNVERIFIED
            if eligible
            else "not_eligible"
            if eligible is False
            else "eligibility_unknown",
        }

    def _relationships_of(self, theme: dict) -> list[dict] | None:
        if "relationships" not in self.catalog and "relationships" not in theme:
            return None
        return self.relationships[theme["economic_theme_id"]]

    def _index_relationships(self) -> dict[str, list[dict]]:
        """Each relationship under both live ends, with merged endpoints followed.

        Merges leave relationship rows on the merged ID, so the snapshot lists a
        row only on the live theme that is a raw endpoint. Older snapshots carry
        only those per-theme lists; newer ones also list every row at catalog
        level. Their union by row ID is the whole set either way.
        """

        rows: dict = {}
        for group in (
            self.catalog.get("relationships"),
            *(theme.get("relationships") for theme in self.catalog["themes"]),
        ):
            for row in group or []:
                key = row.get("id") or tuple(
                    row.get(field)
                    for field in (
                        "source_theme_id",
                        "target_theme_id",
                        "kind",
                        "direction",
                        "discriminator",
                    )
                )
                rows.setdefault(key, row)
        index: dict[str, list[dict]] = {theme_id: [] for theme_id in self.themes}
        for row in rows.values():
            source = str(row.get("source_theme_id"))
            target = str(row.get("target_theme_id"))
            live_source, live_target = self._live(source), self._live(target)
            if live_source is not None and live_source == live_target:
                continue
            if live_source is not None:
                index[live_source].append(self._relationship(row, "source", target))
            if live_target is not None:
                index[live_target].append(self._relationship(row, "target", source))
        return index

    def _relationship(self, row: dict, role: str, related: str) -> dict:
        canonical = self._live(related)
        return {
            "relationship_id": row.get("id"),
            "kind": row.get("kind"),
            "direction": row.get("direction"),
            "discriminator": row.get("discriminator"),
            "source_theme_id": str(row.get("source_theme_id")),
            "target_theme_id": str(row.get("target_theme_id")),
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


class _Position(NamedTuple):
    rank: int
    tied_count: int


def _competition_rank(raws: list[float], raw: float) -> _Position:
    right = bisect_right(raws, raw)
    return _Position(len(raws) - right + 1, right - bisect_left(raws, raw))


def _resolve_redirects(redirects) -> dict[str, str]:
    """Every redirect source mapped to the end of its chain, each link walked once."""

    target_of = {str(row["source_theme_id"]): str(row["target_theme_id"]) for row in redirects}
    resolved: dict[str, str] = {}
    for start in target_of:
        chain: dict[str, None] = {}
        node = start
        while node in target_of and node not in resolved:
            if node in chain:
                raise ReaderSnapshotCoherenceError("economic_theme_redirect_cycle")
            chain[node] = None
            node = target_of[node]
        resolved.update(dict.fromkeys(chain, resolved.get(node, node)))
    return resolved


def _verified_cohort(view: str, themes: list[dict], rows: list) -> dict:
    published = [
        (theme["economic_theme_id"], (theme.get("metrics") or {}).get(view))
        for theme in themes
    ]
    eligibility_unknown_count = sum(_eligible(metric) is None for _, metric in published)
    ranked = [row for row in rows if row.available and row.raw_value is not None]
    reranked = EconomicThemeMetricsService.rank(
        [MetricValue("available", float(row.raw_value)) for row in ranked]
    )
    by_theme = {str(row.economic_theme_id): row for row in rows}
    verified = all(
        _same(row.percentile, value.percentile) for row, value in zip(ranked, reranked)
    ) and all(_matches(metric, by_theme.get(theme_id)) for theme_id, metric in published)
    if not verified:
        return {
            "status": "unknown",
            "size": None,
            "ineligible_reasons": None,
            "eligibility_unknown_count": eligibility_unknown_count,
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
        "eligibility_unknown_count": eligibility_unknown_count,
        "reason": None,
        "positions": {
            str(row.economic_theme_id): _competition_rank(raws, float(row.raw_value))
            for row in ranked
        },
    }


def _eligible(published: dict | None) -> bool | None:
    if not published or _reason(published) == _NOT_COMPUTED:
        return None
    return published.get("availability") == "available"


def _reason(published: dict) -> str:
    if not published:
        return "not_published"
    return (published.get("components") or {}).get("reason") or "unspecified"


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


def _channel_families(published: dict | None) -> dict:
    components = (published or {}).get("components") or {}
    families = components.get("direct_source_family_ids")
    known = isinstance(families, list)
    return {
        "count": len(families) if known else None,
        "window_days": components.get("window_days"),
        "reason": None if known else _reason(published or {}),
    }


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
                "security_count_by_market",
                "exposure_kind_counts",
            )
        )
    by_market: dict[str, set] = {}
    for row in rows:
        if row.get("security_id") is not None and row.get("market"):
            by_market.setdefault(row["market"], set()).add(row["security_id"])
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
        "markets": sorted(by_market),
        "security_count_by_market": {
            market: len(ids) for market, ids in sorted(by_market.items())
        },
        "exposure_kind_counts": _tally(rows, "exposure_kind"),
    }


def _exposures_by_security(rows) -> list[dict] | None:
    if not isinstance(rows, list):
        return None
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
                "rationale": payload.get("rationale"),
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


def _top_symbols(rows, market: str | None) -> list[dict]:
    """Up to five distinct symbols: ``market``'s first, then strongest, then by name."""

    def order(entry: dict) -> tuple:
        strength = entry["exposure_strength"]
        return (entry["market"] != market, strength is None, -(strength or 0.0), entry["symbol"])

    best: dict[str, dict] = {}
    for row in rows if isinstance(rows, list) else []:
        symbol = row.get("canonical_symbol")
        if not symbol:
            continue
        entry = {
            "symbol": symbol,
            "market": row.get("market"),
            "exposure_strength": row.get("exposure_strength"),
            "directness": (row.get("payload") or {}).get("directness"),
        }
        if symbol not in best or order(entry) < order(best[symbol]):
            best[symbol] = entry
    return sorted(best.values(), key=order)[:_TOP_SYMBOLS]


def _daily_contribution_count(published: dict | None) -> int | None:
    value = ((published or {}).get("components") or {}).get("daily_contribution_count")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _market_summaries(db: Session, generation_id: str, market: str) -> dict[str, dict]:
    rows = db.scalars(
        select(EconomicThemeMarketSummary).where(
            EconomicThemeMarketSummary.generation_id == UUID(generation_id),
            EconomicThemeMarketSummary.market == market,
        )
    )
    return {
        str(row.economic_theme_id): {
            **{field: getattr(row, field) for field in _SUMMARY_FIELDS},
            "as_of_date": row.as_of_date.isoformat() if row.as_of_date else None,
        }
        for row in rows
    }


def _signals(rows) -> list[dict] | None:
    if not isinstance(rows, list):
        return None
    return sorted(
        map(_signal, rows),
        key=lambda row: (row["available_at"] or "", str(row["signal_id"])),
        reverse=True,
    )


def _signal(row: dict) -> dict:
    available_at, available_at_reason = _timestamp(row.get("available_at"), "missing")
    return {
        "signal_id": row.get("signal_id"),
        "signal_kind": row.get("signal_kind"),
        "available_at": available_at,
        "available_at_reason": available_at_reason,
        "effective_at": _utc((row.get("payload") or {}).get("effective_at")),
        "security_id": row.get("security_id"),
        "canonical_symbol": row.get("canonical_symbol"),
        "market": row.get("market"),
    }


def _development(row: dict) -> dict:
    # Snapshots so far publish no development date; never infer one from facts.
    published_at, date_reason = _timestamp(row.get("published_at"), "undated")
    return {
        "observation_id": row.get("observation_id"),
        "analysis_channel": row.get("analysis_channel"),
        "development_support": row.get("development_support"),
        "classification": row.get("classification"),
        "published_at": published_at,
        "date_reason": date_reason,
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
    if not isinstance(value, str) or any(map(_unsafe_char, value)):
        return None
    try:
        parts = urlsplit(value)
        # Reading .port raises ValueError for a non-numeric or out-of-range port.
        if (
            parts.scheme.lower() not in {"http", "https"}
            or not parts.hostname
            or parts.port == 0
        ):
            return None
    except ValueError:
        return None
    return None if "@" in parts.netloc else value


def _unsafe_char(char: str) -> bool:
    # Any whitespace, plus controls, bidi and other format marks, unassigned.
    return char == "\\" or char.isspace() or unicodedata.category(char).startswith("C")


def _timestamp(value, missing_reason: str) -> tuple[str | None, str | None]:
    if not value:
        return None, missing_reason
    try:
        return as_aware_utc(datetime.fromisoformat(str(value))).isoformat(), None
    except (ValueError, OverflowError):
        return None, "invalid_timestamp"


def _utc(value) -> str | None:
    return _timestamp(value, "missing")[0]

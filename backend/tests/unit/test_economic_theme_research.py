"""Research projection contract over published Economic Theme catalogs."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from app.services.economic_theme_metrics_service import (
    EconomicThemeMetricsService,
    MetricValue,
)
from app.services.economic_theme_read_service import ReaderSnapshotCoherenceError
from app.services.theme_research import RANKING_VIEWS, ThemeResearch


def _id():
    return str(uuid4())


def _theme(theme_id, name, **fields):
    return {
        "economic_theme_id": theme_id,
        "display_name": name,
        "definition": f"{name} definition.",
        "mechanism": f"{name} mechanism.",
        "lifecycle": "established",
        "aliases": [],
        "facets": [],
        "metrics": {},
        "direct_observation_count": 0,
        "derived_observation_count": 0,
        "deduplicated_source_family_count": 0,
        "signals": [],
        "constituents": [],
        "developments": [],
        "relationships": [],
        **fields,
    }


def _catalog(themes, *, redirects=(), raws=None, extra_ranked=None, generation=None):
    """A catalog plus the metric rows it was ranked from.

    ``raws`` maps view -> {theme_id: raw}; unlisted themes are unavailable
    with no selected support. ``extra_ranked`` adds ranked rows for themes the
    catalog does not list, as a population ranked before a merge would hold.
    """

    population = []
    for view, values in (raws or {}).items():
        values = {**values, **(extra_ranked or {}).get(view, {})}
        ranked = EconomicThemeMetricsService.rank(
            [MetricValue("available", float(raw)) for raw in values.values()]
        )
        for (theme_id, raw), value in zip(values.items(), ranked):
            population.append(
                SimpleNamespace(
                    economic_theme_id=UUID(theme_id),
                    ranking_view=view,
                    available=True,
                    raw_value=float(raw),
                    percentile=value.percentile,
                    components={"availability": "available"},
                )
            )
    for theme in themes:
        for view in RANKING_VIEWS:
            row = next(
                (
                    row
                    for row in population
                    if str(row.economic_theme_id) == theme["economic_theme_id"]
                    and row.ranking_view == view
                ),
                None,
            )
            if row is None:
                row = SimpleNamespace(
                    economic_theme_id=UUID(theme["economic_theme_id"]),
                    ranking_view=view,
                    available=False,
                    raw_value=None,
                    percentile=None,
                    components={
                        "availability": "unavailable",
                        "reason": "no_selected_support",
                    },
                )
                population.append(row)
            theme["metrics"].setdefault(
                view,
                {
                    "availability": "available" if row.available else "unavailable",
                    "raw_value": row.raw_value,
                    "percentile": row.percentile,
                    "components": dict(row.components),
                },
            )
    catalog = {
        "generation_id": _id(),
        "generation": generation
        or {
            "status": "published",
            "published_at": "2026-12-01T09:30:00-05:00",
            "authority_mode": "economic",
        },
        "taxonomy_version_id": _id(),
        "metrics_revision_id": _id(),
        "metrics_formula_version": "economic-theme-metrics-v1",
        "metrics_as_of": "2026-12-01T14:00:00+00:00",
        "relationships": [],
        "mappings": [],
        "redirects": list(redirects),
        "themes": themes,
    }
    return catalog, population


def _ranking(view_payload, theme_id, view):
    theme = next(
        row for row in view_payload["themes"] if row["economic_theme_id"] == theme_id
    )
    return theme["rankings"][view]


def test_ranks_share_ties_and_keep_a_zero_percentile():
    low, mid, high = _id(), _id(), _id()
    catalog, population = _catalog(
        [_theme(low, "Low"), _theme(mid, "Mid"), _theme(high, "High")],
        raws={"narrative_attention": {low: 1.0, mid: 2.0, high: 2.0}},
    )

    view = ThemeResearch(catalog, population).list_view()

    assert view["ranking_cohorts"]["narrative_attention"] == {
        "status": "known",
        "size": 3,
        "ineligible_reasons": {},
        "eligibility_unknown_count": 0,
        "reason": None,
    }
    assert _ranking(view, low, "narrative_attention") == {
        "eligible": True,
        "reason": None,
        "raw_value": 1.0,
        "percentile": 0.0,
        "rank": 3,
        "tied_count": 1,
        "rank_reason": None,
    }
    assert [
        (_ranking(view, theme_id, "narrative_attention")["rank"],
         _ranking(view, theme_id, "narrative_attention")["tied_count"])
        for theme_id in (mid, high)
    ] == [(1, 2), (1, 2)]


def test_singleton_cohort_ranks_first_and_ineligible_reasons_are_counted():
    only, other = _id(), _id()
    catalog, population = _catalog(
        [_theme(only, "Only"), _theme(other, "Other")],
        raws={"technical_attention": {only: 0.5}},
    )

    view = ThemeResearch(catalog, population).list_view()

    assert view["ranking_cohorts"]["technical_attention"] == {
        "status": "known",
        "size": 1,
        "ineligible_reasons": {"no_selected_support": 1},
        "eligibility_unknown_count": 0,
        "reason": None,
    }
    assert _ranking(view, only, "technical_attention")["percentile"] == 100.0
    assert _ranking(view, only, "technical_attention")["rank"] == 1
    assert _ranking(view, other, "technical_attention") == {
        "eligible": False,
        "reason": "no_selected_support",
        "raw_value": None,
        "percentile": None,
        "rank": None,
        "tied_count": None,
        "rank_reason": "not_eligible",
    }


def test_cohort_counts_ranked_themes_the_catalog_no_lists():
    shown, hidden = _id(), _id()
    catalog, population = _catalog(
        [_theme(shown, "Shown")],
        raws={"narrative_attention": {shown: 1.0}},
        extra_ranked={"narrative_attention": {hidden: 5.0}},
    )

    view = ThemeResearch(catalog, population).list_view()

    assert view["ranking_cohorts"]["narrative_attention"]["size"] == 2
    assert _ranking(view, shown, "narrative_attention")["rank"] == 2


def _set_impossible_percentile(catalog, rows):
    rows[0].percentile = 88.0
    catalog["themes"][0]["metrics"]["narrative_attention"]["percentile"] = 88.0


def _remove_ranked_row(catalog, rows):
    rows.pop(0)


def _change_catalog_value(catalog, rows):
    catalog["themes"][0]["metrics"]["narrative_attention"]["raw_value"] = 9.0


@pytest.mark.parametrize(
    "corrupt",
    [_set_impossible_percentile, _remove_ranked_row, _change_catalog_value],
    ids=["formula", "missing-rows", "catalog-mismatch"],
)
def test_unverifiable_population_is_unknown_not_guessed(corrupt):
    theme_id = _id()
    catalog, population = _catalog(
        [_theme(theme_id, "Memory")],
        raws={"narrative_attention": {theme_id: 3.0}},
    )
    population.sort(key=lambda row: row.ranking_view != "narrative_attention")
    corrupt(catalog, population)

    view = ThemeResearch(catalog, population).list_view()
    ranking = _ranking(view, theme_id, "narrative_attention")

    assert view["ranking_cohorts"]["narrative_attention"] == {
        "status": "unknown",
        "size": None,
        "ineligible_reasons": None,
        "eligibility_unknown_count": 0,
        "reason": "ranking_population_unverified",
    }
    assert ranking["eligible"] is True
    assert ranking["rank"] is None
    assert ranking["rank_reason"] == "ranking_population_unverified"
    # Another view's cohort is still verified on its own.
    assert view["ranking_cohorts"]["technical_attention"]["status"] == "known"


def test_absent_fields_stay_null_with_their_names_listed():
    theme_id, empty_id = _id(), _id()
    theme = _theme(theme_id, "Sparse")
    for field in (
        "direct_observation_count",
        "deduplicated_source_family_count",
        "constituents",
        "signals",
        "developments",
        "relationships",
    ):
        theme.pop(field)
    catalog, population = _catalog([theme, _theme(empty_id, "Empty")])
    del catalog["relationships"]
    del theme["metrics"]["emerging"]
    population = [
        row
        for row in population
        if not (row.ranking_view == "emerging" and str(row.economic_theme_id) == theme_id)
    ]
    research = ThemeResearch(catalog, population)

    summary, empty = research.list_view()["themes"]
    detail = research.detail_view(theme_id)["theme"]
    empty_detail = research.detail_view(empty_id)["theme"]

    assert summary["evidence"]["direct_observation_count"] is None
    assert summary["evidence"]["source_family_count"] is None
    assert summary["evidence"]["derived_observation_count"] == 0
    assert summary["evidence"]["signal_count"] is None
    assert summary["evidence"]["development_count"] is None
    assert summary["exposure"]["exposure_count"] is None
    assert summary["exposure"]["security_count_by_market"] is None
    assert summary["relationship_count"] is None
    assert summary["absent_fields"] == [
        "constituents",
        "deduplicated_source_family_count",
        "developments",
        "direct_observation_count",
        "relationships",
        "signals",
    ]
    # Absent is null; published-but-empty stays an empty list or zero.
    assert [detail[key] for key in ("signals", "exposures", "developments", "relationships")] == [
        None
    ] * 4
    assert [
        empty_detail[key] for key in ("signals", "exposures", "developments", "relationships")
    ] == [[]] * 4
    assert (empty["evidence"]["signal_count"], empty["relationship_count"]) == (0, 0)
    assert empty["exposure"]["security_count_by_market"] == {}


def test_absent_or_uncomputed_metrics_have_unknown_eligibility():
    absent, uncomputed, ranked = _id(), _id(), _id()
    catalog, population = _catalog(
        [_theme(absent, "Absent"), _theme(uncomputed, "Uncomputed"), _theme(ranked, "Ranked")],
        raws={"narrative_attention": {ranked: 1.0}},
    )
    del catalog["themes"][0]["metrics"]
    # The snapshot builder publishes this placeholder for a theme with no metric row.
    catalog["themes"][1]["metrics"]["narrative_attention"] = {
        "availability": "unavailable",
        "raw_value": None,
        "percentile": None,
        "components": {"reason": "not_computed"},
    }
    population = [
        row
        for row in population
        if str(row.economic_theme_id) == ranked or row.ranking_view != "narrative_attention"
    ]

    view = ThemeResearch(catalog, population).list_view()

    assert _ranking(view, absent, "narrative_attention") == {
        "eligible": None,
        "reason": "not_published",
        "raw_value": None,
        "percentile": None,
        "rank": None,
        "tied_count": None,
        "rank_reason": "eligibility_unknown",
    }
    assert _ranking(view, uncomputed, "narrative_attention")["eligible"] is None
    assert _ranking(view, uncomputed, "narrative_attention")["reason"] == "not_computed"
    assert view["ranking_cohorts"]["narrative_attention"] == {
        "status": "known",
        "size": 1,
        "ineligible_reasons": {},
        "eligibility_unknown_count": 2,
        "reason": None,
    }
    assert view["ranking_cohorts"]["technical_attention"]["eligibility_unknown_count"] == 1
    assert _ranking(view, ranked, "narrative_attention")["tied_count"] == 1


def test_citations_keep_only_http_links():
    theme_id = _id()
    citations = [
        {"source_id": "a", "quote": "ok", "url": "https://example.com/a?b=1"},
        {"source_id": "b", "quote": "<script>x</script>", "url": "http://example.com"},
        {"source_id": "c", "quote": "q", "url": "javascript:alert(1)"},
        {"source_id": "d", "quote": "q", "url": "java\tscript:alert(1)"},
        {"source_id": "e", "quote": "q", "url": "data:text/html,hi"},
        {"source_id": "f", "quote": "q", "url": "//evil.example/x"},
        {"source_id": "g", "quote": "q", "url": "https://user@evil.example"},
        {"source_id": "h", "quote": "q", "url": "https:\\\\evil.example"},
        {"source_id": "i", "quote": "q", "url": "http://[::1"},
        {"source_id": "l", "quote": "q", "url": "https://exa mple.com/"},
        {"source_id": "m", "quote": "q", "url": "https://example.com/‮gnp.exe"},
        {"source_id": "n", "quote": "q", "url": "https://example.com/​x"},
        {"source_id": "o", "quote": "q", "url": "https://example.com　/x"},
        {"source_id": "p", "quote": "q", "url": "https://example.com:bad/x"},
        {"source_id": "q", "quote": "q", "url": "https://example.com:99999/x"},
        {"source_id": "r", "quote": "q", "url": "https://example.com:0/x"},
        {"source_id": "s", "quote": "q", "url": "https://example.com:8443/x"},
        {"source_id": "j", "quote": "q", "url": None},
        {"source_id": "k", "quote": "q"},
        "not-a-citation",
    ]
    catalog, population = _catalog(
        [
            _theme(
                theme_id,
                "Cited",
                developments=[
                    {
                        "observation_id": 7,
                        "analysis_channel": "narrative",
                        "development_support": "absent",
                        "classification": "contradiction",
                        "facts": {"actor": "<b>Acme</b>", "event_time": None},
                        "citations": citations,
                    }
                ],
            )
        ]
    )

    detail = ThemeResearch(catalog, population).detail_view(theme_id)
    [development] = detail["theme"]["developments"]

    assert [(row["url"], row["url_reason"]) for row in development["citations"]] == [
        ("https://example.com/a?b=1", None),
        ("http://example.com", None),
        *[(None, "unsafe_url")] * 14,
        ("https://example.com:8443/x", None),
        (None, "url_unavailable"),
        (None, "url_unavailable"),
        (None, "malformed_citation"),
    ]
    # Text is data: passed through for the client to escape, never rewritten.
    assert development["citations"][1]["quote"] == "<script>x</script>"
    assert development["facts"] == {"actor": "<b>Acme</b>", "event_time": None}
    assert development["development_support"] == "absent"
    # The snapshot publishes no development date, so none is invented from facts.
    assert (development["published_at"], development["date_reason"]) == (None, "undated")
    assert detail["theme"]["evidence"]["development_support_counts"] == {
        "absent": 1
    }


def test_redirect_chain_resolves_detail_and_related_names():
    first, middle, target, retired, peer = (_id() for _ in range(5))
    catalog, population = _catalog(
        [
            _theme(
                target,
                "Memory",
                relationships=[
                    {
                        "id": "r1",
                        "source_theme_id": target,
                        "target_theme_id": peer,
                        "kind": "equivalent",
                        "direction": "both",
                        "discriminator": "",
                    },
                    {
                        "id": "r2",
                        "source_theme_id": peer,
                        "target_theme_id": target,
                        "kind": "equivalent",
                        "direction": "both",
                        "discriminator": "",
                    },
                    {
                        "id": "r3",
                        "source_theme_id": first,
                        "target_theme_id": target,
                        "kind": "specialization",
                        "direction": "narrower_to_broader",
                        "discriminator": "",
                    },
                    {
                        "id": "r4",
                        "source_theme_id": target,
                        "target_theme_id": retired,
                        "kind": "distinct",
                        "direction": None,
                        "discriminator": "x",
                    },
                ],
            ),
            _theme(peer, "Storage"),
        ],
        redirects=[
            {"source_theme_id": first, "target_theme_id": middle, "reason": "dup"},
            {"source_theme_id": middle, "target_theme_id": target, "reason": "dup"},
        ],
    )
    research = ThemeResearch(catalog, population)

    detail = research.detail_view(first)

    assert detail["requested_economic_theme_id"] == first
    assert detail["economic_theme_id"] == target
    assert detail["theme"]["display_name"] == "Memory"
    assert [
        (
            row["relationship_id"],
            row["role"],
            row["related_theme_id"],
            row["related_canonical_theme_id"],
            row["related_display_name"],
            row["related_status"],
        )
        for row in detail["theme"]["relationships"]
    ] == [
        ("r1", "source", peer, peer, "Storage", "live"),
        ("r2", "target", peer, peer, "Storage", "live"),
        # r3 joins a theme merged through a chain into Memory to Memory itself.
        ("r4", "source", retired, None, None, "unavailable"),
    ]
    assert [
        (row["relationship_id"], row["role"], row["related_canonical_theme_id"])
        for row in research.detail_view(peer)["theme"]["relationships"]
    ] == [("r1", "target", target), ("r2", "source", target)]
    assert research.list_view()["redirects"] == [
        {
            "source_theme_id": first,
            "target_theme_id": middle,
            "canonical_theme_id": target,
            "reason": "dup",
        },
        {
            "source_theme_id": middle,
            "target_theme_id": target,
            "canonical_theme_id": target,
            "reason": "dup",
        },
    ]
    assert research.detail_view(retired) is None
    assert research.detail_view(_id()) is None


def _relationship(row_id, source, target, kind="supplier"):
    return {
        "id": row_id,
        "source_theme_id": source,
        "target_theme_id": target,
        "kind": kind,
        "direction": "directed",
        "discriminator": "",
    }


@pytest.mark.parametrize("layout", ["catalog_and_theme", "theme_only"])
def test_merged_relationships_are_seen_once_from_both_live_ends(layout):
    merged, memory, storage = _id(), _id(), _id()
    to_storage = _relationship("r-md", merged, storage)
    to_memory = _relationship("r-ma", merged, memory, kind="specialization")
    # A merge leaves relationship rows on the merged ID. The builder lists each
    # row at catalog level and on every live theme that is a raw endpoint;
    # older snapshots carry only the per-theme lists.
    catalog, population = _catalog(
        [
            _theme(memory, "AI Memory", relationships=[to_memory]),
            _theme(storage, "Data Storage", relationships=[to_storage]),
        ],
        redirects=[{"source_theme_id": merged, "target_theme_id": memory, "reason": "dup"}],
    )
    if layout == "catalog_and_theme":
        catalog["relationships"] = [to_memory, to_storage]
    else:
        del catalog["relationships"]
    research = ThemeResearch(catalog, population)

    def related(theme_id):
        return [
            (
                row["relationship_id"],
                row["source_theme_id"],
                row["role"],
                row["related_canonical_theme_id"],
                row["related_display_name"],
                row["related_status"],
            )
            for row in research.detail_view(theme_id)["theme"]["relationships"]
        ]

    assert related(memory) == [("r-md", merged, "source", storage, "Data Storage", "live")]
    assert related(storage) == [("r-md", merged, "target", memory, "AI Memory", "merged")]
    assert related(merged) == related(memory)
    assert {
        row["economic_theme_id"]: row["relationship_count"]
        for row in research.list_view()["themes"]
    } == {memory: 1, storage: 1}


@pytest.mark.parametrize(
    "pairs",
    [
        [("a", "b"), ("b", "a")],
        [("a", "a")],
        [("x", "a"), ("a", "b"), ("b", "a")],
    ],
    ids=["two-cycle", "self", "tail-into-cycle"],
)
def test_redirect_cycle_is_a_coherence_error(pairs):
    ids = {}
    redirects = [
        {
            "source_theme_id": ids.setdefault(source, _id()),
            "target_theme_id": ids.setdefault(target, _id()),
            "reason": "x",
        }
        for source, target in pairs
    ]
    catalog, population = _catalog([_theme(_id(), "Live")], redirects=redirects)

    with pytest.raises(ReaderSnapshotCoherenceError):
        ThemeResearch(catalog, population)


def test_long_redirect_chains_resolve_to_their_live_end():
    live = _id()
    chain = [_id() for _ in range(2000)]
    catalog, population = _catalog(
        [_theme(live, "Live")],
        redirects=[
            {"source_theme_id": source, "target_theme_id": target, "reason": "dup"}
            for source, target in zip(chain, [*chain[1:], live])
        ][::-1],
    )
    research = ThemeResearch(catalog, population)

    assert {row["canonical_theme_id"] for row in research.list_view()["redirects"]} == {live}
    assert research.detail_view(chain[0])["economic_theme_id"] == live


def test_exposures_group_by_published_security_and_keep_symbols():
    theme_id = _id()

    def exposure(exposure_id, security_id, symbol, market, kind, strength):
        return {
            "exposure_id": exposure_id,
            "security_id": security_id,
            "canonical_symbol": symbol,
            "market": market,
            "exposure_kind": kind,
            "exposure_strength": strength,
            "payload": {"directness": "direct", "source_family_id": "family-1"},
        }

    catalog, population = _catalog(
        [
            _theme(
                theme_id,
                "Exposed",
                constituents=[
                    exposure("e1", 11, "MU", "US", "constituent", None),
                    exposure("e2", 12, "0700.HK", "HK", "supplier", 0.4),
                    exposure("e3", 11, "MU", "US", "supplier", 0.0),
                    exposure("e4", 13, None, None, "constituent", 0.9),
                    exposure("e5", 11, "MU", "US", "customer", 0.7),
                ],
            )
        ]
    )
    research = ThemeResearch(catalog, population)

    summary = research.list_view()["themes"][0]
    exposures = research.detail_view(theme_id)["theme"]["exposures"]

    assert summary["exposure"] == {
        "exposure_count": 5,
        "security_count": 3,
        "unresolved_exposure_count": 1,
        "markets": ["HK", "US"],
        "security_count_by_market": {"HK": 1, "US": 1},
        "exposure_kind_counts": {"constituent": 2, "supplier": 2, "customer": 1},
    }
    assert [
        (row["security_id"], row["canonical_symbol"], row["symbol_reason"])
        for row in exposures
    ] == [(11, "MU", None), (12, "0700.HK", None), (13, None, "symbol_unavailable")]
    assert [
        (row["exposure_id"], row["exposure_strength"], row["strength_reason"])
        for row in exposures[0]["exposures"]
    ] == [("e5", 0.7, None), ("e3", 0.0, None), ("e1", None, "not_rated")]
    assert exposures[0]["exposures"][0]["directness"] == "direct"


def test_signals_are_newest_first_in_utc_and_envelope_is_utc():
    theme_id = _id()

    def signal(signal_id, available_at):
        return {
            "signal_id": signal_id,
            "security_id": 11,
            "canonical_symbol": "MU",
            "market": "US",
            "signal_kind": "breakout",
            "available_at": available_at,
            "payload": {"effective_at": available_at, "normalized_payload": {}},
        }

    catalog, population = _catalog(
        [
            _theme(
                theme_id,
                "Signals",
                signals=[
                    signal("s1", "2026-11-30T10:00:00+00:00"),
                    signal("s2", "2026-12-01T05:00:00-05:00"),
                    signal("s3", "2026-11-30T23:00:00"),
                    signal("s0", None),
                    signal("sq", "Q3 2026"),
                ],
            ),
            _theme(_id(), "Quiet"),
        ],
        generation={"status": "published", "published_at": "not a date"},
    )
    catalog["metrics_as_of"] = "2026-12-01T14:00:00+00:00"
    research = ThemeResearch(catalog, population)

    listed = research.list_view()
    detail = research.detail_view(theme_id)

    # A malformed stored timestamp reads as null with a reason, never an error.
    assert listed["published_at"] is None
    assert listed["as_of"] == "2026-12-01T14:00:00+00:00"
    assert listed["themes"][0]["evidence"]["latest_signal_at"] == (
        "2026-12-01T10:00:00+00:00"
    )
    assert listed["themes"][1]["evidence"]["latest_signal_at"] is None
    assert listed["themes"][1]["evidence"]["signal_count"] == 0
    assert [
        (row["signal_id"], row["available_at"], row["available_at_reason"])
        for row in detail["theme"]["signals"]
    ] == [
        ("s2", "2026-12-01T10:00:00+00:00", None),
        ("s3", "2026-11-30T23:00:00+00:00", None),
        ("s1", "2026-11-30T10:00:00+00:00", None),
        ("sq", None, "invalid_timestamp"),
        ("s0", None, "missing"),
    ]


def test_source_family_counts_by_channel_come_from_metric_components():
    theme_id = _id()
    catalog, population = _catalog(
        [_theme(theme_id, "Families", deduplicated_source_family_count=3)],
        raws={"narrative_attention": {theme_id: 2.0}},
    )
    metrics = catalog["themes"][0]["metrics"]
    metrics["narrative_attention"]["components"].update(
        direct_source_family_ids=["f1", "f2"], window_days=14
    )
    del metrics["fundamental_attention"]

    evidence = ThemeResearch(catalog, population).list_view()["themes"][0]["evidence"]

    assert evidence["source_family_count"] == 3
    assert evidence["source_family_count_by_channel"] == {
        "technical": {"count": None, "window_days": None, "reason": "no_selected_support"},
        "fundamental": {"count": None, "window_days": None, "reason": "not_published"},
        "narrative": {"count": 2, "window_days": 14, "reason": None},
    }


def test_exposures_by_symbol_list_each_live_theme_once_by_rank():
    memory, grid, unranked = _id(), _id(), _id()

    def claim(exposure_id, symbol, kind, strength):
        return {
            "exposure_id": exposure_id,
            "security_id": symbol,
            "canonical_symbol": symbol,
            "market": "HK" if symbol.endswith(".HK") else "US",
            "exposure_kind": kind,
            "exposure_strength": strength,
            "payload": {},
        }

    catalog, population = _catalog(
        [
            _theme(
                memory,
                "AI Memory",
                constituents=[
                    claim("e1", "0700.HK", "supplier", 0.2),
                    claim("e2", "0700.HK", "customer", None),
                    claim("e3", "0700.HK", "supplier", 0.1),
                    claim("e4", "MU", "constituent", 0.9),
                ],
            ),
            _theme(grid, "Grid", constituents=[claim("e5", "0700.HK", "supplier", 0.0)]),
            # Sorts before "AI Memory" by name, so only rank puts it last.
            _theme(unranked, "Aardvark", constituents=[claim("e6", "MU", "customer", None)]),
            _theme(_id(), "Empty"),
        ],
        raws={"broad_confirmation": {grid: 5.0, memory: 1.0}},
    )

    lookup = ThemeResearch(catalog, population).exposures_by_symbol(
        ["0700.hk", "MU", "700.HK", "AAPL"]
    )

    def entry(theme_id, name, kinds, strength):
        return {
            "economic_theme_id": theme_id,
            "display_name": name,
            "lifecycle": "established",
            "exposure_kinds": kinds,
            "max_strength": strength,
        }

    assert lookup["exposures_by_symbol"] == {
        "0700.hk": [
            entry(grid, "Grid", ["supplier"], 0.0),
            entry(memory, "AI Memory", ["customer", "supplier"], 0.2),
        ],
        "MU": [
            entry(memory, "AI Memory", ["constituent"], 0.9),
            entry(unranked, "Aardvark", ["customer"], None),
        ],
        # The published spelling keeps its leading zero.
        "700.HK": [],
        "AAPL": [],
    }
    assert lookup["generation_id"] == catalog["generation_id"]
    assert lookup["authority_mode"] == "economic"
    assert lookup["published_at"] == "2026-12-01T14:30:00+00:00"

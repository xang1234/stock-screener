"""Precompute the static home dashboard's scan sections for ``home.json``.

Mirrors ``StaticHomePage.jsx`` (``filterStaticScanRows`` / ``sortStaticScanRows``
in ``frontend/src/static/scanClient.js``) so the home page renders its scan
sections without downloading the scan chunks or the chart index.
"""

from __future__ import annotations

from collections import ChainMap
from collections.abc import Iterable, Mapping
from functools import cmp_to_key
from typing import Any

from app.domain.scanning.filter_expression_evaluator import evaluate_expression
from app.domain.scanning.legacy_filter_expression import legacy_filters_to_expression
from app.domain.scanning.opportunity_state.model import ACTION_STATES

DASHBOARD_TOP_N = 20
# frontend/src/features/scan/components/filterPanel/constants.js MARKET_CAP_OPTIONS
MARKET_CAP_THRESHOLDS = (
    100_000_000,
    200_000_000,
    500_000_000,
    1_000_000_000,
    2_000_000_000,
    5_000_000_000,
    10_000_000_000,
)
LEADERS_SCREEN_ID = "leaders_in_leading_groups"
CORRECTION_SURVIVORS_SCREEN_ID = "correction_survivors"

_SCORE_SORT_FIELDS = frozenset({"composite_score", "resilience_score"})
_RATING_SORT_ORDER = {
    "Strong Buy": 5,
    "Buy": 4,
    "Watch": 3,
    "Pass": 2,
    "Error": 1,
    "Insufficient Data": 0,
}


def _compare_values(left: Any, right: Any) -> int:
    if left is None and right is None:
        return 0
    if left is None:
        return 1
    if right is None:
        return -1
    if isinstance(left, str) or isinstance(right, str):
        # ponytail: code-point order, not JS localeCompare; differs only for
        # punctuation in exact-score ties.
        left, right = str(left), str(right)
    return (left > right) - (left < right)


def _sort_value(row: Mapping[str, Any], sort_by: str) -> Any:
    if sort_by == "rating":
        return _RATING_SORT_ORDER.get(row.get("rating"), 0)
    return row.get(sort_by)


def _core_tier(row: Mapping[str, Any]) -> int:
    return int(row.get("minervini_score") is None and row.get("canslim_score") is None)


def sort_static_scan_rows(
    rows: Iterable[Mapping[str, Any]],
    sort_by: str,
    sort_order: str = "desc",
) -> list[Mapping[str, Any]]:
    """Port of ``sortStaticScanRows`` in ``frontend/src/static/scanClient.js``."""

    direction = 1 if sort_order == "asc" else -1
    core_scored_first = sort_by == "composite_score" and sort_order == "desc"

    def compare(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
        if core_scored_first and (tier := _core_tier(left) - _core_tier(right)):
            return tier
        left_value = _sort_value(left, sort_by)
        right_value = _sort_value(right, sort_by)
        if sort_by in _SCORE_SORT_FIELDS:
            if left_value is None and right_value is None:
                return _compare_values(left.get("symbol"), right.get("symbol"))
            if left_value is None:
                return 1
            if right_value is None:
                return -1
        comparison = _compare_values(left_value, right_value)
        if comparison:
            return comparison * direction
        return _compare_values(left.get("symbol"), right.get("symbol"))

    return sorted(rows, key=cmp_to_key(compare))


def _filter_view(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve ``market_cap_usd`` like the frontend evaluator's ``rowValue``."""

    if row.get("market_cap_usd") is not None:
        return row
    currency = str(row.get("currency") or "").upper()
    native_is_usd = currency == "USD" or row.get("market") == "US"
    return ChainMap(
        {"market_cap_usd": row.get("market_cap") if native_is_usd else None}, row
    )


def _screen_rows(
    rows: list[Mapping[str, Any]],
    filters: Mapping[str, Any],
    sort_by: str,
    sort_order: str,
) -> list[Mapping[str, Any]]:
    expression = legacy_filters_to_expression(filters)
    matching = [row for row in rows if evaluate_expression(_filter_view(row), expression)]
    return sort_static_scan_rows(matching, sort_by, sort_order)


def _symbols(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    return [row["symbol"] for row in rows][:DASHBOARD_TOP_N]


def _find_screen(scan_manifest: Mapping[str, Any], screen_id: str) -> Mapping | None:
    return next(
        (
            screen
            for screen in scan_manifest.get("preset_screens") or []
            if screen.get("id") == screen_id
        ),
        None,
    )


def _screen_matches(
    rows: list[Mapping[str, Any]], screen: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    return _screen_rows(
        rows,
        screen.get("filters") or {},
        screen.get("sort_by") or "composite_score",
        screen.get("sort_order") or "desc",
    )


def build_dashboard_sections(
    *,
    serialized_rows: Iterable[Mapping[str, Any]],
    scan_manifest: Mapping[str, Any],
    chart_entries: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    rows = [row for row in serialized_rows if row.get("symbol")]
    default_filters = dict(scan_manifest.get("default_filters") or {})

    default_ranked = _screen_rows(rows, default_filters, "composite_score", "desc")
    by_market_cap_min = {}
    for threshold in MARKET_CAP_THRESHOLDS:
        expression = legacy_filters_to_expression(
            {**default_filters, "marketCapUsd": {"min": threshold, "max": None}}
        )
        # Filtering the ranked list keeps its (total) order.
        by_market_cap_min[str(threshold)] = _symbols(
            row
            for row in default_ranked
            if evaluate_expression(_filter_view(row), expression)
        )

    leaders_screen = _find_screen(scan_manifest, LEADERS_SCREEN_ID)
    leaders = {
        "min_volume": (leaders_screen or {}).get("filters", {}).get("minVolume"),
        "symbols": _symbols(_screen_matches(rows, leaders_screen))
        if leaders_screen
        else [],
    }

    correction_survivors = None
    if (scan_manifest.get("features") or {}).get("opportunity_state") is True:
        survivors_screen = _find_screen(scan_manifest, CORRECTION_SURVIVORS_SCREEN_ID)
        survivors = _screen_matches(rows, survivors_screen) if survivors_screen else []
        counts = {state.value: 0 for state in ACTION_STATES}
        for row in survivors:
            if row.get("action_state") in counts:
                counts[row["action_state"]] += 1
        correction_survivors = {
            "complete": survivors_screen is not None,
            "count": len(survivors),
            "counts_by_action_state": counts,
            "symbols": _symbols(survivors),
        }

    referenced = {
        *_symbols(default_ranked),
        *(symbol for bucket in by_market_cap_min.values() for symbol in bucket),
        *leaders["symbols"],
        *(correction_survivors or {}).get("symbols", []),
    }
    rows_by_symbol = {
        row["symbol"]: dict(row) for row in rows if row["symbol"] in referenced
    }
    return {
        "default_filters": default_filters,
        "top_candidates": {
            "default": _symbols(default_ranked),
            "by_market_cap_min": by_market_cap_min,
        },
        "leaders": leaders,
        "correction_survivors": correction_survivors,
        "rows_by_symbol": rows_by_symbol,
        "chart_entries": [
            dict(entry)
            for entry in chart_entries
            if entry.get("symbol") in rows_by_symbol
        ],
    }

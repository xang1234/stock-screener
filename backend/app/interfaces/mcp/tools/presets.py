"""Saved filter presets, strategy profiles and explicit filters, layered into one
candidate filter expression.
"""

from __future__ import annotations

import json
from datetime import date
from types import MappingProxyType
from typing import Any, Mapping

from app.contracts.filter_expression import FilterExpressionFieldPolicy, FilterExpressionPayload
from app.domain.common.query import FilterSpec, RangeFilter, SortOrder, SortSpec
from app.domain.scanning.filter_capabilities import LEGACY_RANGE_FILTER_FIELDS, SORT_FIELDS
from app.domain.scanning.filter_expression_model import (
    FilterCondition,
    FilterExpression,
    FilterGroup,
    MatchOperator,
    filter_spec_to_expression,
)
from app.domain.scanning.legacy_filter_expression import legacy_filters_to_expression
from app.models.filter_preset import FilterPreset
from app.schemas.strategy_profile import StrategyProfileDetail

from ..models import CandidateFilters
from .envelope import InvalidToolArguments, ToolSourceUnavailable


# find_candidates filter -> (strategy-profile custom_filters key, scan field).
# A profile contributes these four minimums; its other scan defaults (price,
# volume, market cap, MA alignment) configure scans, not candidate searches.
PROFILE_THRESHOLDS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "min_score": ("min_score", "composite_score"),
        "min_rs_rating": ("rs_rating_min", "rs_rating"),
        "min_eps_growth_qq": ("eps_growth_min", "eps_growth_qq"),
        "min_sales_growth_qq": ("sales_growth_min", "sales_growth_qq"),
    }
)


def profile_summary(profile: StrategyProfileDetail) -> dict[str, Any]:
    """One strategy profile and the find_candidates minimums it applies."""
    custom_filters = profile.scan_defaults.criteria.get("custom_filters") or {}
    return {
        "profile": profile.profile,
        "label": profile.label,
        "description": profile.description,
        "filter_defaults": {
            name: custom_filters.get(key) for name, (key, _field) in PROFILE_THRESHOLDS.items()
        },
    }


# Equivalent fields across legacy preset conditions and CandidateFilters so
# explicit filters replace the preset's matching rule instead of ANDing both.
_FIELD_OVERRIDE_ALIAS: Mapping[str, str] = MappingProxyType(
    {
        "listing_search": "symbol",
        "listing_aware_volume": "volume",
    }
)


def _read_preset(raw: Any, today: date | None = None) -> tuple[dict[str, Any], FilterExpression]:
    """A stored preset's filters and their canonical expression.

    Supports both v2 grouped expression payloads (``schema_version: 2`` saved by
    the scan page) and legacy flat filter dicts (seeded and pre-v2 presets).
    Raises ValueError or TypeError when the stored row cannot be read.
    """
    filters = json.loads(raw)
    if not isinstance(filters, dict):
        raise TypeError("stored preset filters are not a JSON object")
    if "schema_version" in filters:
        schema_version = filters.get("schema_version")
        if schema_version != 2:
            raise ValueError(f"unsupported preset schema_version: {schema_version!r}")
        raw_expression = filters.get("expression")
        if not isinstance(raw_expression, Mapping):
            raise TypeError("v2 preset is missing an expression object")
        payload = FilterExpressionPayload.model_validate(raw_expression)
        return filters, payload.to_domain_expression(FilterExpressionFieldPolicy.API)
    for key in LEGACY_RANGE_FILTER_FIELDS:
        value = filters.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"legacy range filter {key!r} must be a JSON object")
    return filters, legacy_filters_to_expression(filters, today=today)


def _active_filters(filters: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize active preset filters concisely for list_presets."""
    if filters.get("schema_version") == 2 and isinstance(filters.get("expression"), Mapping):
        expr = filters["expression"]
        summary: dict[str, Any] = {"schema_version": 2}
        required = expr.get("required")
        if isinstance(required, Mapping) and required.get("conditions"):
            summary["required_conditions"] = list(required["conditions"])
        groups = [g for g in (expr.get("groups") or []) if isinstance(g, Mapping) and g.get("enabled", True)]
        if groups:
            summary["group_join"] = expr.get("group_join", "any")
            summary["groups"] = groups
        return summary

    active: dict[str, Any] = {}
    for key, value in filters.items():
        if isinstance(value, Mapping):
            if "values" in value:  # an include/exclude selector
                if value.get("values"):
                    active[key] = dict(value)
                continue
            value = {bound: limit for bound, limit in value.items() if limit is not None}
        if value is not None and value != "" and value != [] and value != {}:
            active[key] = value
    return active


def preset_record(row: FilterPreset) -> dict[str, Any]:
    """A preset with only the filters it sets; an unreadable row is flagged, not fatal."""
    try:
        filters, _expression = _read_preset(row.filters)
        active, invalid = _active_filters(filters), False
    except (TypeError, ValueError):
        active, invalid = {}, True
    return {
        "id": row.id,
        "name": row.name,
        "description": row.description,
        "sort_by": row.sort_by,
        "sort_order": row.sort_order,
        "position": row.position,
        "active_filters": active,
        "filters_invalid": invalid,
    }


def preset_sort_spec(preset: FilterPreset) -> SortSpec | None:
    """The preset's stored sort, or None when it names no sortable field."""
    order = str(preset.sort_order or "").strip().lower()
    if preset.sort_by in SORT_FIELDS and order in ("asc", "desc"):
        return SortSpec(field=preset.sort_by, order=SortOrder(order))
    return None


def candidate_expression(
    filters: CandidateFilters,
    preset: FilterPreset | None,
    profile: StrategyProfileDetail | None,
    *,
    today: date,
) -> FilterExpression:
    """Layer preset, profile and explicit filters into one canonical expression.

    Precedence runs explicit filters > profile minimums > preset filters. A
    layer that sets a field replaces every condition earlier layers put on that
    field, so an explicit max_price drops the preset's whole price range.
    """
    preset_conditions: tuple[FilterCondition, ...] = ()
    preset_groups: tuple[FilterGroup, ...] = ()
    preset_group_join = MatchOperator.ANY
    if preset is not None:
        try:
            _filters, preset_expression = _read_preset(preset.filters, today=today)
        except (TypeError, ValueError) as exc:
            raise ToolSourceUnavailable(
                "invalid_stored_data",
                f"Filter preset {preset.name!r} has stored filters this server cannot read.",
            ) from exc
        preset_conditions = preset_expression.required_conditions
        preset_groups = preset_expression.groups
        preset_group_join = preset_expression.group_join
    profile_conditions = (
        tuple(
            RangeFilter(PROFILE_THRESHOLDS[name][1], minimum, None)
            for name, minimum in profile_summary(profile)["filter_defaults"].items()
            if minimum is not None
        )
        if profile is not None
        else ()
    )
    try:
        explicit_conditions = filter_spec_to_expression(_build_filter_spec(filters)).required_conditions
    except ValueError as exc:
        raise InvalidToolArguments(str(exc)) from exc

    conditions: tuple[FilterCondition, ...] = ()
    for layer in (preset_conditions, profile_conditions, explicit_conditions):
        owned = {_FIELD_OVERRIDE_ALIAS.get(condition.field, condition.field) for condition in layer}
        conditions = (
            *(c for c in conditions if _FIELD_OVERRIDE_ALIAS.get(c.field, c.field) not in owned),
            *layer,
        )
    try:
        return FilterExpression(
            required_conditions=conditions,
            group_join=preset_group_join,
            groups=preset_groups,
        )
    except ValueError as exc:
        raise InvalidToolArguments(str(exc)) from exc


def _build_filter_spec(filters: CandidateFilters) -> FilterSpec:
    spec = FilterSpec()
    spec.add_range("composite_score", min_value=filters.min_score)
    spec.add_range("rs_rating", min_value=filters.min_rs_rating)
    spec.add_range("eps_growth_qq", min_value=filters.min_eps_growth_qq)
    spec.add_range("sales_growth_qq", min_value=filters.min_sales_growth_qq)
    spec.add_range("market_cap", min_value=filters.min_market_cap, max_value=filters.max_market_cap)
    spec.add_range("price", min_value=filters.min_price, max_value=filters.max_price)
    spec.add_range("volume", min_value=filters.min_volume)
    if filters.stage is not None:
        spec.add_range("stage", min_value=filters.stage, max_value=filters.stage)
    ratings = _rating_values(filters.rating)
    if ratings:
        spec.add_categorical("rating", ratings)
    if filters.sector:
        spec.add_text_search("gics_sector", filters.sector)
    if filters.industry_group:
        spec.add_text_search("ibd_industry_group", filters.industry_group)
    if filters.text_query:
        spec.add_text_search("symbol", filters.text_query)
    return spec


def _rating_values(rating: str | list[str] | None) -> tuple[str, ...]:
    if rating is None:
        return ()
    if isinstance(rating, str):
        return (rating,)
    return tuple(rating)

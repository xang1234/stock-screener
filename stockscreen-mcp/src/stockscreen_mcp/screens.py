"""Screen evaluation, ported from frontend/src/features/scan/filterExpressionEvaluator.js.

Kept line-for-line equivalent so a preset matches exactly the rows the static
site shows for it.
"""

from __future__ import annotations

import functools
import math
import re
from decimal import Decimal
from typing import Any

# frontend/src/features/scan/scanFilterFields.js: OPPORTUNITY_STATE_FIELDS
OPPORTUNITY_STATE_FIELDS = frozenset({"correction_survivor", "resilience_score", "action_state"})


def _first_present(row: dict[str, Any], field: str, fallback: str) -> Any:
    value = row.get(field)
    return row.get(fallback) if value is None else value


def row_value(row: dict[str, Any], field: str) -> Any:
    if field == "price":
        return _first_present(row, "price", "current_price")
    if field == "listing_search":
        return f"{row.get('symbol') or ''} {row.get('company_name') or ''}".strip()
    if field == "listing_aware_volume":
        return math.inf if row.get("scan_mode") == "listing_only" else row.get("volume")
    if field == "price_change_1d":
        return _first_present(row, "price_change_1d", "pct_day")
    if field == "perf_week":
        return _first_present(row, "perf_week", "pct_week")
    if field == "perf_month":
        return _first_present(row, "perf_month", "pct_month")
    if field == "market_cap_usd":
        if row.get("market_cap_usd") is not None:
            return row["market_cap_usd"]
        usd = str(row.get("currency") or "").upper() == "USD" or row.get("market") == "US"
        return row.get("market_cap") if usd else None
    return row.get(field)


def _float(value: int | float) -> float:
    """float() that, like JS, turns an int past the double range into +/-Infinity instead of raising."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _js_string(value: Any) -> str:
    """JS String() of a JSON value: 1.0 is "1", a list joins its items with commas (null items empty)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join("" if item is None else _js_string(item) for item in value)
    if isinstance(value, dict):
        return "[object Object]"
    if not isinstance(value, (int, float)):
        return str(value)
    number = _float(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    if number == 0:
        return "0"
    # Number::toString: repr has the shortest round-trip digits, JS lays them out by exponent.
    sign, digit_tuple, exponent = Decimal(repr(number)).normalize().as_tuple()
    digits = "".join(map(str, digit_tuple))
    k, n = len(digits), exponent + len(digits)
    if k <= n <= 21:
        text = digits + "0" * (n - k)
    elif 0 < n <= 21:
        text = f"{digits[:n]}.{digits[n:]}"
    elif -6 < n <= 0:
        text = "0." + "0" * -n + digits
    else:
        text = digits[0] + (f".{digits[1:]}" if k > 1 else "") + f"e{n - 1:+d}"
    return "-" * sign + text


def _js_primitive(value: Any) -> Any:
    """ToPrimitive: lists and objects become their String() text, other JSON values already are primitive."""
    return _js_string(value) if isinstance(value, (list, dict)) else value


# StringToNumber: signed decimals and Infinity, or unsigned 0x/0o/0b integers. No "inf", no "1_000".
_JS_NUMERIC = re.compile(
    r"[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)|0[xX][0-9a-fA-F]+|0[oO][0-7]+|0[bB][01]+"
)


# StrWhiteSpaceChar: str.strip() would keep the BOM and drop \x1c-\x1f and \x85, which JS keeps.
_JS_WHITESPACE = "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"


def _js_number(value: Any) -> float:
    """JS Number(): booleans are 0/1, "" is 0, lists go through their text. None is NaN, like undefined."""
    value = _js_primitive(value)
    if isinstance(value, (bool, int, float)):
        return _float(value)
    if not isinstance(value, str):
        return math.nan
    text = value.strip(_JS_WHITESPACE)
    if not text:
        return 0.0
    if not _JS_NUMERIC.fullmatch(text):
        return math.nan
    return _float(int(text, 0)) if text[1:2] in ("x", "X", "o", "O", "b", "B") else float(text)


def _less(a: Any, b: Any) -> bool:
    """JS `a < b`: lists become text first, two strings compare as text, else numbers (NaN is never less)."""
    a, b = _js_primitive(a), _js_primitive(b)
    if isinstance(a, str) and isinstance(b, str):
        return a < b
    return _js_number(a) < _js_number(b)


def _js_equal(a: Any, b: Any) -> bool:
    """JS `===` / includes(): true is not 1, 1 is 1.0, and two parsed lists or objects are never the same."""
    if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _range(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    value = row_value(row, condition["field"])
    if value is None:
        return False
    if condition.get("min") is not None and _less(value, condition["min"]):
        return False
    if condition.get("max") is not None and _less(condition["max"], value):
        return False
    return True


def _categorical(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    value = row_value(row, condition["field"])
    included = value is not None and any(_js_equal(value, v) for v in condition.get("values", []))
    if condition.get("mode") == "exclude":
        return value is None or not included
    return included


def _boolean(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    value = row_value(row, condition["field"])
    return isinstance(value, bool) and _js_equal(value, condition.get("value"))


def _text(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    value = row_value(row, condition["field"])
    return value is not None and str(condition.get("pattern", "")).lower() in _js_string(value).lower()


_EVALUATORS = {"range": _range, "categorical": _categorical, "boolean": _boolean, "text": _text}


def evaluate_condition(row: dict[str, Any], condition: dict[str, Any]) -> bool:
    evaluator = _EVALUATORS.get(condition.get("kind"))
    return bool(evaluator and evaluator(row, condition))


def evaluate_group(row: dict[str, Any], group: dict[str, Any]) -> bool:
    if group.get("enabled") is False:
        return False
    matches = [evaluate_condition(row, c) for c in group.get("conditions") or []]
    return any(matches) if group.get("match") == "any" else all(matches)


def evaluate_expression(row: dict[str, Any], expression: dict[str, Any]) -> bool:
    if not evaluate_group(row, expression["required"]):
        return False
    groups = [g for g in expression.get("groups") or [] if g.get("enabled") is not False]
    if not groups:
        return True
    matches = [evaluate_group(row, g) for g in groups]
    return all(matches) if expression.get("group_join") == "all" else any(matches)


_NEEDS = {
    "range": lambda c: {bound: c[bound] for bound in ("min", "max") if c.get(bound) is not None},
    "categorical": lambda c: {"not_in" if c.get("mode") == "exclude" else "in": c.get("values", [])},
    "boolean": lambda c: {"is": c.get("value")},
    "text": lambda c: {"contains": c.get("pattern", "")},
}


def explain_condition(row: dict[str, Any], condition: dict[str, Any]) -> dict[str, Any]:
    kind = condition.get("kind")
    value = row_value(row, condition["field"])
    if isinstance(value, float) and not math.isfinite(value):
        value = None  # inf/NaN (e.g. listing_aware_volume) are not valid JSON
    passes = evaluate_condition(row, condition)
    explanation = {
        "field": condition["field"],
        "value": value,
        "needs": _NEEDS[kind](condition) if kind in _NEEDS else {},
        "passes": passes,
    }
    number = _js_number(value)
    if kind == "range" and not passes and math.isfinite(number):
        low, high = _js_number(condition.get("min")), _js_number(condition.get("max"))
        gap = low - number if number < low else number - high
        if gap > 0 and math.isfinite(gap):
            explanation["short_by"] = float(f"{gap:.12g}")
    return explanation


def explain_expression(row: dict[str, Any], expression: dict[str, Any]) -> dict[str, Any]:
    required = expression["required"]
    conditions = required.get("conditions") or []
    required_ok = evaluate_group(row, required)
    failed = []
    if not required_ok:
        for condition in conditions:
            explanation = explain_condition(row, condition)
            if not explanation.pop("passes"):
                failed.append(explanation)
    passes = evaluate_expression(row, expression)
    disabled = required.get("enabled") is False
    groups_ok = evaluate_expression(row, {**expression, "required": {}})  # an empty required group always passes
    result = {
        "passes": passes,
        "failed": failed,
        "near_miss": not passes and groups_ok and not disabled and len(conditions) >= 2 and len(failed) == 1,
    }
    if disabled:
        result["note"] = "required rule group is disabled"
    elif not groups_ok:
        result["note"] = "fails an optional rule group"
    return result


def expression_fields(expression: dict[str, Any]) -> list[str]:
    """Every field the rules name, disabled groups included, as opportunityCapabilityPolicy.js counts them."""
    groups = [expression["required"], *(expression.get("groups") or [])]
    return [c["field"] for g in groups for c in g.get("conditions") or []]


def evaluated_fields(expression: dict[str, Any]) -> list[str]:
    """The fields evaluate_expression reads, which skips disabled groups."""
    groups = [expression["required"], *(expression.get("groups") or [])]
    return [c["field"] for g in groups if g.get("enabled") is not False for c in g.get("conditions") or []]


def preset_requires_opportunity_state(preset: dict[str, Any]) -> bool:
    """opportunityCapabilityPolicy.js: hidden where the market lacks opportunity_state."""
    fields = {*expression_fields(preset["filter_expression"]), preset.get("sort_by")}
    return bool(fields & OPPORTUNITY_STATE_FIELDS)


def filters_to_conditions(filters: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool-facing {field, min, max, equals, in, contains} filters as frontend expression conditions."""
    conditions = []
    for f in filters:
        equals = f.get("equals")
        if f.get("in") is not None:
            conditions.append({"field": f["field"], "kind": "categorical", "values": list(f["in"]), "mode": "include"})
        elif f.get("contains") is not None:
            conditions.append({"field": f["field"], "kind": "text", "pattern": f["contains"]})
        elif isinstance(equals, bool):
            conditions.append({"field": f["field"], "kind": "boolean", "value": equals})
        elif isinstance(equals, str):
            conditions.append({"field": f["field"], "kind": "categorical", "values": [equals], "mode": "include"})
        elif equals is not None:
            conditions.append({"field": f["field"], "kind": "range", "min": equals, "max": equals})
        else:
            conditions.append({"field": f["field"], "kind": "range", "min": f.get("min"), "max": f.get("max")})
    return conditions


# frontend/src/static/scanClient.js: SCORE_SORT_FIELDS keep nulls last in both directions,
# and getSortValue ranks rating labels instead of comparing them as text.
SCORE_SORT_FIELDS = frozenset({"composite_score", "resilience_score"})
RATING_SORT_ORDER = {"Strong Buy": 5, "Buy": 4, "Watch": 3, "Pass": 2, "Error": 1, "Insufficient Data": 0}


def _sort_value(row: dict[str, Any], field: str) -> Any:
    if field == "rating":
        return RATING_SORT_ORDER.get(row.get("rating"), 0)
    return row.get(field)


def _compare_values(left: Any, right: Any) -> int:
    """scanClient.js compareValues: nulls last (before the direction is applied)."""
    if left is None and right is None:
        return 0
    if left is None:
        return 1
    if right is None:
        return -1
    if isinstance(left, str) or isinstance(right, str):
        # ponytail: approximates localeCompare's collation (case-insensitive first) without ICU.
        lkey, rkey = (str(left).casefold(), str(left)), (str(right).casefold(), str(right))
        return (lkey > rkey) - (lkey < rkey)
    diff = _js_number(left) - _js_number(right)
    return 0 if math.isnan(diff) else (diff > 0) - (diff < 0)


def sort_rows(
    rows: list[dict[str, Any]], field: str, *, descending: bool, site_order: bool = True
) -> list[dict[str, Any]]:
    """Sort like the site's sortStaticScanRows: ties by symbol, ascending in both directions.

    With site_order (presets, default order) nulls follow the site: last for score fields,
    first when descending otherwise. A caller-chosen sort keeps rows without the field last.
    """
    direction = -1 if descending else 1
    nulls_last = field in SCORE_SORT_FIELDS or not site_order

    def compare(left: dict[str, Any], right: dict[str, Any]) -> int:
        left_value, right_value = _sort_value(left, field), _sort_value(right, field)
        if nulls_last:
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

    return sorted(rows, key=functools.cmp_to_key(compare))


def _search_tier(entry: dict[str, Any], query: str) -> int | None:
    """0 exact ticker, 1 ticker prefix, 2 name prefix or word prefix, 3 substring, None no match."""
    symbol = str(entry.get("symbol") or "").upper()
    name = str(entry.get("company_name") or "").casefold()
    wanted, folded = query.upper(), query.casefold()
    base = symbol.partition(".")[0]
    # HK codes drop leading zeros in common use: 700 is 0700.HK.
    same_number = base.isdigit() and wanted.isdigit() and base.lstrip("0") == wanted.lstrip("0")
    if wanted in (symbol, base) or same_number:
        return 0
    if symbol.startswith(wanted):
        return 1
    if re.search(r"(?:^|\W)" + re.escape(folded), name):
        return 2
    if wanted in symbol or folded in name:
        return 3
    return None


def search_rows(entries: list[dict[str, Any]], query: str, *, rank_by_rs: bool = True) -> list[dict[str, Any]]:
    """Entries whose symbol or company_name match query, best first: by tier, then optionally
    rs_rating, then market_cap_usd descending with nulls last, then symbol and market."""
    query = query.strip()
    if not query:
        return []
    ranked = []
    for entry in entries:
        tier = _search_tier(entry, query)
        if tier is None:
            continue
        rs, cap = entry.get("rs_rating"), entry.get("market_cap_usd")
        rs_key = (rs is None, -(rs or 0)) if rank_by_rs else ()
        key = (tier, *rs_key, cap is None, -(cap or 0), str(entry.get("symbol") or ""), str(entry.get("market") or ""))
        ranked.append((key, entry))
    ranked.sort(key=lambda pair: pair[0])
    return [entry for _, entry in ranked]

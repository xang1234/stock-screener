"""MCP resources and prompts served next to the Market Copilot tools."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_args

from pydantic import BaseModel, Field, ValidationError

from app.domain.feature_store.models import RATING_TO_INT
from app.domain.scanning.filter_capabilities import (
    FIELD_CAPABILITIES,
    SCAN_FIELD_CAPABILITIES,
)
from app.services.strategy_profile_service import StrategyProfileService

from .models import (
    CandidateSortField,
    EarningsLookupArgs,
    MarketCode,
    ProfileCode,
    SetupSortField,
    Symbol,
    ToolEnvelope,
)
from .tools.presets import PROFILE_THRESHOLDS, profile_summary
from .tools.projection import CANDIDATE_FIELDS

GUIDE = """\
# StockScreenClaude Market Copilot

This server reads the live StockScreenClaude database: published feature runs, watchlists, themes,
breadth and task history. Every tool answers with the same envelope (`summary`, `facts`,
`citations`, `freshness`, `next_actions`). Build answers from those fields and cite the run ids.

## Tool groups

- Market: `market_overview`, `compare_feature_runs`, `daily_digest`, `breadth_snapshot`,
  `group_rankings`, `theme_state`, `task_status`.
- Screening: `list_presets`, then `find_candidates`; `find_setups` for Setup Engine pivots,
  patterns and readiness.
- One stock: `search_stocks` to find a ticker, then `stock_lookup`, `stock_snapshot`,
  `explain_symbol`, `earnings_lookup`, `rs_line_summary`.
- Options: `options_analytics`.
- Watchlists: `list_watchlists`, `watchlist_snapshot`, `watchlist_add`.
- Freshness: `market_calendar_status`.

## Runs are per market

Each market (US, HK, JP, DE and others) publishes its own feature run. Stock and watchlist tools
rate each symbol in its own market's run. `market_overview`, `compare_feature_runs`,
`find_candidates` and `find_setups` take an optional `market`. Without one they read the US run;
an install that has never published a US run uses the newest run of any market. With one, none of
them reads another market's run: when that market has no valid publication, `find_candidates` and
`find_setups` fail closed with `market_run_unavailable`, while `market_overview` and
`compare_feature_runs` return an answer with no run. `group_rankings` takes a
`market` (default US) and ranks that market's industry groups only. `search_stocks` searches every
market unless given one.

RS ratings are percentiles within one market's universe: an RS of 90 in HK and an RS of 90 in the
US rank against different stocks. Compare RS, scores and ranks only within one market.

## US-only data

`breadth_snapshot`, the breadth inside `market_overview` and `stock_snapshot`, and
`options_analytics` cover the US market only. They say nothing about another market.

## Cached prices

`rs_line_summary` reads only cached prices, never a live provider. `available: false` means the
cache lacks the symbol's or its benchmark's history for the period; say so instead of guessing.

## Freshness

Call `market_calendar_status` and compare the run's `as_of_date` with `last_completed_trading_day`.
Runs publish after the close, so while a session is open the newest possible run belongs to the
previous session. Judge freshness against `last_completed_trading_day`, never `market_date`.

## Earnings

`earnings_lookup`, or `stock_snapshot` with `include_earnings`, reports the stored observation. A
`freshness_status` other than `ok`, or `available: false`, means there is no usable evidence: say
so instead of giving a date. `date_confirmation` is always `unknown`, so never call a date
confirmed.

## Screening with presets and profiles

`list_presets` returns the saved filter presets and the strategy profiles.
`find_candidates(preset=..., profile=..., filters=...)` layers them: the preset's filters, then the
profile's minimum score, RS, EPS growth and sales growth, then explicit `filters`. Each layer
replaces the earlier conditions on every field it sets. The preset's stored sort applies unless
`filters` sets `sort_field` or `sort_order`.

`stockscreen://copilot/fields` lists each field with its type, whether it sorts or filters, and
its preset key. `stockscreen://copilot/strategy-profiles` describes each profile.

## Writes

`watchlist_add` is the only write, and it writes only when the server sets
`MCP_WATCHLIST_WRITES_ENABLED`. Confirm with the user before adding symbols.

## Use

This data supports education and research. It is not investment advice, and a screen result is
not a recommendation to buy or sell.
"""

# Weinstein stages, as app/scanners/criteria/stage_analysis.py names them.
_STAGES = {"1": "Basing", "2": "Advancing", "3": "Topping", "4": "Declining"}


def _capability(name: str) -> dict[str, Any] | None:
    capability = FIELD_CAPABILITIES.get(name)
    if capability is None:
        return None
    return {
        "value_type": capability.value_type,
        "sortable": capability.sortable,
        "filter_kinds": sorted(capability.api_filter_kinds),
        "preset_key": capability.legacy_key,
    }


def _fields_document() -> dict[str, Any]:
    return {
        "candidate_fields": {name: _capability(name) for name in sorted(CANDIDATE_FIELDS)},
        "find_candidates_sort_fields": list(get_args(CandidateSortField)),
        "find_setups_sort_fields": list(get_args(SetupSortField)),
        "scan_fields": {
            capability.field: _capability(capability.field)
            for capability in SCAN_FIELD_CAPABILITIES
            if capability.api_filter_kinds or capability.sortable
        },
        "rating_scale": sorted(RATING_TO_INT, key=RATING_TO_INT.__getitem__, reverse=True),
        "stages": _STAGES,
        "envelope": {name: field.description for name, field in ToolEnvelope.model_fields.items()},
    }


def _profiles_document() -> dict[str, Any]:
    return {
        "applied_by_find_candidates": list(PROFILE_THRESHOLDS),
        "profiles": [
            {
                **profile_summary(profile),
                "scan_custom_filters": profile.scan_defaults.criteria.get("custom_filters"),
                "digest": profile.digest.model_dump(mode="json"),
                "stewardship": profile.stewardship.model_dump(mode="json"),
                "stock_action": profile.stock_action.model_dump(mode="json"),
            }
            for profile in StrategyProfileService().list_profiles().profiles
        ],
    }


@dataclass(frozen=True)
class _Resource:
    name: str
    description: str
    mime_type: str
    render: Callable[[], str]


def _json(build: Callable[[], dict[str, Any]]) -> Callable[[], str]:
    return lambda: json.dumps(build(), separators=(",", ":"))


_RESOURCES: dict[str, _Resource] = {
    "stockscreen://copilot/guide": _Resource(
        "Copilot guide",
        "How to read this server: tool groups, per-market runs, US-only data, freshness, earnings, "
        "presets and profiles, the write gate.",
        "text/markdown",
        lambda: GUIDE,
    ),
    "stockscreen://copilot/fields": _Resource(
        "Field glossary",
        "Candidate fields, which fields sort and filter, preset keys, the rating scale, stages and "
        "the response envelope.",
        "application/json",
        _json(_fields_document),
    ),
    "stockscreen://copilot/strategy-profiles": _Resource(
        "Strategy profiles",
        "Each strategy profile: the minimums find_candidates applies, its scan defaults, and its "
        "digest, stewardship and stock-action settings.",
        "application/json",
        _json(_profiles_document),
    ),
}


def list_resources() -> list[dict[str, str]]:
    return [
        {"uri": uri, "name": res.name, "description": res.description, "mimeType": res.mime_type}
        for uri, res in _RESOURCES.items()
    ]


def read_resource(uri: str) -> dict[str, str] | None:
    """The resource's contents entry, or None for an unknown URI."""
    resource = _RESOURCES.get(uri)
    if resource is None:
        return None
    return {"uri": uri, "mimeType": resource.mime_type, "text": resource.render()}


class PromptRequestError(ValueError):
    """A prompts/get request that names no prompt or carries invalid arguments."""


class _DailyMarketBrief(BaseModel):
    market: MarketCode = Field("US", description="Market to brief, e.g. US, HK or JP. Default US.")


class _WatchlistAudit(BaseModel):
    watchlist: str = Field(max_length=100, description="Watchlist name or id (see list_watchlists).")
    include_earnings: bool = Field(
        False, description="'true' to check each symbol's stored earnings date. Default 'false'."
    )


class _StockDeepDive(EarningsLookupArgs):
    symbol: Symbol = Field(description="Ticker, e.g. NVDA or 0700.HK.")


class _CandidateHunt(BaseModel):
    market: MarketCode = Field(None, description="Market to search, e.g. US or DE. Default: the US run.")
    preset: str | None = Field(None, max_length=100, description="Saved filter preset name or id (see list_presets).")
    profile: ProfileCode = Field(None, description="Strategy profile: default, growth, momentum or risk_off.")


_DISCLAIMER = "Facts come only from tool results; name anything missing. This is education, not investment advice."


def _daily_market_brief(args: _DailyMarketBrief) -> str:
    market = args.market or "US"
    breadth = (
        "4. Call breadth_snapshot and group_rankings for breadth and leading industry groups."
        if market == "US"
        else f"4. Call group_rankings with market {market} for leading industry groups. Skip "
        "breadth_snapshot: it covers the US only. Say breadth is unavailable."
    )
    themes = (
        "5. Call theme_state for the leading themes."
        if market == "US"
        else "5. Call theme_state for overall leading themes (note that theme_state is not scoped to one market)."
    )
    return f"""Write an after-close brief for the {market} market from StockScreenClaude.

1. Call market_calendar_status with market {market}. If the run's as_of_date is not last_completed_trading_day, say the run is stale.
2. Call market_overview with market {market}: run, diff, top candidates, alerts and failed tasks.
3. Call compare_feature_runs with market {market} for score movers and rating changes.
{breadth}
{themes}

Write the stance in one sentence, then leaders (symbol, score, RS, stage), movers, themes and risks such as failed tasks or stale data. Cite the run ids. {_DISCLAIMER}"""


def _watchlist_audit(args: _WatchlistAudit) -> str:
    earnings = (
        "\n4. Call earnings_lookup for each present symbol. A freshness_status other than ok, or "
        "available false, is no evidence; date_confirmation is always unknown, so never call a date confirmed."
        if args.include_earnings
        else ""
    )
    return f"""Audit the watchlist {json.dumps(args.watchlist)} in StockScreenClaude.

1. Call watchlist_snapshot with that watchlist. If it is not found, call list_watchlists and stop with the closest names.
2. Call explain_symbol for the strongest symbols and for every symbol rated Watch or Pass.
3. Call market_calendar_status for each market in the snapshot and flag a run whose as_of_date is not last_completed_trading_day.{earnings}

Mark each symbol keep, review or remove with the facts that decide it, and list missing symbols separately. Do not call watchlist_add. {_DISCLAIMER}"""


def _stock_deep_dive(args: _StockDeepDive) -> str:
    symbol = args.symbol
    return f"""Research {symbol} from StockScreenClaude.

1. Call stock_snapshot with symbol {symbol}, include_earnings true and include_explanation true.
2. Call explain_symbol with depth full for the setup (pattern, pivot, distance to pivot) and industry peers.
3. Call market_calendar_status for {symbol}'s market. RS and scores rank against that market only, so compare {symbol} only with peers in it.

Report the rating and composite score with the screener breakdown, stage, RS, setup, growth, themes, peers, the earnings date with its freshness_status, and what would invalidate the setup. {_DISCLAIMER}"""


def _candidate_hunt(args: _CandidateHunt) -> str:
    call = {"limit": 25, **args.model_dump(exclude_none=True)}
    where = f" in the {args.market} market" if args.market else ""
    first = (
        f"1. Call list_presets and confirm the preset {json.dumps(args.preset)} exists."
        if args.preset
        else "1. Call list_presets and pick a preset or profile that fits the request, or none."
    )
    calendar_step = (
        f"4. Call market_calendar_status with market {args.market} and say whether the run's as_of_date is last_completed_trading_day."
        if args.market
        else "4. Call market_calendar_status for the returned run's market and say whether its as_of_date is last_completed_trading_day."
    )
    unavailable = (
        f" If it fails with market_run_unavailable, say {args.market} has no valid publication and stop."
        if args.market
        else ""
    )
    return f"""Find setups worth a closer look{where} with StockScreenClaude.

{first}
2. Call find_candidates with {json.dumps(call)}. Explicit filters replace the preset's and the profile's conditions on the fields they set.{unavailable}
3. Call explain_symbol with depth full for the top five.
{calendar_step}

Report a ranked shortlist: symbol, score, RS, stage, setup, why it passed the screen and what to watch. {_DISCLAIMER}"""


@dataclass(frozen=True)
class _Prompt:
    description: str
    arguments: type[BaseModel]
    render: Callable[[Any], str]


_PROMPTS: dict[str, _Prompt] = {
    "daily_market_brief": _Prompt(
        "After-close brief for one market: freshness, run diff, leaders, themes and risks.",
        _DailyMarketBrief,
        _daily_market_brief,
    ),
    "watchlist_audit": _Prompt(
        "Audit one watchlist symbol by symbol, optionally with stored earnings dates.",
        _WatchlistAudit,
        _watchlist_audit,
    ),
    "stock_deep_dive": _Prompt(
        "Research one stock: rating breakdown, setup, peers, themes and earnings freshness.",
        _StockDeepDive,
        _stock_deep_dive,
    ),
    "candidate_hunt": _Prompt(
        "Screen for candidates with an optional market, saved preset and strategy profile.",
        _CandidateHunt,
        _candidate_hunt,
    ),
}


def list_prompts() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "description": prompt.description,
            "arguments": [
                {"name": arg, "description": field.description, "required": field.is_required()}
                for arg, field in prompt.arguments.model_fields.items()
            ],
        }
        for name, prompt in _PROMPTS.items()
    ]


def get_prompt(name: Any, arguments: Any) -> dict[str, Any]:
    """Render one prompt, or raise PromptRequestError for an unknown name or bad arguments."""
    prompt = _PROMPTS.get(name) if isinstance(name, str) else None
    if prompt is None:
        raise PromptRequestError(f"unknown prompt {name!r}; use one of {', '.join(_PROMPTS)}")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise PromptRequestError("arguments must be an object")
    unknown = sorted(set(arguments) - set(prompt.arguments.model_fields))
    if unknown:
        raise PromptRequestError(f"{name} takes no argument {', '.join(unknown)}")
    # A null or blank value counts as missing, so a required argument fails and an optional one defaults.
    given = {
        key: value.strip() if isinstance(value, str) else value
        for key, value in arguments.items()
        if value is not None and not (isinstance(value, str) and not value.strip())
    }
    try:
        parsed = prompt.arguments.model_validate(given)
    except ValidationError as exc:
        raise PromptRequestError(
            "; ".join(f"{'.'.join(map(str, error['loc'])) or name}: {error['msg']}" for error in exc.errors())
        ) from exc
    return {
        "description": prompt.description,
        "messages": [{"role": "user", "content": {"type": "text", "text": prompt.render(parsed)}}],
    }

"""Candidate and setup searches over a published feature run, and the presets
they accept.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.domain.common.query import FilterSpec, PageSpec, SortOrder, SortSpec
from app.domain.scanning.filter_expression_evaluator import evaluate_expression, scan_result_values
from app.domain.scanning.filter_expression_model import (
    FilterExpression,
    QuerySpec,
    filter_spec_to_expression,
)
from app.models.filter_preset import FilterPreset
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.services.strategy_profile_service import StrategyProfileService

from ..models import FindCandidatesArgs, FindSetupsArgs, ListPresetsArgs, ToolEnvelope
from ..run_resolver import resolve_default_published_run, resolve_strict_market_run
from .envelope import InvalidToolArguments, citation, envelope, fact
from .lookup import resolve_named
from .presets import candidate_expression, preset_record, preset_sort_spec, profile_summary
from .projection import (
    CANDIDATE_FIELDS,
    SETUP_FIELDS,
    candidate_record,
    is_core_scored_item,
    market_run_record,
)


if TYPE_CHECKING:
    from ..market_copilot import MarketCopilotService


def find_candidates(copilot: MarketCopilotService, args: FindCandidatesArgs) -> ToolEnvelope:
    market = args.market
    with copilot._uow_scope() as uow:
        db = uow.session
        latest_run = (
            resolve_strict_market_run(uow, market)
            if market is not None else resolve_default_published_run(uow)
        )
        if latest_run is None:
            return envelope(
                "No published feature run is available for candidate search.",
                facts=[],
                citations=[],
                next_actions=["Publish a feature run before using find_candidates."],
                freshness=copilot._freshness(),
                symbols=[],
            )

        watchlist_scope = None
        if args.universe and args.universe.lower() not in {"all", "latest_published"}:
            watchlist_scope = resolve_named(db, UserWatchlist, args.universe)
            if watchlist_scope is None:
                return envelope(
                    f"Universe scope {args.universe!r} was not found as a watchlist.",
                    facts=[],
                    citations=[],
                    next_actions=["Use 'all' or pass the name of an existing watchlist."],
                    freshness=copilot._freshness(as_of_date=latest_run.as_of_date),
                    symbols=[],
                )

        preset = None
        if args.preset is not None:
            preset = resolve_named(db, FilterPreset, args.preset)
            if preset is None:
                return envelope(
                    f"Filter preset {args.preset!r} was not found.",
                    facts=[],
                    citations=[],
                    next_actions=["Use list_presets to see available saved filter presets."],
                    freshness=copilot._freshness(as_of_date=latest_run.as_of_date),
                    symbols=[],
                )

    profile = StrategyProfileService().get_profile(args.profile) if args.profile else None
    expression = candidate_expression(args.filters, preset, profile, today=latest_run.as_of_date)
    # A caller who sets either sort key owns the sort; otherwise a preset's stored sort applies.
    caller_sorts = bool({"sort_field", "sort_order"} & args.filters.model_fields_set)
    preset_sort = preset_sort_spec(preset) if preset is not None and not caller_sorts else None
    sort = preset_sort or SortSpec(field=args.filters.sort_field, order=SortOrder(args.filters.sort_order))
    if watchlist_scope is not None:
        symbols = _find_candidates_for_watchlist(
            copilot, latest_run.id, watchlist_scope.id, expression, sort, args.limit
        )
    else:
        symbols = _find_candidates_for_run(copilot, latest_run.id, expression, sort, args.limit)

    scope_label = (
        watchlist_scope.name if watchlist_scope is not None
        else f"published {market} market run" if market is not None
        else "latest published run"
    )
    run_record = market_run_record(latest_run, market)
    scope = {"type": "watchlist" if watchlist_scope is not None else "published_run", "value": scope_label}
    if market is not None:
        scope["market"] = market
    next_actions: list[str] = []
    if not symbols:
        next_actions.append("Broaden the filter thresholds or use a wider universe scope.")
    citations = [
        citation("feature_run", f"Feature run {latest_run.id}", f"feature_runs:{latest_run.id}", latest_run.as_of_date),
    ]
    # preset and profile appear only when requested, so the default response keeps its shape.
    requested: dict[str, Any] = {}
    if preset is not None:
        citations.append(citation("filter_preset", preset.name, f"filter_presets:{preset.id}"))
        requested["preset"] = {
            "id": preset.id,
            "name": preset.name,
            "sort_by": preset.sort_by,
            "sort_order": preset.sort_order,
            "sort_applied": preset_sort is not None,
        }
    if profile is not None:
        requested["profile"] = profile_summary(profile)

    return envelope(
        f"Found {len(symbols)} candidates in {scope_label}.",
        facts=[
            fact("candidate_count", len(symbols), "feature_runs", latest_run.as_of_date),
            fact("run_id", latest_run.id, "feature_runs", latest_run.as_of_date),
        ],
        citations=citations,
        next_actions=next_actions,
        freshness=copilot._freshness(as_of_date=latest_run.as_of_date, feature_run=latest_run.published_at.isoformat() if latest_run.published_at else None),
        run=run_record,
        scope=scope,
        symbols=symbols,
        **requested,
    )


def find_setups(copilot: MarketCopilotService, args: FindSetupsArgs) -> ToolEnvelope:
    market = args.market
    with copilot._uow_scope() as uow:
        run = (
            resolve_strict_market_run(uow, market)
            if market is not None else resolve_default_published_run(uow)
        )
    if run is None:
        return envelope(
            "No published feature run is available for setup search.",
            facts=[],
            citations=[],
            next_actions=["Publish a feature run before using find_setups."],
            freshness=copilot._freshness(),
            setups=[],
        )

    spec = FilterSpec()
    if args.ready_only:
        spec.add_boolean("se_setup_ready", True)
    if args.pattern is not None:
        spec.add_categorical("se_pattern_primary", (args.pattern,))
    if args.exclude_extended:
        spec.add_boolean("se_extended_from_pivot", False)
    for field_name, value in (
        ("se_in_early_zone", args.in_early_zone),
        ("se_rs_line_new_high", args.rs_line_new_high),
        ("se_rs_line_blue_dot", args.rs_line_blue_dot),
        ("se_bb_squeeze", args.bb_squeeze),
    ):
        if value is not None:
            spec.add_boolean(field_name, value)
    spec.add_range("se_setup_score", min_value=args.min_setup_score)
    spec.add_range("se_readiness_score", min_value=args.min_readiness_score)
    spec.add_range("se_distance_to_pivot_pct", max_value=args.max_distance_to_pivot_pct)
    try:
        expression = filter_spec_to_expression(spec)
    except ValueError as exc:
        raise InvalidToolArguments(str(exc)) from exc
    setups = _find_candidates_for_run(
        copilot,
        run.id,
        expression,
        SortSpec(field=args.sort_field, order=SortOrder(args.sort_order)),
        args.limit,
        fields=SETUP_FIELDS,
    )

    scope_label = f"published {market} market run" if market is not None else "latest published run"
    scope = {"type": "published_run", "value": scope_label}
    if market is not None:
        scope["market"] = market
    return envelope(
        f"Found {len(setups)} setups in {scope_label}.",
        facts=[
            fact("setup_count", len(setups), "feature_runs", run.as_of_date),
            fact("run_id", run.id, "feature_runs", run.as_of_date),
        ],
        citations=[
            citation("feature_run", f"Feature run {run.id}", f"feature_runs:{run.id}", run.as_of_date),
        ],
        next_actions=(
            ["Use explain_symbol with depth='full' for a setup's pivot and pattern evidence."]
            if setups
            else ["Relax ready_only, the pattern or the score and pivot bounds."]
        ),
        freshness=copilot._freshness(
            as_of_date=run.as_of_date,
            feature_run=run.published_at.isoformat() if run.published_at else None,
        ),
        run=market_run_record(run, market),
        scope=scope,
        setups=setups,
    )


def list_presets(copilot: MarketCopilotService, args: ListPresetsArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        rows = db.query(FilterPreset).order_by(FilterPreset.position.asc(), FilterPreset.name.asc()).all()

    presets = [preset_record(row) for row in rows]
    profiles = [profile_summary(profile) for profile in StrategyProfileService().list_profiles().profiles]
    unreadable = [preset["name"] for preset in presets if preset["filters_invalid"]]
    next_actions = [
        "Pass a preset name or id, a profile, or both to find_candidates."
        if presets
        else "Save a filter preset on the scan page, or pass a profile to find_candidates."
    ]
    if unreadable:
        next_actions.append(
            f"Re-save {', '.join(unreadable)} on the scan page: find_candidates cannot read the stored filters."
        )
    return envelope(
        f"{len(presets)} saved filter presets and {len(profiles)} strategy profiles.",
        facts=[
            fact("preset_count", len(presets), "filter_presets"),
            fact("strategy_profile_count", len(profiles), "strategy_profiles"),
        ],
        citations=[
            citation("filter_preset", preset["name"], f"filter_presets:{preset['id']}")
            for preset in presets[:5]
        ],
        next_actions=next_actions,
        freshness=copilot._freshness(filter_presets="current"),
        filter_presets=presets,
        strategy_profiles=profiles,
    )


def _find_candidates_for_run(
    copilot: MarketCopilotService,
    run_id: int,
    expression: FilterExpression,
    sort: SortSpec,
    limit: int,
    *,
    fields: frozenset[str] = CANDIDATE_FIELDS,
) -> list[dict[str, Any]]:
    with copilot._uow_scope() as uow:
        page = uow.feature_store.query_run_as_scan_results(
            run_id,
            QuerySpec(expression=expression, sort=sort, page=PageSpec(page=1, per_page=limit)),
            include_sparklines=False,
            include_setup_payload=False,
            include_counts=False,
        )
        return [candidate_record(item, fields) for item in page.items]


def _find_candidates_for_watchlist(
    copilot: MarketCopilotService, run_id: int, watchlist_id: int, expression: FilterExpression, sort: SortSpec, limit: int
) -> list[dict[str, Any]]:
    """Filter and sort a watchlist's rows with the expression the run query compiles to SQL."""
    with copilot._uow_scope() as uow:
        symbols = [
            row.symbol
            for row in uow.session.query(WatchlistItem)
            .filter(WatchlistItem.watchlist_id == watchlist_id)
            .order_by(WatchlistItem.position.asc())
            .all()
        ]
        found = uow.feature_store.get_by_symbols_for_run(run_id, symbols)
    items = [
        found[symbol]
        for symbol in symbols
        if symbol in found and evaluate_expression(scan_result_values(found[symbol]), expression)
    ]

    descending = sort.order == SortOrder.DESC
    tiered = descending and sort.field == "composite_score"

    def sort_key(item: Any) -> tuple[bool, bool, Any]:
        value = scan_result_values(item).get(sort.field)
        # A missing value sorts last either way, as the run query's NULLS LAST does.
        return (tiered and is_core_scored_item(item), (value is not None) == descending, value)

    items.sort(key=sort_key, reverse=descending)
    return [candidate_record(item) for item in items[:limit]]

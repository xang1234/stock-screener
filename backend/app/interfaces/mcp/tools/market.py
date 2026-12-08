"""Market-wide tools: run overview and diffs, group rankings, breadth, the daily
digest, options analytics and scheduled-task health.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import TYPE_CHECKING, Any

from sqlalchemy import desc
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.domain.common.query import PageSpec
from app.domain.feature_store.run_metadata import feature_run_market
from app.domain.scanning.filter_expression_model import QuerySpec
from app.infra.db.models.feature_store import FeatureRun
from app.infra.db.uow import SqlUnitOfWork
from app.models.market_breadth import MarketBreadth
from app.schemas.options_analytics import OptionsCommandCenterResponse, OptionsSymbolDetailResponse
from app.services.breadth.query import breadth_query, latest_breadth
from app.services.task_registry_service import SCHEDULED_TASKS
from app.tasks.market_queues import SUPPORTED_MARKETS
from app.use_cases.feature_store.compare_runs import CompareFeatureRunsUseCase, CompareRunsQuery
from app.wiring.bootstrap import get_task_registry_service

from ..models import (
    BreadthSnapshotArgs,
    CompareFeatureRunsArgs,
    DailyDigestArgs,
    GroupRankingsArgs,
    MarketOverviewArgs,
    OptionsAnalyticsArgs,
    TaskStatusArgs,
    ToolCitation,
    ToolEnvelope,
    ToolFact,
)
from ..run_resolver import (
    StoredFeatureRunInvalid,
    latest_published_run_for_same_universe,
    previous_published_run_for_market,
    resolve_default_published_run,
    resolve_published_run_for_market,
    run_applies_to_market,
)
from .envelope import ToolSourceUnavailable, citation, envelope, fact
from .projection import candidate_record, market_breadth_record, run_record
from .themes import recent_alerts


if TYPE_CHECKING:
    from app.services.ibd_group_rank_service import IBDGroupRankService
    from ..market_copilot import MarketCopilotService


logger = logging.getLogger(__name__)


_MARKET_OVERVIEW_TASK_LIMIT = max(5, len(SUPPORTED_MARKETS))


def market_overview(copilot: MarketCopilotService, args: MarketOverviewArgs) -> ToolEnvelope:
    selected_as_of = args.as_of_date
    with copilot._uow_scope() as uow:
        db = uow.session
        if args.market is None:
            selected_run = resolve_default_published_run(uow, as_of_date=selected_as_of)
        else:
            resolved = resolve_published_run_for_market(
                uow, args.market, as_of_date=selected_as_of
            )
            selected_run = resolved.run if resolved is not None else None
        previous_run = (
            previous_published_run_for_market(uow, selected_run)
            if selected_run is not None
            else None
        )
        breadth_run = breadth_dating_run(
            uow, selected_run, args.market or feature_run_market(selected_run)
        )
        breadth = latest_us_breadth(
            db, selected_as_of or getattr(breadth_run, "as_of_date", None)
        )
        alerts = recent_alerts(db, limit=5)
        tasks = _task_rows(db)

    comparison = None
    if selected_run is not None and previous_run is not None:
        comparison = _compare_runs_payload(copilot, previous_run.id, selected_run.id, limit=5)

    top_candidates: list[dict[str, Any]] = []
    if selected_run is not None:
        with copilot._uow_scope() as uow:
            page = uow.feature_store.query_run_as_scan_results(
                selected_run.id,
                QuerySpec(page=PageSpec(page=1, per_page=5)),
                include_sparklines=False,
                include_setup_payload=False,
                include_counts=False,
            )
            top_candidates = [candidate_record(item) for item in page.items]

    failed_tasks = [
        task
        for task in tasks
        if (task.get("last_run") or {}).get("status") == "failed"
    ]
    summary_parts: list[str] = []
    next_actions: list[str] = []
    facts: list[ToolFact] = []
    citations: list[ToolCitation] = []

    if selected_run is None:
        summary_parts.append("No published feature run is available.")
        next_actions.append("Publish a feature run before using market_overview.")
    else:
        summary_parts.append(
            f"Published feature run {selected_run.id} is available for {selected_run.as_of_date.isoformat()}."
        )
        facts.extend(
            [
                fact("latest_run_id", selected_run.id, "feature_runs", selected_run.as_of_date),
                fact("latest_run_status", selected_run.status.value, "feature_runs", selected_run.as_of_date),
            ]
        )
        citations.append(
            citation(
                "feature_run",
                f"Feature run {selected_run.id}",
                f"feature_runs:{selected_run.id}",
                selected_run.as_of_date,
            )
        )
        if comparison is not None:
            diff_summary = comparison["summary"]
            summary_parts.append(
                f"Versus run {comparison['run_a']['id']}, the latest run added {diff_summary['added_count']} symbols, removed {diff_summary['removed_count']}, and recorded {len(comparison['movers'])} movers."
            )
            facts.append(
                fact(
                    "avg_score_change",
                    diff_summary["avg_score_change"],
                    "feature_run_compare",
                    selected_run.as_of_date,
                )
            )

    if breadth is None:
        summary_parts.append("No breadth snapshot is available for the requested date.")
        next_actions.append("Calculate market breadth to complete the market overview.")
    else:
        summary_parts.append(f"Breadth data is available for {breadth.date.isoformat()}.")
        facts.extend(
            [
                fact("breadth_up_4pct", breadth.stocks_up_4pct, "market_breadth", breadth.date),
                fact("breadth_down_4pct", breadth.stocks_down_4pct, "market_breadth", breadth.date),
            ]
        )
        citations.append(
            citation(
                "market_breadth",
                f"Breadth snapshot {breadth.date.isoformat()}",
                f"market_breadth:{breadth.date.isoformat()}",
                breadth.date,
            )
        )

    unavailable = {}
    if alerts is None:  # economic authority: not a measured zero
        summary_parts.append("Theme alerts are unavailable under economic Theme authority.")
        unavailable["theme_alerts"] = "not_defined_for_economic_taxonomy"
        alerts = []
    else:
        summary_parts.append(f"{len(alerts)} recent unread theme alerts are in scope.")
        facts.append(fact("unread_theme_alerts", len(alerts), "theme_alerts"))
    if alerts:
        next_actions.append("Review unread theme alerts for new or accelerating themes.")
        citations.extend(
            [
                citation(
                    "theme_alert",
                    alert["title"],
                    f"theme_alerts:{alert['id']}",
                    alert["triggered_at"][:10] if alert.get("triggered_at") else None,
                )
                for alert in alerts[:3]
            ]
        )

    summary_parts.append(f"{len(failed_tasks)} scheduled tasks most recently failed.")
    facts.append(fact("failed_scheduled_tasks", len(failed_tasks), "task_execution_history"))
    if failed_tasks:
        next_actions.append("Investigate failed scheduled tasks before trusting stale market state.")
        citations.extend(
            [
                citation(
                    "scheduled_task",
                    task["display_name"],
                    f"scheduled_tasks:{task['name']}",
                    (_last_run(task).get("started_at") or "")[:10] or None,
                )
                for task in failed_tasks[:3]
            ]
        )

    return envelope(
        " ".join(summary_parts),
        facts=facts,
        citations=citations,
        next_actions=next_actions,
        freshness=copilot._freshness(
            as_of_date=(selected_run.as_of_date if selected_run is not None else selected_as_of),
            feature_run=selected_run.published_at.isoformat() if selected_run and selected_run.published_at else None,
            market_breadth=breadth.date.isoformat() if breadth is not None else None,
            theme_alerts=alerts[0]["triggered_at"] if alerts else None,
            task_execution_history=_last_run(failed_tasks[0]).get("started_at") if failed_tasks else None,
        ),
        runs={
            "selected": run_record(selected_run),
            "previous": run_record(previous_run),
            "comparison": comparison,
        },
        breadth=market_breadth_record(breadth),
        alerts=alerts,
        tasks=failed_tasks or tasks[:_MARKET_OVERVIEW_TASK_LIMIT],
        top_candidates=top_candidates,
        **({"unavailable": unavailable} if unavailable else {}),
    )


def compare_feature_runs(
    copilot: MarketCopilotService, args: CompareFeatureRunsArgs
) -> ToolEnvelope:
    with copilot._uow_scope() as uow:
        run_a, run_b = _resolve_compare_runs(uow, args)
    if run_a is None or run_b is None:
        return envelope(
            "Two published feature runs are required for comparison.",
            facts=[],
            citations=[],
            next_actions=["Publish another feature run or provide explicit run_a and run_b values."],
            freshness=copilot._freshness(),
            runs={"requested": {"run_a": args.run_a, "run_b": args.run_b, "market": args.market}},
        )

    comparison = _compare_runs_payload(copilot, run_a.id, run_b.id, args.limit)
    return envelope(
        f"Compared published runs {run_a.id} ({run_a.as_of_date.isoformat()}) and {run_b.id} ({run_b.as_of_date.isoformat()}): {comparison['summary']['added_count']} added, {comparison['summary']['removed_count']} removed, {len(comparison['movers'])} movers.",
        facts=[
            fact("run_a_id", run_a.id, "feature_runs", run_a.as_of_date),
            fact("run_b_id", run_b.id, "feature_runs", run_b.as_of_date),
            fact("upgraded_count", comparison["summary"]["upgraded_count"], "feature_run_compare", run_b.as_of_date),
            fact("downgraded_count", comparison["summary"]["downgraded_count"], "feature_run_compare", run_b.as_of_date),
        ],
        citations=[
            citation("feature_run", f"Feature run {run_a.id}", f"feature_runs:{run_a.id}", run_a.as_of_date),
            citation("feature_run", f"Feature run {run_b.id}", f"feature_runs:{run_b.id}", run_b.as_of_date),
        ],
        next_actions=[],
        freshness=copilot._freshness(
            as_of_date=run_b.as_of_date,
            feature_run_compare=run_b.as_of_date.isoformat(),
        ),
        runs={
            "run_a": comparison["run_a"],
            "run_b": comparison["run_b"],
        },
        added=comparison["added"],
        removed=comparison["removed"],
        movers=comparison["movers"],
        summary_stats=comparison["summary"],
    )


def group_rankings(
    copilot: MarketCopilotService, args: GroupRankingsArgs, rank_service: IBDGroupRankService
) -> ToolEnvelope:
    market = args.market or "US"
    with copilot._session_scope() as db:
        rankings = rank_service.get_current_rankings(db, limit=args.limit, market=market)
        movers = rank_service.get_rank_movers(
            db, period=args.period, limit=min(args.limit, 10), market=market
        )

    if not rankings:
        return envelope(
            f"No {market} IBD group ranking data is available.",
            facts=[],
            citations=[],
            next_actions=[f"Run a {market} group ranking calculation before using group_rankings."],
            freshness=copilot._freshness(),
            market=market,
            rankings=[],
            movers={"gainers": [], "losers": []},
        )

    ranking_date_str = rankings[0].get("date")
    ranking_date = date.fromisoformat(ranking_date_str) if ranking_date_str else None
    rank_change_key = f"rank_change_{args.period}"
    top_rankings = [
        {
            "industry_group": r["industry_group"],
            "rank": r["rank"],
            "avg_rs_rating": r.get("avg_rs_rating"),
            "num_stocks": r.get("num_stocks"),
            "top_symbol": r.get("top_symbol"),
            "rank_change": r.get(rank_change_key),
        }
        for r in rankings
    ]

    return envelope(
        f"Top {len(top_rankings)} {market} IBD group rankings as of {ranking_date}. "
        f"Showing {args.period} movers ({len(movers.get('gainers', []))} gainers, {len(movers.get('losers', []))} losers).",
        facts=[
            fact("market", market, "ibd_group_ranks", ranking_date),
            fact("ranking_date", str(ranking_date), "ibd_group_ranks"),
            fact("returned_groups", len(rankings), "ibd_group_ranks"),
            fact("top_group", rankings[0]["industry_group"], "ibd_group_ranks", ranking_date),
        ],
        citations=[
            citation(
                "ibd_group_ranks",
                f"{market} Group Rankings",
                f"ibd_group_ranks:{market}:{ranking_date}",
                ranking_date,
            )
        ],
        next_actions=[
            "Use find_candidates with industry_group filter to drill into a top-ranked group.",
            "Use explain_symbol for the top_symbol in a leading group.",
        ],
        freshness=copilot._freshness(as_of_date=ranking_date, ibd_group_ranks=ranking_date_str or ""),
        market=market,
        rankings=top_rankings,
        movers={
            "period": movers.get("period", args.period),
            "gainers": movers.get("gainers", []),
            "losers": movers.get("losers", []),
        },
    )


def breadth_snapshot(copilot: MarketCopilotService, args: BreadthSnapshotArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        rows = (
            breadth_query(db, market="US")
            .order_by(desc(MarketBreadth.date))
            .limit(args.days)
            .all()
        )

    if not rows:
        return envelope(
            "No market breadth data is available.",
            facts=[],
            citations=[],
            next_actions=["Run a breadth calculation to populate breadth data."],
            freshness=copilot._freshness(),
            snapshots=[],
        )

    snapshots = [market_breadth_record(row) for row in rows]
    latest = rows[0]

    return envelope(
        f"Market breadth for the last {len(snapshots)} trading days. "
        f"Latest ({latest.date.isoformat()}): {latest.stocks_up_4pct} up 4%+, {latest.stocks_down_4pct} down 4%+, "
        f"5-day ratio {latest.ratio_5day}.",
        facts=[
            fact("latest_date", latest.date.isoformat(), "market_breadth", latest.date),
            fact("days_returned", len(snapshots), "market_breadth"),
            fact("latest_ratio_5day", latest.ratio_5day, "market_breadth", latest.date),
        ],
        citations=[citation("market_breadth", "Breadth Data", f"market_breadth:{latest.date.isoformat()}", latest.date)],
        next_actions=[
            "Use market_overview for a fuller picture including feature runs and alerts.",
        ],
        freshness=copilot._freshness(as_of_date=latest.date, market_breadth=str(latest.date)),
        snapshots=snapshots,
    )


def daily_digest(copilot: MarketCopilotService, args: DailyDigestArgs) -> ToolEnvelope:
    from app.services.digest_service import DigestService

    with copilot._session_scope() as db:
        service = DigestService()
        digest = service.get_daily_digest(db, as_of_date=args.as_of_date, profile=args.profile)

    digest_date = date.fromisoformat(digest.as_of_date) if digest.as_of_date else None

    return envelope(
        f"Daily digest as of {digest.as_of_date}. "
        f"Market stance: {digest.market.stance}. "
        f"{len(digest.leaders)} leaders, {len(digest.risks)} risk notes.",
        facts=[
            fact("as_of_date", digest.as_of_date, "digest"),
            fact("market_stance", digest.market.stance, "digest", digest_date),
            fact("leader_count", len(digest.leaders), "digest", digest_date),
        ],
        citations=[citation("digest", "Daily Digest", f"digest:{digest.as_of_date}", digest_date)],
        next_actions=[
            "Use find_candidates to drill into the leaders list.",
            "Use theme_state for deeper theme analysis.",
        ],
        freshness=copilot._freshness(
            as_of_date=digest_date,
            digest=digest.as_of_date or "",
            **{k: v for k, v in {
                "feature_run": digest.freshness.latest_feature_as_of_date,
                "market_breadth": digest.freshness.latest_breadth_date,
                "theme_metrics": digest.freshness.latest_theme_metrics_date,
            }.items() if v is not None},
        ),
        digest=digest.model_dump(mode="json"),
        # Only when requested, so the default response keeps its shape.
        **({"profile": args.profile} if args.profile is not None else {}),
    )


def options_analytics(copilot: MarketCopilotService, args: OptionsAnalyticsArgs) -> ToolEnvelope:
    """Read the published US options run, as the /options-analytics API does."""
    mode = "command_center" if args.symbol is None else "symbol"
    try:
        with copilot._session_scope() as db:
            queries = copilot._options_queries(db)
            if args.symbol is None:
                run = queries.get_published_command_center("US")
                body = (
                    None if run is None
                    else OptionsCommandCenterResponse.from_run(run, stale=queries.is_stale(run, "US")).model_dump(mode="json")
                )
            else:
                result = queries.get_published_symbol_detail(args.symbol, "US")
                body = (
                    None if result is None
                    else OptionsSymbolDetailResponse.from_result(
                        result, stale=queries.is_stale(result.run, "US")
                    ).model_dump(mode="json")
                )
    except SQLAlchemyError as exc:
        raise ToolSourceUnavailable(
            "options_analytics_unavailable", "The options analytics store could not be read."
        ) from exc

    subject = "the US options command center" if args.symbol is None else f"US options analytics for {args.symbol}"
    identity = {"mode": mode, "market": "US", **({} if args.symbol is None else {"symbol": args.symbol})}
    if body is None:
        return envelope(
            f"No published run holds {subject}.",
            facts=[fact("available", False, "options_analytics_runs")],
            citations=[],
            next_actions=[
                "Check task_status for daily-us-options-analytics; options analytics cover tracked US symbols only."
            ],
            freshness=copilot._freshness(options_analytics=None),
            available=False,
            **identity,
            **({"command_center": None} if args.symbol is None else {"detail": None}),
        )

    as_of = date.fromisoformat(body["source_as_of_date"])
    extra: dict[str, Any]
    if args.symbol is None:
        total = len(body["items"])
        body["items"] = body["items"][: args.limit]
        extra = {"command_center": body, "total_items": total, "truncated": total > args.limit}
        count = f"{len(body['items'])} of {total} symbols"
    else:
        extra = {"detail": body}
        count = f"{len(body['strike_points'])} strike points"
    stale = " It is stale: a newer equity run exists." if body["stale"] else ""
    return envelope(
        f"Published options run {body['run_id']} ({as_of.isoformat()}) holds {subject}: {count}.{stale}",
        facts=[
            fact("available", True, "options_analytics_runs", as_of),
            fact("run_id", body["run_id"], "options_analytics_runs", as_of),
            fact("stale", body["stale"], "options_analytics_runs", as_of),
            fact("coverage", body["coverage"], "options_analytics_runs", as_of),
        ],
        citations=[
            citation(
                "options_analytics_runs", f"Options run {body['run_id']}",
                f"options_analytics_runs:{body['run_id']}", as_of,
            )
        ],
        next_actions=(
            ["Call options_analytics with a symbol for its strike points and history."]
            if args.symbol is None
            else ["Use stock_snapshot for the symbol's equity rating."]
        ),
        freshness=copilot._freshness(as_of_date=as_of, options_analytics=body["published_at"]),
        available=True,
        **identity,
        **extra,
    )


def task_status(copilot: MarketCopilotService, args: TaskStatusArgs) -> ToolEnvelope:
    with copilot._session_scope() as db:
        task_rows = _task_rows(db)

    if args.task_name:
        task_rows = [row for row in task_rows if row["name"] == args.task_name]
        if not task_rows:
            return envelope(
                f"Task {args.task_name!r} is not registered.",
                facts=[],
                citations=[],
                next_actions=[f"Use one of: {', '.join(sorted(SCHEDULED_TASKS))}"],
                freshness=copilot._freshness(),
                tasks=[],
            )

    failed = [task for task in task_rows if _last_run(task).get("status") == "failed"]
    running = [task for task in task_rows if _last_run(task).get("status") == "running"]
    return envelope(
        f"{len(task_rows)} scheduled tasks tracked; {len(failed)} recently failed and {len(running)} are currently running.",
        facts=[
            fact("tracked_tasks", len(task_rows), "scheduled_tasks"),
            fact("failed_tasks", len(failed), "task_execution_history"),
            fact("running_tasks", len(running), "task_execution_history"),
        ],
        citations=[
            citation("scheduled_task", task["display_name"], f"scheduled_tasks:{task['name']}")
            for task in task_rows[:3]
        ],
        next_actions=(["Inspect the failed task records before relying on stale outputs."] if failed else []),
        freshness=copilot._freshness(
            task_execution_history=_last_run(task_rows[0]).get("started_at") if task_rows else None,
        ),
        tasks=task_rows,
    )


def _compare_runs_payload(
    copilot: MarketCopilotService, run_a_id: int, run_b_id: int, limit: int
) -> dict[str, Any]:
    result = CompareFeatureRunsUseCase().execute(
        SqlUnitOfWork(copilot._session_factory),
        CompareRunsQuery(run_a=run_a_id, run_b=run_b_id, limit=limit),
    )
    return {
        "run_a": {"id": result.run_a_id, "as_of_date": result.run_a_date.isoformat()},
        "run_b": {"id": result.run_b_id, "as_of_date": result.run_b_date.isoformat()},
        "summary": {
            "total_common": result.summary.total_common,
            "upgraded_count": result.summary.upgraded_count,
            "downgraded_count": result.summary.downgraded_count,
            "avg_score_change": result.summary.avg_score_change,
            # The lists below stop at limit; these count every symbol.
            "added_count": len(result.added),
            "removed_count": len(result.removed),
        },
        "added": [_symbol_entry_record(entry) for entry in result.added[:limit]],
        "removed": [_symbol_entry_record(entry) for entry in result.removed[:limit]],
        "movers": [_symbol_delta_record(entry) for entry in result.movers],
    }


def _resolve_compare_runs(uow: SqlUnitOfWork, args: CompareFeatureRunsArgs) -> tuple[Any, Any]:
    """Pick the pair to diff; a defaulted side is never another market's run."""
    db = uow.session
    if args.run_a is not None and args.run_b is not None:
        run_a, run_b = db.get(FeatureRun, args.run_a), db.get(FeatureRun, args.run_b)
        if args.market is not None:
            for run in (run_a, run_b):
                if run is not None and not run_applies_to_market(run, args.market):
                    return None, None
        return run_a, run_b

    explicit_id = args.run_a if args.run_a is not None else args.run_b
    if explicit_id is not None:
        explicit = db.get(FeatureRun, explicit_id)
        if explicit is None:
            return None, None
        if args.market is not None:
            if not run_applies_to_market(explicit, args.market):
                return None, None
            resolved = resolve_published_run_for_market(uow, args.market)
            latest = resolved.run if resolved is not None else None
        else:
            latest = latest_published_run_for_same_universe(uow, explicit)
        if latest is None:
            return None, None
        other = latest if latest.id != explicit.id else previous_published_run_for_market(uow, explicit)
        return (explicit, other) if args.run_a is not None else (other, explicit)

    if args.market is None:
        latest = resolve_default_published_run(uow)
    else:
        resolved = resolve_published_run_for_market(uow, args.market)
        latest = resolved.run if resolved is not None else None
    if latest is None:
        return None, None
    return previous_published_run_for_market(uow, latest), latest


def breadth_dating_run(uow: SqlUnitOfWork, run: Any, market: str | None) -> Any:
    """The run that dates breadth. Breadth is US-only, so another market's run date does not apply."""
    if (market or "US").strip().upper() == "US":
        return run
    try:
        resolved = resolve_published_run_for_market(uow, "US")
    except StoredFeatureRunInvalid:
        # Breadth is context here; a damaged US run must not fail another market's answer.
        logger.warning("US feature run is unreadable; breadth uses the latest snapshot", exc_info=True)
        return None
    return resolved.run if resolved is not None else None


def latest_us_breadth(db: Session, as_of_date: date | None) -> MarketBreadth | None:
    # Market copilot is US-scoped today.
    return latest_breadth(db, market="US", as_of_date=as_of_date)


def _task_rows(db: Session) -> list[dict[str, Any]]:
    rows = get_task_registry_service().get_all_scheduled_tasks(db)
    rows.sort(key=lambda row: row["name"])
    return rows


def _last_run(task: dict[str, Any]) -> dict[str, Any]:
    return task.get("last_run") or {}


def _symbol_entry_record(entry: Any) -> dict[str, Any]:
    return {
        "symbol": entry.symbol,
        "score": entry.score,
        "rating": entry.rating,
    }


def _symbol_delta_record(delta: Any) -> dict[str, Any]:
    return {
        "symbol": delta.symbol,
        "score_a": delta.score_a,
        "score_b": delta.score_b,
        "score_delta": delta.score_delta,
        "rating_a": delta.rating_a,
        "rating_b": delta.rating_b,
    }

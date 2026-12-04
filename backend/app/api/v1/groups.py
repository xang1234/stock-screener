"""
API endpoints for IBD Industry Group Rankings.

Provides access to current and historical group rankings,
rank movers, and manual calculation triggers.
"""
import logging
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session
from datetime import date, datetime, timedelta, timezone

from ...config import settings
from ...database import get_db
from ...models.industry import IBDGroupRank
from ...schemas.common import TaskResponse
from ...schemas.groups import (
    GroupRankResponse,
    GroupRankingsResponse,
    GroupDetailResponse,
    MoversResponse,
    RRGBundleResponse,
    RRGResponse,
    CalculationRequest,
    CalculationResponse,
    CalculationStatusResponse,
    BackfillRequest,
)
from ...schemas.ui_view_snapshot import UISnapshotEnvelope
from ._etag import etag_json_response
from ...domain.analytics.scope import market_scope_tag
from ...domain.markets.catalog import get_market_catalog
from ...services.group_rankings_cache import cached_group_payload
from ...services.group_ranking_payloads import group_snapshot_metadata
from ...services.ui_snapshot_service import GroupsBootstrapUnavailableError
from ...wiring.bootstrap import (
    get_group_rank_service,
    get_rrg_service as get_runtime_rrg_service,
    get_ui_snapshot_service,
)

from ...schemas.group_matrix import GroupMatrixResponse
from ...services.group_matrix_service import GroupMatrixService

logger = logging.getLogger(__name__)

router = APIRouter()
_market_catalog = get_market_catalog()
SUPPORTED_GROUP_MARKETS = _market_catalog.market_codes_with_capability("group_rankings")
SUPPORTED_RRG_MARKETS = _market_catalog.market_codes_with_rrg_scope("groups")
MARKET_QUERY_DESCRIPTION = "Market code: " + ", ".join(SUPPORTED_GROUP_MARKETS)
RRG_MARKET_QUERY_DESCRIPTION = "RRG market code: " + ", ".join(SUPPORTED_RRG_MARKETS)
DEFAULT_GROUP_PERIOD = "1w"


def _get_group_rank_service():
    return get_group_rank_service()


def _get_rrg_service():
    return get_runtime_rrg_service()


def _normalize_market_param(market: str | None) -> str:
    normalized = str(market or "US").strip().upper()
    if normalized not in SUPPORTED_GROUP_MARKETS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported market '{market}'. Expected one of: "
                f"{', '.join(SUPPORTED_GROUP_MARKETS)}."
            ),
        )
    return normalized


def _normalize_rrg_market_param(market: str | None) -> str:
    normalized = str(market or "US").strip().upper()
    if normalized not in SUPPORTED_RRG_MARKETS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported RRG market '{market}'. Expected one of: "
                f"{', '.join(SUPPORTED_RRG_MARKETS)}."
            ),
        )
    return normalized


@router.get("/matrix", response_model=GroupMatrixResponse)
def get_group_matrix(market: str = Query("US"), db: Session = Depends(get_db)):
    market = _normalize_market_param(market)
    service = GroupMatrixService()
    run = service.repository.latest_published_run(db, market=market)
    def build():
        return service.build(db, market=market, feature_run_id=run.id if run else None,
            generated_at=datetime.now(timezone.utc).isoformat())
    if run is None:
        return build()
    return cached_group_payload(market=market, name="matrix",
        params=f"schema=group-matrix-v1:run={run.id}",
        compute=build, ttl_seconds=60,
        should_cache=lambda value: value.get("available", False))


# Rankings change once per trading day; these wrappers cache the computed
# service payloads in Redis (epoch-invalidated by the calculation tasks) so
# the 60s frontend refetch loop doesn't recompute ~26K-row rank histories.
def _fetch_rankings_cached(
    db: Session,
    *,
    market: str,
    limit: int,
    as_of_date: date | None = None,
) -> list:
    date_param = as_of_date.isoformat() if as_of_date else "latest"
    return cached_group_payload(
        market=market,
        name="rankings",
        params=f"limit={limit}:as_of={date_param}",
        compute=lambda: _get_group_rank_service().get_current_rankings(
            db,
            limit=limit,
            market=market,
            calculation_date=as_of_date,
        ),
    )


def _fetch_movers_cached(
    db: Session,
    *,
    market: str,
    period: str,
    limit: int,
    as_of_date: date | None = None,
) -> dict:
    date_param = as_of_date.isoformat() if as_of_date else "latest"
    return cached_group_payload(
        market=market,
        name="movers",
        params=f"period={period}:limit={limit}:as_of={date_param}",
        compute=lambda: _get_group_rank_service().get_rank_movers(
            db,
            period=period,
            limit=limit,
            calculation_date=as_of_date,
            market=market,
        ),
        should_cache=lambda v: bool(v.get("gainers") or v.get("losers")),
    )


def _fetch_rrg_scopes_cached(
    db: Session,
    *,
    market: str,
    scopes: list,
    tail_weeks: int,
    as_of_date: date | None = None,
) -> dict:
    date_param = as_of_date.isoformat() if as_of_date else "latest"
    return cached_group_payload(
        market=market,
        name="rrg_scopes",
        params=f"tail={tail_weeks}:scopes={','.join(scopes)}:as_of={date_param}",
        compute=lambda: _get_rrg_service().get_rrg_scopes(
            db,
            market=market,
            scopes=scopes,
            tail_weeks=tail_weeks,
            as_of_date=as_of_date,
        ),
        should_cache=lambda v: any(_rrg_scope_has_data(v.get(s)) for s in scopes),
    )


def _build_groups_payload(db: Session, *, market: str) -> dict:
    rankings = _fetch_rankings_cached(db, market=market, limit=197)
    movers = _fetch_movers_cached(
        db, market=market, period=DEFAULT_GROUP_PERIOD, limit=10
    )

    if not rankings:
        raise GroupsBootstrapUnavailableError(
            f"No group rankings are available for market {market}."
        )

    ranking_date = rankings[0]["date"]
    metadata = group_snapshot_metadata(db, market=market, rankings=rankings)
    scope = market_scope_tag(market)
    return {
        "rankings": GroupRankingsResponse(
            date=ranking_date,
            total_groups=len(rankings),
            rankings=[GroupRankResponse(**row) for row in rankings],
            **metadata,
            **scope,
        ).model_dump(mode="json"),
        "movers_period": DEFAULT_GROUP_PERIOD,
        "movers": MoversResponse(
            period=movers["period"],
            gainers=[GroupRankResponse(**row) for row in movers.get("gainers", [])],
            losers=[GroupRankResponse(**row) for row in movers.get("losers", [])],
            **metadata,
            **scope,
        ).model_dump(mode="json"),
        "task_controls_enabled": settings.feature_tasks and market == "US",
    }


def _require_task_controls() -> None:
    if not settings.feature_tasks:
        raise HTTPException(
            status_code=403,
            detail="Manual task controls are disabled in desktop mode.",
        )


@router.get("/rankings/current", response_model=GroupRankingsResponse)
def get_current_rankings(
    limit: int = Query(50, ge=1, le=197, description="Number of groups to return"),
    market: str = Query("US", description=MARKET_QUERY_DESCRIPTION),
    as_of_date: date | None = Query(None, description="Optional YYYY-MM-DD snapshot date"),
    db: Session = Depends(get_db)
):
    """
    Get current IBD group rankings sorted by rank (best first).

    Returns the most recent ranking snapshot with rank changes
    for 1 week, 1 month, 3 months, and 6 months.
    """
    normalized_market = _normalize_market_param(market)
    rankings = _fetch_rankings_cached(
        db,
        market=normalized_market,
        limit=limit,
        as_of_date=as_of_date,
    )

    if not rankings:
        raise HTTPException(
            status_code=404,
            detail="No ranking data available. Run a calculation first."
        )

    # Get the date from the first ranking
    ranking_date = rankings[0]['date'] if rankings else None
    metadata = group_snapshot_metadata(
        db,
        market=normalized_market,
        rankings=rankings,
    )

    return GroupRankingsResponse(
        date=ranking_date,
        total_groups=len(rankings),
        rankings=[GroupRankResponse(**r) for r in rankings],
        **metadata,
        **market_scope_tag(normalized_market),
    )


def _build_rrg_response(
    payload: dict,
    *,
    market: str,
    scope: str,
    tail_weeks: int,
    limit: int,
) -> RRGResponse:
    groups = (payload.get("groups") or [])[:limit]
    return RRGResponse(
        date=payload.get("date"),
        market=market,
        scope=scope,
        tail_weeks=tail_weeks,
        total_groups=len(groups),
        groups=groups,
        **market_scope_tag(market),
    )


def _rrg_scope_has_data(payload: dict | None) -> bool:
    return bool((payload or {}).get("groups"))


def _group_detail_response(detail: dict, *, market: str) -> GroupDetailResponse:
    payload = dict(detail)
    scope = market_scope_tag(market)
    payload["market_scope"] = scope["market_scope"]
    payload["scope_reason"] = scope.get("scope_reason")
    return GroupDetailResponse(**payload)


@router.get("/rrg/scopes", response_model=RRGBundleResponse)
def get_rrg_scopes(
    tail_weeks: int = Query(8, ge=2, le=20, description="Number of weekly tail points"),
    limit: int = Query(197, ge=1, le=197, description="Top-N series by rank"),
    market: str = Query("US", description=RRG_MARKET_QUERY_DESCRIPTION),
    as_of_date: date | None = Query(None, description="Optional YYYY-MM-DD snapshot date"),
    db: Session = Depends(get_db),
):
    """Relative Rotation Graph coordinates for all scopes available to a market."""
    normalized_market = _normalize_rrg_market_param(market)
    service = _get_rrg_service()
    requested_scopes = service.available_scopes_for_market(normalized_market)
    scopes = _fetch_rrg_scopes_cached(
        db,
        market=normalized_market,
        scopes=requested_scopes,
        tail_weeks=tail_weeks,
        as_of_date=as_of_date,
    )
    if not any(_rrg_scope_has_data(scopes.get(scope)) for scope in requested_scopes):
        raise HTTPException(
            status_code=404,
            detail=(
                "No RRG data available for this market. "
                "Run a group-ranking backfill first."
            ),
        )

    responses = {
        scope: _build_rrg_response(
            scope_payload,
            market=normalized_market,
            scope=scope,
            tail_weeks=tail_weeks,
            limit=limit,
        )
        for scope, scope_payload in scopes.items()
    }
    available_scopes = [
        scope for scope in requested_scopes
        if responses.get(scope) and responses[scope].total_groups > 0
    ]
    primary_scope = available_scopes[0] if available_scopes else next(iter(responses))

    return RRGBundleResponse(
        date=responses[primary_scope].date,
        market=normalized_market,
        tail_weeks=tail_weeks,
        available_scopes=available_scopes,
        payload=responses,
        **market_scope_tag(normalized_market),
    )


@router.get("/rrg", response_model=RRGResponse)
def get_rrg(
    tail_weeks: int = Query(8, ge=2, le=20, description="Number of weekly tail points"),
    scope: str = Query(
        "groups", pattern="^(groups|sectors)$", description="groups or sectors"
    ),
    limit: int = Query(197, ge=1, le=197, description="Top-N series by rank"),
    market: str = Query("US", description=RRG_MARKET_QUERY_DESCRIPTION),
    as_of_date: date | None = Query(None, description="Optional YYYY-MM-DD snapshot date"),
    db: Session = Depends(get_db),
):
    """Relative Rotation Graph coordinates for IBD groups (or GICS-sector roll-ups).

    Each series carries its current (RS-Ratio, RS-Momentum) point plus a weekly
    tail tracing its path through the Leading/Weakening/Lagging/Improving
    quadrants. Math is computed server-side (see ``services/rrg_service.py``).
    """
    normalized_market = _normalize_rrg_market_param(market)
    service = _get_rrg_service()
    available_scopes = service.available_scopes_for_market(normalized_market)
    if scope not in available_scopes:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported RRG scope '{scope}' for market '{market}'. "
                f"Expected one of: {', '.join(available_scopes)}."
            ),
        )
    payload = service.get_rrg(
        db,
        market=normalized_market,
        scope=scope,
        tail_weeks=tail_weeks,
        as_of_date=as_of_date,
    )

    if not payload.get("groups"):
        raise HTTPException(
            status_code=404,
            detail=(
                "No RRG data available for this market. "
                "Run a group-ranking backfill first."
            ),
        )

    response = _build_rrg_response(
        payload,
        market=normalized_market,
        scope=scope,
        tail_weeks=tail_weeks,
        limit=limit,
    )

    return response


@router.get("/bootstrap", response_model=UISnapshotEnvelope)
def get_groups_bootstrap(
    request: Request,
    market: str = Query("US", description=MARKET_QUERY_DESCRIPTION),
    db: Session = Depends(get_db),
    snapshot_service=Depends(get_ui_snapshot_service),
):
    """Return the published group rankings bootstrap snapshot if available."""
    normalized_market = _normalize_market_param(market)
    if normalized_market == "US":
        snapshot = snapshot_service.get_groups_bootstrap()
        if snapshot is not None and not snapshot.is_stale:
            return etag_json_response(
                request,
                snapshot.envelope_json,
                snapshot.etag,
                cache_control="private, no-cache",
            )

    try:
        payload = _build_groups_payload(db, market=normalized_market)
    except GroupsBootstrapUnavailableError as exc:
        if normalized_market == "US":
            raise HTTPException(
                status_code=404,
                detail="No published groups bootstrap snapshot is available",
            ) from exc
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    source_revision = str(((payload.get("rankings") or {}).get("date")) or "none")
    return UISnapshotEnvelope(
        snapshot_revision=f"groups:{normalized_market}:{source_revision}",
        source_revision=f"{normalized_market}:{source_revision}",
        published_at=datetime.utcnow(),
        is_stale=False,
        payload=payload,
    )


@router.get("/rankings/movers", response_model=MoversResponse)
def get_rank_movers(
    period: str = Query("1w", pattern="^(1w|1m|3m|6m)$", description="Time period"),
    limit: int = Query(20, ge=1, le=50, description="Number of movers per direction"),
    market: str = Query("US", description=MARKET_QUERY_DESCRIPTION),
    as_of_date: date | None = Query(None, description="Optional YYYY-MM-DD snapshot date"),
    db: Session = Depends(get_db)
):
    """
    Get groups with biggest rank changes (up or down) over a period.

    Args:
        period: Time period - '1w' (1 week), '1m' (1 month), '3m' (3 months), '6m' (6 months)
        limit: Number of top gainers/losers to return

    Returns:
        Lists of rank gainers and losers
    """
    normalized_market = _normalize_market_param(market)
    movers = _fetch_movers_cached(
        db,
        market=normalized_market,
        period=period,
        limit=limit,
        as_of_date=as_of_date,
    )

    if not movers.get('gainers') and not movers.get('losers'):
        raise HTTPException(
            status_code=404,
            detail=f"No mover data available for period '{period}'"
        )

    metadata_rows = [*movers.get("gainers", []), *movers.get("losers", [])]
    metadata = group_snapshot_metadata(
        db,
        market=normalized_market,
        rankings=metadata_rows,
    )

    return MoversResponse(
        period=movers['period'],
        gainers=[GroupRankResponse(**g) for g in movers.get('gainers', [])],
        losers=[GroupRankResponse(**loser) for loser in movers.get('losers', [])],
        **metadata,
        **market_scope_tag(normalized_market),
    )


@router.get("/rankings/detail", response_model=GroupDetailResponse)
def get_group_detail(
    group: str = Query(..., description="IBD industry group name"),
    days: int = Query(180, ge=1, le=365, description="Days of history to retrieve"),
    market: str = Query("US", description=MARKET_QUERY_DESCRIPTION),
    db: Session = Depends(get_db)
):
    """
    Get detailed ranking history for a specific industry group.

    Args:
        group: IBD industry group name (as query parameter to handle special characters like slashes)
        days: Number of days of historical data

    Returns:
        Current rank, rank changes, and historical data points
    """
    normalized_market = _normalize_market_param(market)
    service = _get_group_rank_service()
    detail = service.get_group_history(
        db,
        group,
        days=days,
        market=normalized_market,
    )

    if not detail.get('history'):
        raise HTTPException(
            status_code=404,
            detail=f"No data found for industry group '{group}'"
        )

    return _group_detail_response(detail, market=normalized_market)


@router.post("/rankings/calculate", response_model=TaskResponse)
def trigger_calculation(request: CalculationRequest):
    """
    Manually trigger a group ranking calculation.

    Dispatches the calculation to a Celery background task and returns
    a task_id for status polling. The calculation runs asynchronously.
    """
    _require_task_controls()
    # Validate date format if provided
    date_str = None
    if request.calculation_date:
        try:
            datetime.strptime(request.calculation_date, "%Y-%m-%d")
            date_str = request.calculation_date
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid date format '{request.calculation_date}'. Use YYYY-MM-DD"
            )

    # Dispatch to Celery
    try:
        from ...tasks.group_rank_tasks import calculate_daily_group_rankings

        task = calculate_daily_group_rankings.delay(date_str, market="US")
        logger.info(f"Group ranking calculation task dispatched: {task.id}")

        return TaskResponse(
            task_id=task.id,
            status="queued",
            message=f"Calculation task queued for {date_str or 'today'}"
        )

    except Exception as e:
        logger.error(f"Failed to dispatch calculation task: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to queue calculation task: {str(e)}"
        )


@router.get("/rankings/calculate/status/{task_id}", response_model=CalculationStatusResponse)
def get_calculation_status(task_id: str):
    """
    Get the status of a group ranking calculation task.

    Poll this endpoint to check if the calculation is complete.
    """
    _require_task_controls()
    try:
        from celery.result import AsyncResult

        task_result = AsyncResult(task_id)

        if task_result.state == 'PENDING':
            return CalculationStatusResponse(
                task_id=task_id,
                status="queued"
            )
        elif task_result.state == 'STARTED':
            return CalculationStatusResponse(
                task_id=task_id,
                status="running"
            )
        elif task_result.state == 'SUCCESS':
            result = task_result.result
            # Map Celery task result to CalculationResponse
            if result and not result.get('error'):
                return CalculationStatusResponse(
                    task_id=task_id,
                    status="completed",
                    result=CalculationResponse(
                        status="completed",
                        message=f"Successfully ranked {result.get('groups_ranked', 0)} groups",
                        groups_ranked=result.get('groups_ranked'),
                        date=result.get('date')
                    )
                )
            else:
                # Task returned an error dict
                return CalculationStatusResponse(
                    task_id=task_id,
                    status="failed",
                    error=(result or {}).get('error', 'Unknown error'),
                    reason_code=(result or {}).get('reason_code'),
                )
        elif task_result.state == 'FAILURE':
            from ...tasks.group_rank_tasks import GroupRankReasonCode

            return CalculationStatusResponse(
                task_id=task_id,
                status="failed",
                error=str(task_result.result) if task_result.result else "Task failed",
                reason_code=GroupRankReasonCode.UNKNOWN,
            )
        else:
            # Handle other states (RETRY, REVOKED, etc.)
            return CalculationStatusResponse(
                task_id=task_id,
                status="running"
            )

    except Exception as e:
        logger.error(f"Error checking calculation status: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to check task status: {str(e)}"
        )


@router.post("/rankings/backfill")
def trigger_backfill(
    request: BackfillRequest,
):
    """
    Trigger a historical backfill for a date range.

    Dispatches a Celery task that calculates rankings for all trading days
    in the specified range. The task runs asynchronously in the background.

    Args:
        request: Backfill request with start and end dates

    Returns:
        Task information for tracking progress
    """
    _require_task_controls()
    from ...tasks.group_rank_tasks import backfill_group_rankings

    # Validate date format
    try:
        start = datetime.strptime(request.start_date, "%Y-%m-%d").date()
        end = datetime.strptime(request.end_date, "%Y-%m-%d").date()
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format. Use YYYY-MM-DD: {str(e)}"
        )

    # Validate date range
    if start > end:
        raise HTTPException(
            status_code=400,
            detail=f"Start date ({start}) must be before end date ({end})"
        )

    # Limit backfill to 1 year
    max_range = timedelta(days=365)
    if (end - start) > max_range:
        raise HTTPException(
            status_code=400,
            detail="Backfill range cannot exceed 1 year (365 days)"
        )

    # Dispatch to Celery (non-blocking)
    try:
        task = backfill_group_rankings.delay(request.start_date, request.end_date, market="US")
        logger.info(f"Backfill task dispatched: {task.id}")

        return {
            "status": "started",
            "task_id": task.id,
            "message": f"Backfill task started for {request.start_date} to {request.end_date}",
            "start_date": request.start_date,
            "end_date": request.end_date,
        }

    except Exception as e:
        logger.error(f"Failed to dispatch backfill task: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start backfill: {str(e)}"
        )


@router.get("/summary")
def get_rankings_summary(db: Session = Depends(get_db)):
    """
    Get summary statistics for available ranking data.

    Returns information about data coverage and date ranges.
    """
    from sqlalchemy import func

    # This summary endpoint remains US-scoped; market-aware reads use the
    # shared stored Group ranking service above.
    us_only = IBDGroupRank.market == "US"

    total_records = db.query(func.count(IBDGroupRank.id)).filter(us_only).scalar() or 0

    if total_records == 0:
        return {
            "status": "no_data",
            "total_records": 0,
            "total_groups": 0,
            "latest_date": None,
            "earliest_date": None,
        }

    min_date = db.query(func.min(IBDGroupRank.date)).filter(us_only).scalar()
    max_date = db.query(func.max(IBDGroupRank.date)).filter(us_only).scalar()

    unique_groups = db.query(
        func.count(func.distinct(IBDGroupRank.industry_group))
    ).filter(us_only).scalar()

    latest_count = db.query(func.count(IBDGroupRank.id)).filter(
        IBDGroupRank.date == max_date,
        us_only,
    ).scalar()

    return {
        "status": "ok",
        "total_records": total_records,
        "total_groups": unique_groups,
        "groups_in_latest": latest_count,
        "latest_date": max_date.isoformat() if max_date else None,
        "earliest_date": min_date.isoformat() if min_date else None,
    }


@router.get("/rankings/gaps")
def get_ranking_gaps(
    max_days: int = Query(365, ge=30, le=365, description="Days to look back for gaps"),
    db: Session = Depends(get_db)
):
    """
    Check for gaps in ranking data without triggering a fill.

    Returns a list of missing trading dates in the specified lookback period.
    Useful for diagnosing data completeness before running a backfill.

    Args:
        max_days: Number of days to look back (default: 365, max: 365)

    Returns:
        Gap statistics and list of missing dates (limited to first 50)
    """
    service = get_group_rank_service()

    missing_dates = service.find_missing_dates(db, lookback_days=max_days)

    return {
        "lookback_days": max_days,
        "gaps_found": len(missing_dates),
        "missing_dates": [d.isoformat() for d in missing_dates[:50]],
        "truncated": len(missing_dates) > 50,
        "oldest_gap": missing_dates[0].isoformat() if missing_dates else None,
        "newest_gap": missing_dates[-1].isoformat() if missing_dates else None,
    }


@router.post("/rankings/gapfill")
def trigger_gapfill(
    max_days: int = Query(365, ge=30, le=365, description="Days to look back for gaps"),
):
    """
    Trigger gap-fill to detect and fill missing ranking dates.

    Dispatches a Celery task that scans the specified lookback period
    for missing trading days and calculates rankings for them.

    Args:
        max_days: Number of days to look back (default: 365, max: 365)

    Returns:
        Task information for tracking progress
    """
    from ...tasks.group_rank_tasks import gapfill_group_rankings

    try:
        # Dispatch as Celery task
        task = gapfill_group_rankings.delay(max_days=max_days, market="US")
        logger.info(f"Gap-fill task dispatched: {task.id}")

        return {
            "status": "started",
            "task_id": task.id,
            "message": f"Gap-fill task started, looking back {max_days} days",
        }

    except Exception as e:
        logger.error(f"Failed to dispatch gap-fill task: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to start gap-fill: {str(e)}"
        )

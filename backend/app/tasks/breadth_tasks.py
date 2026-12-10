"""
Celery tasks for market breadth calculations.

Provides background tasks for:
- Daily breadth calculation after market close
- Historical backfill of breadth data
- On-demand breadth calculation

Breadth tasks mutate market-derived data and therefore use the
market workload lease to avoid same-market overlap with scans.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from datetime import datetime, date, timedelta
import time

from celery.exceptions import SoftTimeLimitExceeded

from ..celery_app import celery_app
from ..database import SessionLocal
from ..services.breadth_calculator_service import BreadthCalculatorService
from ..services.daily_breadth_runner import (
    DailyBreadthDependencies,
    DailyBreadthRequest,
    IncompleteDailyBreadth,
    run_daily_breadth,
)
from ..services.derived_data_execution_policy import (
    resolve_derived_data_execution_policy,
)
from ..services.market_activity_service import (
    mark_market_activity_completed,
    mark_market_activity_failed,
    mark_market_activity_started,
)
from ..config import settings
from .date_resolution import resolve_task_target_date
from .process_memory import release_process_memory
from .workload_coordination import serialized_market_workload
from ..wiring.bootstrap import get_market_calendar_service, get_price_cache

logger = logging.getLogger(__name__)
TRANSIENT_TASK_EXCEPTIONS = (ConnectionError, TimeoutError, OSError)
_ALLOW_SAME_DAY_BREADTH_WARMUP_BYPASS: ContextVar[bool] = ContextVar(
    "allow_same_day_breadth_warmup_bypass",
    default=False,
)


@contextmanager
def allow_same_day_breadth_warmup_bypass():
    """Allow same-day cache-only breadth runs without warmup metadata in-process."""
    token = _ALLOW_SAME_DAY_BREADTH_WARMUP_BYPASS.set(True)
    try:
        yield
    finally:
        _ALLOW_SAME_DAY_BREADTH_WARMUP_BYPASS.reset(token)


def _retry_transient_failure(task, task_name: str, exc: Exception) -> None:
    retries = getattr(getattr(task, "request", None), "retries", 0) or 0
    countdown = min(60 * (2 ** retries), 600)
    logger.warning(
        "Transient error in %s: %s. Retrying in %ss (attempt %s/2).",
        task_name,
        exc,
        countdown,
        retries + 1,
    )
    raise task.retry(exc=exc, countdown=countdown, max_retries=2)


def _mark_market_activity_failed_safely(db, **kwargs) -> None:
    try:
        mark_market_activity_failed(db, **kwargs)
    except Exception:
        logger.warning(
            "Failed to publish market activity failure for breadth task",
            extra={
                "market": kwargs.get("market"),
                "stage_key": kwargs.get("stage_key"),
                "task_id": kwargs.get("task_id"),
            },
            exc_info=True,
        )


def _daily_breadth_dependencies(
    calculator: BreadthCalculatorService,
) -> DailyBreadthDependencies:
    from ..services.ui_snapshot_service import safe_publish_breadth_bootstrap

    return DailyBreadthDependencies(
        calculator=calculator,
        publish_snapshot=safe_publish_breadth_bootstrap,
    )


def _run_daily_breadth_response(
    db,
    request: DailyBreadthRequest,
    dependencies: DailyBreadthDependencies,
) -> dict:
    try:
        outcome = run_daily_breadth(db, request, dependencies)
    except IncompleteDailyBreadth as exc:
        logger.error("Refusing to publish daily breadth: %s", exc)
        error_result = {
            "error": str(exc),
            "date": request.calculation_date.isoformat(),
            "timestamp": datetime.now().isoformat(),
            "cache_only": True,
            "metrics": exc.coverage.to_daily_dict(),
        }
        request.policy.annotate_response(error_result)
        if request.policy.response_cache_policy is not None:
            error_result["cache_diagnostics"] = (
                exc.coverage.to_daily_dict()
            )
        return error_result
    return outcome.to_task_result(request.policy)


def _generate_trading_dates(
    start: date, end: date, *, market: str = "US",
) -> tuple[list[date], int]:
    """Return trading dates in chronological order and the skipped non-trading-day count."""
    calendar_service = get_market_calendar_service()
    current_date = start
    trading_dates: list[date] = []
    skipped_non_trading_days = 0

    while current_date <= end:
        if calendar_service.is_trading_day(market, current_date):
            trading_dates.append(current_date)
        else:
            skipped_non_trading_days += 1
        current_date += timedelta(days=1)

    return trading_dates, skipped_non_trading_days


@celery_app.task(bind=True, name='app.tasks.breadth_tasks.calculate_daily_breadth')
@serialized_market_workload('calculate_daily_breadth')
def calculate_daily_breadth(
    self,
    calculation_date: str | None = None,
    force_cache_only: bool = False,
    refresh_guarded_cache_only: bool = False,
    market: str | None = None,
    execution_policy: str | None = None,
):
    """
    Calculate and store daily market breadth indicators.

    This task calculates 13 breadth indicators for all active stocks
    in the universe and stores them in the database.

    Args:
        calculation_date: Optional YYYY-MM-DD string for backfill
                         (defaults to today)

    Returns:
        Dict with calculation results and metadata:
        {
            'date': str,
            'indicators': {all 13 breadth metrics},
            'total_stocks_scanned': int,
            'calculation_duration_seconds': float,
            'timestamp': str
        }
    """
    effective_market = (market or "US").upper()
    logger.info("=" * 60)
    logger.info("TASK: Calculate Daily Market Breadth (%s)", effective_market)

    calendar_service = get_market_calendar_service()
    today_local = calendar_service.market_now(effective_market).date()
    if calculation_date:
        try:
            calc_date = datetime.strptime(calculation_date, '%Y-%m-%d').date()
            logger.info(f"Calculating breadth for: {calc_date}")
        except ValueError as e:
            logger.error(f"Invalid date format: {calculation_date}. Use YYYY-MM-DD")
            return {'error': 'Invalid date format', 'timestamp': datetime.now().isoformat()}
    else:
        calc_date = today_local

        if not calendar_service.is_trading_day(effective_market, calc_date):
            logger.warning(
                "Today (%s) is not a trading day for %s. Skipping.",
                calc_date, effective_market,
            )
            return {
                'skipped': True,
                'reason': f'{calc_date} is not a trading day',
                'date': calc_date.strftime('%Y-%m-%d'),
                'timestamp': datetime.now().isoformat()
            }

        logger.info(f"Calculating breadth for today ({effective_market}): {calc_date}")

    logger.info("=" * 60)

    db = SessionLocal()
    policy = None

    try:
        calculator = BreadthCalculatorService(db, get_price_cache(), market=effective_market)
        policy = resolve_derived_data_execution_policy(
            execution_policy=execution_policy,
            force_cache_only=force_cache_only,
            refresh_guarded_cache_only=refresh_guarded_cache_only,
            target_date=calc_date,
            current_date=today_local,
            allow_same_day_warmup_bypass=(
                _ALLOW_SAME_DAY_BREADTH_WARMUP_BYPASS.get()
            ),
        )
        request = DailyBreadthRequest(
            calculation_date=calc_date,
            market=effective_market,
            policy=policy,
        )
        return _run_daily_breadth_response(
            db,
            request,
            _daily_breadth_dependencies(calculator),
        )

    except Exception as e:
        db.rollback()
        logger.error(f"✗ Error in calculate_daily_breadth task: {e}", exc_info=True)
        logger.info("=" * 60)
        error_result = {
            'error': str(e),
            'date': calc_date.strftime('%Y-%m-%d') if calc_date else None,
            'timestamp': datetime.now().isoformat()
        }
        if policy is not None:
            policy.annotate_response(error_result)
        return error_result

    finally:
        db.close()
        release_process_memory()


@celery_app.task(
    bind=True,
    name='app.tasks.breadth_tasks.calculate_market_exposure',
)
@serialized_market_workload('calculate_market_exposure')
def calculate_market_exposure(self, market: str | None = None, calculation_date: str | None = None,
                              activity_lifecycle: str | None = None):
    """Compute + store one MarketExposure row for the market.

    Defaults to the market's last completed trading day (or ``calculation_date``).
    Reads the index OHLCV + breadth the upstream pipeline steps already produced
    and blends them into the recommended-exposure score. Mirrors
    ``calculate_daily_breadth``'s session/commit/publish shape. Must be called
    with ``market=`` keyword (the workload decorator reads kwargs).

    ``activity_lifecycle`` is accepted because the bootstrap orchestrator injects
    it into every stage's kwargs uniformly; exposure does not emit activity
    events, so it is unused here.
    """
    from ..services.market_exposure_service import refresh_market_exposure_for_date

    effective_market = (market or "US").upper()
    calendar_service = get_market_calendar_service()
    if calculation_date:
        try:
            calc_date = datetime.strptime(calculation_date, '%Y-%m-%d').date()
        except ValueError:
            logger.error("Invalid date format: %s. Use YYYY-MM-DD", calculation_date)
            return {'error': 'Invalid date format', 'timestamp': datetime.now().isoformat()}
    else:
        calc_date = calendar_service.last_completed_trading_day(effective_market)

    logger.info("TASK: Calculate Market Exposure (%s) for %s", effective_market, calc_date)

    db = SessionLocal()
    try:
        result = refresh_market_exposure_for_date(db, effective_market, calc_date)
        if result.get('error'):
            logger.error("✗ Market exposure not stored for %s: %s", effective_market, result['error'])
            return result

        history_seed = result.get('history_seed')
        if isinstance(history_seed, dict) and history_seed.get('error'):
            logger.warning("Exposure history seed skipped for %s: %s", effective_market, history_seed['error'])
        elif isinstance(history_seed, dict) and history_seed.get('seeded'):
            logger.info("Seeded %d historical exposure rows for %s", history_seed['seeded'], effective_market)

        try:
            from ..services.ui_snapshot_service import safe_publish_breadth_bootstrap

            safe_publish_breadth_bootstrap(effective_market)
        except Exception as snapshot_error:
            logger.warning("Exposure snapshot publish failed: %s", snapshot_error)

        logger.info(
            "✓ Exposure stored for %s %s: score=%s stance=%s",
            effective_market, calc_date, result['exposure_score'], result['stance'],
        )
        return {
            'market': effective_market,
            'date': calc_date.isoformat(),
            'exposure_score': result['exposure_score'],
            'stance': result['stance'],
            'distribution_day_count': result['distribution_day_count'],
            'timestamp': datetime.now().isoformat(),
        }
    except Exception as e:
        db.rollback()
        logger.error("✗ Error in calculate_market_exposure task: %s", e, exc_info=True)
        return {'error': str(e), 'date': calc_date.isoformat(), 'timestamp': datetime.now().isoformat()}
    finally:
        db.close()


@celery_app.task(bind=True, name='app.tasks.breadth_tasks.backfill_market_exposure')
@serialized_market_workload('backfill_market_exposure')
def backfill_market_exposure(self, start_date: str, end_date: str, market: str = "US"):
    """Backfill MarketExposure rows over an explicit date range (manual gap-fill).

    Thin wrapper around the service's backfill_exposure, which is also used by
    the daily self-heal — one backfill implementation, two callers.
    """
    from ..services.market_exposure_service import backfill_exposure

    effective_market = (market or "US").upper()
    try:
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()
    except ValueError as e:
        return {'error': f'Invalid date format. Use YYYY-MM-DD: {e}', 'timestamp': datetime.now().isoformat()}
    if start > end:
        return {'error': 'Invalid date range: start_date > end_date', 'timestamp': datetime.now().isoformat()}

    logger.info("TASK: Backfill Market Exposure (%s): %s -> %s", effective_market, start, end)
    db = SessionLocal()
    try:
        result = backfill_exposure(db, effective_market, start, end)
        return {
            'market': effective_market,
            'start_date': start_date,
            'end_date': end_date,
            **result,
            'timestamp': datetime.now().isoformat(),
        }
    finally:
        db.close()


@celery_app.task(bind=True, name='app.tasks.breadth_tasks.backfill_breadth_data')
@serialized_market_workload('backfill_breadth_data')
def backfill_breadth_data(self, start_date: str, end_date: str, market: str = "US"):
    """
    Backfill market breadth data for historical date range.

    Processes each date in the range and calculates breadth indicators.
    Useful for populating historical data or filling gaps.

    Args:
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format

    Returns:
        Dict with backfill statistics:
        {
            'start_date': str,
            'end_date': str,
            'total_days_processed': int,
            'successful': int,
            'failed': int,
            'skipped_weekends': int,
            'total_duration_seconds': float,
            'timestamp': str
        }
    """
    logger.info("=" * 60)
    logger.info("TASK: Backfill Market Breadth Data")
    logger.info(f"Date range: {start_date} to {end_date}")
    logger.info("=" * 60)

    try:
        # Parse dates
        start = datetime.strptime(start_date, '%Y-%m-%d').date()
        end = datetime.strptime(end_date, '%Y-%m-%d').date()

        if start > end:
            logger.error("Start date must be before end date")
            return {
                'error': 'Invalid date range: start_date > end_date',
                'timestamp': datetime.now().isoformat()
            }

    except ValueError as e:
        logger.error(f"Invalid date format: {e}")
        return {
            'error': f'Invalid date format. Use YYYY-MM-DD: {e}',
            'timestamp': datetime.now().isoformat()
        }

    trading_dates, skipped_non_trading_days = _generate_trading_dates(
        start, end, market=(market or "US").upper(),
    )

    logger.info(f"Generated {len(trading_dates)} trading days to process")
    logger.info(f"Skipped {skipped_non_trading_days} non-trading days")

    db = SessionLocal()
    start_time = time.time()

    try:
        calculator = BreadthCalculatorService(
            db, get_price_cache(), market=(market or "US").upper(),
        )
        result = calculator.backfill_range(start, end, trading_dates=trading_dates)
        total_duration = time.time() - start_time

    except Exception as e:
        db.rollback()
        logger.error(f"Error during breadth backfill: {e}", exc_info=True)
        return {
            'error': str(e),
            'start_date': start_date,
            'end_date': end_date,
            'timestamp': datetime.now().isoformat(),
        }
    finally:
        db.close()

    logger.info("=" * 60)
    logger.info("Backfill Complete!")
    logger.info(f"Total days processed: {result['total_dates']}")
    logger.info(f"Successful: {result['processed']}")
    logger.info(f"Failed: {result['errors']}")
    logger.info(f"Skipped non-trading days: {skipped_non_trading_days}")
    logger.info(f"Total duration: {total_duration:.2f}s")
    logger.info(f"Average per day: {total_duration / max(result['total_dates'], 1):.2f}s")
    logger.info("=" * 60)

    try:
        from ..services.ui_snapshot_service import safe_publish_breadth_bootstrap

        safe_publish_breadth_bootstrap((market or "US").upper())
    except Exception as snapshot_error:
        logger.warning("Breadth snapshot publish failed after backfill: %s", snapshot_error)

    return {
        'start_date': start_date,
        'end_date': end_date,
        'total_days_processed': result['total_dates'],
        'successful': result['processed'],
        'failed': result['errors'],
        'skipped_weekends': skipped_non_trading_days,
        'skipped_non_trading_days': skipped_non_trading_days,
        'failed_dates': result['error_dates'][:10],  # Only return first 10 failures
        'total_duration_seconds': round(total_duration, 2),
        'avg_duration_per_day': round(total_duration / max(result['total_dates'], 1), 2),
        'timestamp': datetime.now().isoformat()
    }


def _fill_breadth_gaps(
    calculator: BreadthCalculatorService,
    *,
    max_gap_days: int,
    target_date,
    policy,
) -> dict:
    logger.info(f"Checking for gaps in last {max_gap_days} days...")
    missing_dates = calculator.find_missing_dates(
        lookback_days=max_gap_days,
        end_date=target_date,
    )
    if not missing_dates:
        logger.info("No missing dates found - breadth data is complete")
        return {
            'total_dates': 0,
            'processed': 0,
            'errors': 0,
            'message': 'No gaps detected'
        }

    logger.info(f"Found {len(missing_dates)} missing breadth dates")
    logger.info(f"Date range: {missing_dates[0]} to {missing_dates[-1]}")
    gap_stats = calculator.fill_gaps(missing_dates, policy=policy)
    logger.info(
        f"✓ Gap-fill complete: {gap_stats['processed']} dates filled, "
        f"{gap_stats['errors']} errors, "
        f"{gap_stats.get('unavailable', 0)} unavailable"
    )
    return gap_stats


@celery_app.task(
    bind=True,
    name='app.tasks.breadth_tasks.calculate_daily_breadth_with_gapfill',
    soft_time_limit=3600,
    max_retries=2,
)
@serialized_market_workload('calculate_daily_breadth_with_gapfill')
def calculate_daily_breadth_with_gapfill(
    self,
    max_gap_days: int | None = None,
    market: str | None = None,
    activity_lifecycle: str | None = None,
    calculation_date: str | None = None,
    refresh_guarded_cache_only: bool = False,
    execution_policy: str | None = None,
):
    """
    Calculate daily breadth with automatic gap detection and filling.

    This wrapper task:
    1. Detects missing trading days in the lookback window
    2. Fills gaps (oldest to newest) to ensure ratio accuracy
    3. Calculates today's breadth

    Args:
        max_gap_days: Maximum days to look back for gaps (default from settings)

    Returns:
        Dict with gap-fill stats and today's breadth calculation:
        {
            'gap_fill': {stats about gap filling},
            'today': {today's breadth calculation result},
            'timestamp': str
        }
    """
    from .market_queues import market_tag, log_extra, normalize_market
    from ..services.runtime_preferences_service import is_market_enabled_now
    _log_extra = log_extra(market)
    effective_market = normalize_market(market) if market is not None else "US"
    activity_lifecycle = activity_lifecycle or "daily_refresh"
    logger.info("=" * 60)
    logger.info(
        "TASK: Calculate Daily Market Breadth (with Gap-Fill) %s", market_tag(market),
        extra=_log_extra,
    )
    logger.info("=" * 60)
    if market is not None and not is_market_enabled_now(normalize_market(market)):
        logger.info("Skipping breadth calculation for disabled market %s", market, extra=_log_extra)
        return {
            'status': 'skipped',
            'reason': f'market {effective_market} is disabled in local runtime preferences',
            'market': effective_market,
            'timestamp': datetime.now().isoformat(),
        }
    # Use config value if not specified
    if max_gap_days is None:
        max_gap_days = settings.breadth_gapfill_max_days

    db = SessionLocal()
    start_time = time.time()

    result = {
        'gap_fill': None,
        'today': None,
        'timestamp': datetime.now().isoformat()
    }
    policy = None
    try:
        mark_market_activity_started(
            db,
            market=effective_market,
            stage_key="breadth",
            lifecycle=activity_lifecycle,
            task_name=getattr(self, "name", "calculate_daily_breadth_with_gapfill"),
            task_id=getattr(getattr(self, "request", None), "id", None),
            message="Calculating market breadth",
        )
        calculator = BreadthCalculatorService(db, get_price_cache(), market=effective_market)
        calendar_service = get_market_calendar_service()
        resolved_date = resolve_task_target_date(
            calculation_date,
            market=effective_market,
            calendar_service=calendar_service,
        )
        target_date = resolved_date.target_date
        current_date = calendar_service.market_now(effective_market).date()
        policy = resolve_derived_data_execution_policy(
            execution_policy=execution_policy,
            refresh_guarded_cache_only=refresh_guarded_cache_only,
            target_date=target_date,
            current_date=current_date,
        )
        gap_policy = policy.for_gap_fill()
        policy.annotate_response(result)

        # Step 1: Check if gap-fill is enabled
        if settings.breadth_gapfill_enabled:
            try:
                result['gap_fill'] = _fill_breadth_gaps(
                    calculator,
                    max_gap_days=max_gap_days,
                    target_date=target_date,
                    policy=gap_policy,
                )
            except SoftTimeLimitExceeded:
                raise
            except Exception as gap_error:
                # History is best-effort context for the target date. A
                # failure here must not cost the target date's breadth; the
                # next run retries the gaps.
                db.rollback()
                logger.error(
                    "Breadth gap-fill failed for %s; continuing with %s: %s",
                    effective_market,
                    target_date,
                    gap_error,
                    exc_info=True,
                )
                result['gap_fill'] = {
                    'status': 'failed',
                    'error': str(gap_error),
                }
            # Rows written while an earlier session was missing (e.g. after a
            # failed gap-fill) computed their rolling ratios over a window that
            # skipped it. Recompute the lookback window from stored counts on
            # every run, independent of gap detection, so a failed or
            # interrupted repair is simply retried by the next run.
            try:
                result['ratio_refresh'] = {
                    'rows_changed': calculator.refresh_ratios_between(
                        target_date - timedelta(days=max_gap_days + 1),
                        target_date,
                    ),
                }
            except SoftTimeLimitExceeded:
                raise
            except Exception as refresh_error:
                db.rollback()
                logger.error(
                    "Breadth ratio refresh failed for %s; retried next run: %s",
                    effective_market,
                    refresh_error,
                    exc_info=True,
                )
                result['ratio_refresh'] = {
                    'status': 'failed',
                    'error': str(refresh_error),
                }
        else:
            logger.info("Gap-fill disabled in settings, skipping gap detection")
            result['gap_fill'] = {'message': 'Gap-fill disabled'}

        # Step 2: Calculate today's breadth (only if it's a trading day for this market)
        if calendar_service.is_trading_day(effective_market, target_date):
            logger.info(
                "Calculating breadth for %s (%s)...",
                effective_market,
                target_date,
            )
            today_result = _run_daily_breadth_response(
                db,
                DailyBreadthRequest(
                    calculation_date=target_date,
                    market=effective_market,
                    policy=policy,
                ),
                _daily_breadth_dependencies(calculator),
            )
            result['today'] = today_result
            if isinstance(today_result, dict) and today_result.get("error"):
                raise RuntimeError(
                    f"Daily breadth calculation failed: {today_result['error']}"
                )
        else:
            last_trading = calendar_service.last_completed_trading_day(effective_market)
            logger.info(
                "Today (%s) is not a trading day for %s. Skipping.",
                target_date, effective_market,
            )
            result['today'] = {
                'skipped': True,
                'reason': f'{target_date} is not a trading day for {effective_market}',
                'last_trading_day': last_trading.strftime('%Y-%m-%d'),
                'date': target_date.strftime('%Y-%m-%d'),
                'timestamp': datetime.now().isoformat()
            }

        # Calculate total duration
        total_duration = time.time() - start_time

        logger.info("=" * 60)
        logger.info(f"✓ Breadth calculation complete in {total_duration:.2f}s")
        if result['gap_fill'] and result['gap_fill'].get('processed', 0) > 0:
            logger.info(f"  Gap-filled dates: {result['gap_fill']['processed']}")
        logger.info(f"  Today's result: {result['today'].get('date', 'N/A')}")
        logger.info("=" * 60)

        result['total_duration_seconds'] = round(total_duration, 2)
        mark_market_activity_completed(
            db,
            market=effective_market,
            stage_key="breadth",
            lifecycle=activity_lifecycle,
            task_name=getattr(self, "name", "calculate_daily_breadth_with_gapfill"),
            task_id=getattr(getattr(self, "request", None), "id", None),
            message="Breadth calculation completed",
        )

        return result

    except SoftTimeLimitExceeded:
        db.rollback()
        logger.error("Soft time limit exceeded in calculate_daily_breadth_with_gapfill", exc_info=True)
        _mark_market_activity_failed_safely(
            db,
            market=effective_market,
            stage_key="breadth",
            lifecycle=activity_lifecycle,
            task_name=getattr(self, "name", "calculate_daily_breadth_with_gapfill"),
            task_id=getattr(getattr(self, "request", None), "id", None),
            message="Soft time limit exceeded",
        )
        raise
    except TRANSIENT_TASK_EXCEPTIONS as e:
        db.rollback()
        _mark_market_activity_failed_safely(
            db,
            market=effective_market,
            stage_key="breadth",
            lifecycle=activity_lifecycle,
            task_name=getattr(self, "name", "calculate_daily_breadth_with_gapfill"),
            task_id=getattr(getattr(self, "request", None), "id", None),
            message=str(e),
        )
        _retry_transient_failure(self, "calculate_daily_breadth_with_gapfill", e)
    except Exception as e:
        logger.error(f"✗ Error in calculate_daily_breadth_with_gapfill: {e}", exc_info=True)
        logger.info("=" * 60)
        _mark_market_activity_failed_safely(
            db,
            market=effective_market,
            stage_key="breadth",
            lifecycle=activity_lifecycle,
            task_name=getattr(self, "name", "calculate_daily_breadth_with_gapfill"),
            task_id=getattr(getattr(self, "request", None), "id", None),
            message=str(e),
        )
        error_result = {
            'error': str(e),
            'gap_fill': result.get('gap_fill'),
            'today': result.get('today'),
            'timestamp': datetime.now().isoformat()
        }
        if policy is not None:
            policy.annotate_response(error_result)
        return error_result

    finally:
        db.close()
        release_process_memory()

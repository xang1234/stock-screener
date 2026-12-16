"""
Celery configuration for background task processing.

Handles async bulk scanning of stocks and cache warming.
"""
import gc
import logging
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# Disable MPS/Metal before any PyTorch imports to avoid fork() issues on macOS
# Must be set at the very start before any libraries that use PyTorch are imported
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Disable macOS Objective-C fork safety check
# Keeps worker startup stable for libraries that initialize Objective-C runtime
# after Celery forks worker processes.
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'

from celery import Celery
from celery.schedules import crontab
from celery.signals import (
    celeryd_init,
    task_postrun,
    task_prerun,
    worker_init,
    worker_process_init,
    worker_ready,
    worker_shutting_down,
)
from .config import settings


def _offset_schedule(hour: int, minute: int, offset_minutes: int) -> tuple[int, int]:
    """Compute (hour, minute) with proper carry when offset pushes minute past 59."""
    total_minutes = minute + offset_minutes
    return (hour + total_minutes // 60) % 24, total_minutes % 60


def _social_refresh_hour_expression(interval_hours: int) -> str:
    return ",".join(str(hour) for hour in range(0, 24, interval_hours))


_IBD_CLASSIFICATION_SYNC_SCHEDULES_ET: dict[str, tuple[int, int, int]] = {
    # day_of_week, hour, minute in America/New_York. The crontabs below use a
    # fixed ET schedule context so these remain aligned with the GitHub
    # classifier slots even when CELERY_TIMEZONE is configured differently.
    "US": (0, 6, 30),
    "JP": (0, 6, 30),
    "IN": (0, 6, 30),
    "HK": (0, 6, 30),
    "KR": (0, 6, 30),
    "TW": (0, 9, 30),
    "CN": (0, 12, 30),
    "CA": (0, 15, 30),
    "DE": (0, 18, 30),
    "SG": (0, 21, 30),
    "AU": (1, 0, 30),
    "MY": (1, 3, 30),
}


def _ibd_classification_sync_schedule_for_market(market: str) -> tuple[int, int, int]:
    """Return the ET live-sync schedule tuple for a supported market."""
    normalized = market.strip().upper()
    try:
        return _IBD_CLASSIFICATION_SYNC_SCHEDULES_ET[normalized]
    except KeyError as exc:
        raise ValueError(
            f"No weekly IBD classification sync schedule for {normalized}"
        ) from exc


_TASK_MODULES = [
    'app.tasks.scan_tasks',
    'app.tasks.cache_tasks',  # Cache warming tasks
    'app.tasks.breadth_tasks',  # Market breadth tasks
    'app.tasks.fundamentals_tasks',  # Fundamental data caching tasks
    'app.tasks.group_rank_tasks',  # IBD group ranking tasks
    'app.tasks.group_history_tasks',  # Group history bootstrap and repair
    'app.tasks.market_rs_tasks',  # Canonical Market RS snapshot tasks
    'app.tasks.industry_tasks',  # Tracked IBD industry reference loading
    'app.tasks.theme_discovery_tasks',  # Theme discovery pipeline tasks
    'app.tasks.economic_taxonomy_tasks',  # Global Economic Taxonomy runtime
    'app.tasks.company_exposure_tasks',  # Company exposure research (own queue)
    'app.tasks.live_attachment_tasks',
    'app.tasks.theme_intelligence_tasks',
    'app.tasks.universe_tasks',  # Stock universe management tasks
    'app.tasks.daily_market_pipeline_tasks',  # Per-market daily refresh + scan pipeline
    'app.tasks.runtime_bootstrap_tasks',  # Local-default first-run bootstrap orchestration
    'app.tasks.static_export_tasks',  # Scheduled static-data bundle export
    'app.tasks.task_history_tasks',  # Closes runs no task signal reported
    'app.tasks.factor_returns_tasks',  # Weekly Ken French factor download
    'app.tasks.feature_run_retention_tasks',  # Weekly feature run cleanup and compaction
    'app.tasks.social_run_retention_tasks',  # Weekly failed social run cleanup
    'app.interfaces.tasks.feature_store_tasks',  # Daily feature snapshot
    'app.interfaces.tasks.options_analytics_tasks',  # US options follow-on
    'app.interfaces.tasks.cot_tasks',  # Global CFTC positioning refresh
    'app.interfaces.tasks.social_signal_tasks',  # Social collection/analysis
]

# CELERY_TASK_PROFILE narrows a Compose worker to the task modules whose tasks
# can reach the queues it consumes, so it never imports the rest (litellm, the
# theme pipeline, scanners). Unset imports every module, as start_celery.sh
# and the tests do. Beat sends every entry by name and needs none; see
# test_market_worker_config.py for the queue coverage these lists must keep.
_TASK_PROFILES = {
    'general': [
        'app.tasks.scan_tasks',
        'app.tasks.cache_tasks',
        'app.tasks.breadth_tasks',
        'app.tasks.fundamentals_tasks',
        'app.tasks.group_history_tasks',
        'app.tasks.theme_discovery_tasks',
        'app.tasks.economic_taxonomy_tasks',
        'app.tasks.live_attachment_tasks',
        'app.tasks.theme_intelligence_tasks',
        'app.tasks.daily_market_pipeline_tasks',
        'app.tasks.runtime_bootstrap_tasks',
        'app.tasks.static_export_tasks',
        'app.tasks.task_history_tasks',
        'app.tasks.feature_run_retention_tasks',
        'app.tasks.social_run_retention_tasks',
    ],
    'datafetch': [
        'app.tasks.cache_tasks',
        'app.tasks.fundamentals_tasks',
        'app.tasks.universe_tasks',
        'app.tasks.daily_market_pipeline_tasks',
        'app.tasks.theme_intelligence_tasks',
        'app.tasks.factor_returns_tasks',
        'app.interfaces.tasks.options_analytics_tasks',
        'app.interfaces.tasks.cot_tasks',
    ],
    'marketjobs': [
        'app.tasks.breadth_tasks',
        'app.tasks.group_rank_tasks',
        'app.tasks.group_history_tasks',
        'app.tasks.market_rs_tasks',
        'app.tasks.industry_tasks',
        'app.tasks.daily_market_pipeline_tasks',
        'app.interfaces.tasks.feature_store_tasks',
    ],
    'userscans': ['app.tasks.scan_tasks'],
    'social': ['app.interfaces.tasks.social_signal_tasks'],
    'exposure': ['app.tasks.company_exposure_tasks'],
    'beat': [],
}


def _task_modules_for_profile(profile: str | None) -> list[str]:
    name = (profile or '').strip().lower()
    if not name:
        return _TASK_MODULES
    if name not in _TASK_PROFILES:
        raise ValueError(
            f"Unknown CELERY_TASK_PROFILE {profile!r}; expected one of {sorted(_TASK_PROFILES)}"
        )
    return _TASK_PROFILES[name]


# Create Celery application instance
celery_app = Celery(
    "stock_scanner",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=_task_modules_for_profile(os.environ.get('CELERY_TASK_PROFILE')),
)
# Celery(...) only makes this app current on the thread that built it. FastAPI runs
# `def` handlers in a threadpool, so a bare AsyncResult there would otherwise fall
# back to a throwaway Celery('default') with no result backend.
celery_app.set_default()
celery_app.loader.override_backends = {
    **celery_app.loader.override_backends,
    "redis": "app.celery_redis_backend:RetryableRedisBackend",
    "rediss": "app.celery_redis_backend:RetryableRedisBackend",
}

# Configure Celery
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone=settings.celery_timezone,
    enable_utc=True,
    task_track_started=True,  # Track when tasks start
    task_time_limit=86400,  # 24 hours max per task (for very large scans like 9650 stocks)
    task_soft_time_limit=82800,  # Soft limit at 23 hours
    worker_prefetch_multiplier=1,  # Don't prefetch tasks
    broker_connection_retry_on_startup=True,  # Retry connecting to broker on startup
    result_backend_always_retry=True,
    result_backend_base_sleep_between_retries_ms=100,
    result_backend_max_sleep_between_retries_ms=5000,
    result_backend_max_retries=120,
    result_backend_transport_options={
        'retry_policy': {
            'max_retries': 120,
            'interval_start': 0.2,
            'interval_step': 0.5,
            'interval_max': 5.0,
        },
    },
)

_logger = logging.getLogger(__name__)
_STARTUP_STALE_HEARTBEAT_SECONDS = 30 * 60
_IBD_CLASSIFICATION_SYNC_ZONE = ZoneInfo("America/New_York")


class _FixedTimezoneScheduleApp:
    """Minimal app context for crontabs that must run in a fixed timezone."""

    timezone = _IBD_CLASSIFICATION_SYNC_ZONE

    @property
    def conf(self):
        """Reuse the main Celery config for UTC and cron-deadline settings."""
        return celery_app.conf

    def now(self) -> datetime:
        """Return current time in the fixed timezone for schedule evaluation."""
        return datetime.now(self.timezone)


_IBD_CLASSIFICATION_SYNC_SCHEDULE_APP = _FixedTimezoneScheduleApp()


def _ensure_worker_runtime_services(*, force_rebuild: bool = False):
    """Create/bind process-scoped runtime services for this Celery worker process."""
    runtime_pid = getattr(celery_app, "runtime_services_pid", None)
    current_pid = os.getpid()
    pid_changed = runtime_pid is not None and runtime_pid != current_pid
    should_force_rebuild = force_rebuild or pid_changed
    from .wiring.bootstrap import initialize_process_runtime_services

    runtime_services = initialize_process_runtime_services(force=should_force_rebuild)
    celery_app.runtime_services = runtime_services
    celery_app.runtime_services_pid = current_pid
    return runtime_services


def _startup_heartbeat_is_stale(last_heartbeat: str | None) -> bool:
    if not last_heartbeat:
        return False
    try:
        parsed = datetime.fromisoformat(last_heartbeat)
    except ValueError:
        return False
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    return (datetime.now(timezone.utc) - parsed).total_seconds() >= _STARTUP_STALE_HEARTBEAT_SECONDS


def _clear_startup_lock_if_stale(lock, *, market: str | None) -> bool:
    from .tasks.market_queues import normalize_market

    current_task = lock.get_current_task(market=market) or lock.get_current_holder(market=market)
    market_label = normalize_market(market).lower()
    if not current_task:
        _logger.info("No stale data fetch lock found on startup (market=%s)", market_label)
        return False
    if not isinstance(current_task, dict):
        _logger.warning(
            "Ignoring malformed data fetch lock state on startup (market=%s)",
            market_label,
        )
        return False

    last_heartbeat = current_task.get("last_heartbeat")
    if not last_heartbeat:
        _logger.info(
            "Leaving data fetch lock in place on startup without heartbeat evidence "
            "(market=%s, task_id=%s)",
            market_label,
            current_task.get("task_id", "unknown"),
        )
        return False

    if not _startup_heartbeat_is_stale(last_heartbeat):
        _logger.info(
            "Leaving active data fetch lock in place on startup (market=%s, task_id=%s)",
            market_label,
            current_task.get("task_id", "unknown"),
        )
        return False

    _logger.warning(
        "Clearing stale data fetch lock on worker startup "
        "(market=%s, was held by %s, task_id=%s)",
        market_label,
        current_task.get("task_name", "unknown"),
        current_task.get("task_id", "unknown"),
    )
    lock.force_release(market=market)
    return True


@celery_app.on_after_configure.connect
def _log_timezone(sender, **kwargs):
    _logger.info("Celery timezone: %s (enable_utc=%s)", settings.celery_timezone, True)
    if not settings.setup_engine_enabled:
        _logger.warning("SetupEngine scanner disabled via SETUP_ENGINE_ENABLED=false")


@worker_ready.connect
def _clear_stale_data_fetch_lock(sender, **kwargs):
    """Clear stale data fetch locks when a data-fetch worker starts.

    ``datafetch-global@host`` clears all per-market lock keys because it is the
    only worker allowed to consume external-fetch queues. Legacy
    ``datafetch-<market>@host`` or ``datafetch-shared@host`` names still clear
    only their scoped lock so older local setups remain safe.

    When containers restart, Python finally blocks don't execute,
    leaving the Redis lock key with its 2-hour TTL. This blocks all
    new data_fetch tasks until the TTL expires.
    """
    try:
        _ensure_worker_runtime_services()
        hostname = getattr(sender, 'hostname', '') or ''
        if not hostname.startswith('datafetch'):
            return

        from .wiring.bootstrap import get_data_fetch_lock
        from .tasks.market_queues import SUPPORTED_MARKETS

        # Parse "datafetch-hk@host" -> market="HK"; "datafetch-shared@host" -> None;
        # "datafetch-global@host" clears every market lock.
        prefix = hostname.split('@', 1)[0]  # e.g. "datafetch-hk"
        parts = prefix.split('-', 1)
        worker_market: str | None = None
        clear_all_markets = False
        if len(parts) == 2:
            suffix = parts[1].upper()
            if suffix in SUPPORTED_MARKETS:
                worker_market = suffix
            elif suffix == "SHARED":
                worker_market = None
            elif suffix == "GLOBAL":
                clear_all_markets = True
            else:
                # Unknown suffix — treat as shared to be safe (legacy "datafetch" name).
                worker_market = None
        else:
            # Legacy "datafetch" worker name (no suffix) -> shared scope.
            worker_market = None

        lock = get_data_fetch_lock()
        if clear_all_markets:
            released = 0
            for market_code in [*SUPPORTED_MARKETS, None]:
                if _clear_startup_lock_if_stale(lock, market=market_code):
                    released += 1
            if released:
                _logger.warning(
                    "Cleared %s stale data fetch lock key(s) on global worker startup",
                    released,
                )
        else:
            _clear_startup_lock_if_stale(lock, market=worker_market)
    except Exception as e:
        _logger.warning("Failed to check/clear stale lock on startup: %s", e)


@celeryd_init.connect
def _clear_stale_worker_heartbeat(sender=None, **kwargs):
    """Drop any heartbeat left by a previous process in the same container
    before this worker reaches worker_ready."""
    if not sender:
        return
    from .services import operations_job_service

    operations_job_service.clear_worker_queue_heartbeat(sender)


@worker_ready.connect
def _register_worker_queues(sender, **kwargs):
    """Keep this worker's queues on the Operations roster with a heartbeat
    thread. A solo-pool worker busy with a task answers no inspect, so the
    roster is how the console knows it still serves its queues."""
    from .services import operations_job_service

    try:
        queues = sorted(sender.app.amqp.queues.consume_from)
    except AttributeError:
        _logger.warning("Could not read this worker's queues to register them", exc_info=True)
        return
    operations_job_service.start_worker_queue_heartbeat(sender.hostname, queues)


@worker_process_init.connect
def _dispose_engine_after_fork(sender=None, **kwargs):
    """Dispose inherited SQLAlchemy engine after Celery prefork.

    When using prefork pool, the child process inherits the parent's
    engine and open file descriptors. Disposing forces each child to
    create fresh connections instead of reusing inherited DB state.
    """
    try:
        from .database import engine
        engine.dispose()
        _ensure_worker_runtime_services(force_rebuild=True)
        _logger.debug("Disposed inherited DB engine after fork")
    except Exception as e:
        _logger.warning("Failed to dispose engine after fork (non-fatal): %s", e)


@worker_shutting_down.connect
def _graceful_db_shutdown(sender=None, **kwargs):
    """Close DB connections on worker shutdown."""
    try:
        from .database import engine
        from .wiring.bootstrap import clear_runtime_services

        clear_runtime_services()
        if hasattr(celery_app, "runtime_services"):
            delattr(celery_app, "runtime_services")
        if hasattr(celery_app, "runtime_services_pid"):
            delattr(celery_app, "runtime_services_pid")
        engine.dispose()
        _logger.info("Worker shutdown: DB connections closed")
    except Exception as e:
        _logger.warning("Worker shutdown DB cleanup failed (non-fatal): %s", e)


# task_postrun reports SUCCESS, FAILURE, RETRY, REJECTED or IGNORED. RETRY is
# left out: the row stays running and the retry's prerun restarts it. No
# registry task raises Reject/Ignore; if one did, its run would read as lost.
_POSTRUN_STATUS = {'SUCCESS': 'completed', 'FAILURE': 'failed'}


# Scheduled-task run history is written here, in the task's own process, so it
# is correct for Beat runs and does not depend on a browser polling the status
# endpoint. Outcomes no signal reports here (hard time limit, lost worker,
# revoke) are read back from the result backend by the task-run-reconcile
# Beat job.
@task_prerun.connect
def _record_registry_run_started(sender=None, task_id=None, kwargs=None, **_):
    from .services.task_registry_service import record_task_run

    record_task_run(task_id, getattr(sender, 'name', None), kwargs, 'running')


@task_postrun.connect
def _record_registry_run_finished(sender=None, task_id=None, kwargs=None, retval=None, state=None, **_):
    from .services.task_registry_service import record_task_run

    status = _POSTRUN_STATUS.get(state)
    if status is None:
        return
    record_task_run(
        task_id,
        getattr(sender, 'name', None),
        kwargs,
        status,
        result=retval,
        error=str(retval) if status == 'failed' else None,
    )


@worker_init.connect
def _freeze_imported_heap(**_):
    """Keep the parent's imported heap shared with its prefork children.

    A collection writes the GC header of every object it walks, so a child
    collecting inherited objects copies their pages (half of a 548 MiB parent
    after one collect, measured). Celery sends worker_init after importing the
    task modules and before forking the pool; frozen objects are never walked.
    """
    gc.collect()
    gc.freeze()


# Walks only objects created after _freeze_imported_heap, so it stays cheap.
@task_postrun.connect
def _release_task_memory(**_):
    from .tasks.process_memory import release_process_memory

    release_process_memory()


# Task routing: set conservative defaults so any caller that omits an explicit
# queue still lands on a safe shared lane. Beat entries and runtime bootstrap
# override these defaults with market-specific queues.
from .tasks.market_queues import (
    SHARED_DATA_FETCH_QUEUE,
    SHARED_USER_SCANS_QUEUE,
    SUPPORTED_MARKETS,
    data_fetch_queue_for_market,
    market_jobs_queue_for_market,
)

_MARKET_SCOPED_DATA_FETCH_TASKS = (
    'app.tasks.cache_tasks.weekly_full_refresh',
    'app.tasks.cache_tasks.warm_spy_cache',
    'app.tasks.cache_tasks.force_refresh_stale_intraday',
    'app.tasks.cache_tasks.smart_refresh_cache',
    'app.tasks.cache_tasks.retry_failed_price_symbols',
    # Refetches the benchmark candidates from the price providers.
    'app.tasks.daily_market_pipeline_tasks.ensure_benchmark_prices',
    'app.tasks.fundamentals_tasks.refresh_all_fundamentals',
    'app.tasks.universe_tasks.refresh_stock_universe',
    'app.tasks.universe_tasks.refresh_official_market_universe',
    'app.tasks.universe_tasks.refresh_sp500_membership',
)

_MARKET_JOB_TASKS = (
    'app.tasks.industry_tasks.load_tracked_ibd_industry_groups',
    'app.tasks.industry_tasks.sync_ibd_classification',
    'app.tasks.breadth_tasks.calculate_daily_breadth',
    'app.tasks.breadth_tasks.calculate_daily_breadth_with_gapfill',
    'app.tasks.group_rank_tasks.calculate_daily_group_rankings',
    'app.tasks.group_rank_tasks.calculate_daily_group_rankings_with_gapfill',
    'app.tasks.group_rank_tasks.gapfill_group_rankings',
    'app.tasks.group_rank_tasks.backfill_group_rankings',
    'app.tasks.group_rank_tasks.backfill_group_rankings_1year',
    'app.tasks.group_history_tasks.ensure_group_history',
    'app.tasks.market_rs_tasks.calculate_market_rs_snapshot',
    'app.tasks.market_rs_tasks.bootstrap_balanced_market_rs',
    'app.interfaces.tasks.feature_store_tasks.build_daily_snapshot',
    'app.tasks.daily_market_pipeline_tasks.queue_daily_market_pipeline',
    'app.tasks.daily_market_pipeline_tasks.catch_up_daily_market_pipeline',
    'app.tasks.daily_market_pipeline_tasks.guard_price_refresh',
    'app.tasks.daily_market_pipeline_tasks.guard_market_rs_result',
    'app.tasks.daily_market_pipeline_tasks.guard_breadth_result',
    'app.tasks.daily_market_pipeline_tasks.guard_group_result',
    'app.tasks.daily_market_pipeline_tasks.guard_snapshot_result',
    'app.tasks.daily_market_pipeline_tasks.dispatch_options_after_snapshot',
    'app.tasks.daily_market_pipeline_tasks.scan_watchlists_after_snapshot',
    'app.tasks.daily_market_pipeline_tasks.release_daily_market_pipeline_claim',
)

# Default route = shared queue. Beat entries and .apply_async() callers override
# this with the market-specific queue via `options={'queue': ...}` / `queue=`.
celery_app.conf.task_routes = {
    task_name: {'queue': SHARED_DATA_FETCH_QUEUE}
    for task_name in _MARKET_SCOPED_DATA_FETCH_TASKS
}
celery_app.conf.task_routes[
    'app.interfaces.tasks.options_analytics_tasks.refresh_options_analytics'
] = {'queue': data_fetch_queue_for_market('US')}
celery_app.conf.task_routes[
    'app.interfaces.tasks.cot_tasks.refresh_cot'
] = {'queue': SHARED_DATA_FETCH_QUEUE}
celery_app.conf.task_routes[
    'app.tasks.factor_returns_tasks.refresh_factor_returns'
] = {'queue': SHARED_DATA_FETCH_QUEUE}
celery_app.conf.task_routes.update({
    task_name: {'queue': market_jobs_queue_for_market("US")}
    for task_name in _MARKET_JOB_TASKS
})
for _social_task in (
    'app.interfaces.tasks.social_signal_tasks.refresh_social_signals',
    'app.interfaces.tasks.social_signal_tasks.resume_social_analysis',
    'app.interfaces.tasks.social_signal_tasks.validate_social_source',
):
    celery_app.conf.task_routes[_social_task] = {'queue': 'social_ingestion'}

for _economic_taxonomy_task in (
    'app.tasks.economic_taxonomy_tasks.discover_economic_taxonomy_work',
    'app.tasks.economic_taxonomy_tasks.process_economic_taxonomy_work',
    'app.tasks.economic_taxonomy_tasks.deliver_taxonomy_outbox',
    'app.tasks.economic_taxonomy_tasks.refresh_economic_taxonomy_generation',
    'app.tasks.economic_taxonomy_tasks.backfill_legacy_developments',
    'app.tasks.economic_taxonomy_tasks.apply_economic_theme_lifecycle',
    'app.tasks.economic_taxonomy_tasks.calculate_economic_theme_metrics',
    'app.tasks.economic_taxonomy_tasks.capture_economic_theme_history',
    'app.tasks.economic_taxonomy_tasks.capture_economic_theme_market_summaries',
    'app.tasks.economic_taxonomy_tasks.compute_economic_theme_baskets',
):
    celery_app.conf.task_routes[_economic_taxonomy_task] = {'queue': 'celery'}

# Company exposure research runs only on its dedicated worker. It never
# shares the price-fetch/data_fetch workers; provider pacing is still shared
# through RateBudgetPolicy keys inside the tasks.
for _company_exposure_task in (
    'app.tasks.company_exposure_tasks.process_exposure_work',
    'app.tasks.company_exposure_tasks.refresh_exposure_holds',
    'app.tasks.company_exposure_tasks.collect_exposure_evidence',
):
    celery_app.conf.task_routes[_company_exposure_task] = {'queue': 'exposure_research'}

# User scans: same default-to-shared pattern; API layer sets the queue explicitly.
celery_app.conf.task_routes['app.tasks.scan_tasks.run_bulk_scan'] = {
    'queue': SHARED_USER_SCANS_QUEUE
}

# Optional: Configure result expiration
celery_app.conf.result_expires = 86400  # Results expire after 24 hours

def _build_cache_warmup_beat_schedule(enabled_markets: list[str]) -> dict:
    """Build cache warmup Beat entries for the explicitly enabled markets.

    Optional features switched off by environment get no entries: Redis keeps
    an expired message until a consumer reads it, so publishing to a queue
    no worker serves piles messages up, and a served one only answers
    "disabled".
    """
    from .tasks.opt_in_features import (
        exposure_research_enabled,
        live_attachment_preparation_enabled,
        theme_development_tracking_enabled,
    )
    from .tasks.workload_coordination import PIPELINE_CHAIN_HEARTBEAT_SECONDS

    beat_schedule: dict = {}

    for _market in enabled_markets:
        _warm_h, _warm_m = settings.cache_warm_schedule_for(_market)
        _qname = data_fetch_queue_for_market(_market)
        _m_lower = _market.lower()

        # Daily refresh pipeline after local market close.
        beat_schedule[f'daily-market-pipeline-{_m_lower}'] = {
            'task': 'app.tasks.daily_market_pipeline_tasks.queue_daily_market_pipeline',
            'schedule': crontab(
                hour=_warm_h,
                minute=_warm_m,
                day_of_week='1-5'  # Monday-Friday only
            ),
            'options': {'queue': market_jobs_queue_for_market(_market)},
            'kwargs': {'market': _market},
        }
        beat_schedule[f'catch-up-daily-market-pipeline-{_m_lower}'] = {
            'task': 'app.tasks.daily_market_pipeline_tasks.catch_up_daily_market_pipeline',
            'schedule': crontab(minute=_warm_m),
            'options': {'queue': market_jobs_queue_for_market(_market), 'expires': 55 * 60},
            'kwargs': {'market': _market},
        }

        # Weekly full refresh (market-local, Sunday morning).
        beat_schedule[f'weekly-full-refresh-{_m_lower}'] = {
            'task': 'app.tasks.cache_tasks.weekly_full_refresh',
            'schedule': crontab(
                hour=settings.cache_weekly_hour,
                minute=0,
                day_of_week=settings.cache_weekly_day,
            ),
            'options': {'queue': _qname},
            'kwargs': {'market': _market},
        }

        # Weekly fundamental refresh (Saturday morning) — per market.
        beat_schedule[f'weekly-fundamental-refresh-{_m_lower}'] = {
            'task': 'app.tasks.fundamentals_tasks.refresh_all_fundamentals',
            'schedule': crontab(
                hour=settings.fundamental_refresh_hour,
                minute=0,
                day_of_week=settings.fundamental_refresh_day,
            ),
            'options': {'queue': _qname},
            'kwargs': {'market': _market},
        }

        # Weekly stock universe refresh (Sunday 3 AM ET) — per market.
        beat_schedule[f'weekly-universe-refresh-{_m_lower}'] = {
            'task': (
                'app.tasks.universe_tasks.refresh_stock_universe'
                if _market == 'US'
                else 'app.tasks.universe_tasks.refresh_official_market_universe'
            ),
            'schedule': crontab(hour=3, minute=0, day_of_week=0),
            'options': {'queue': _qname},
            'kwargs': {'market': _market},
        }

        _ibd_sync_day, _ibd_sync_hour, _ibd_sync_minute = (
            _ibd_classification_sync_schedule_for_market(_market)
        )

        # Weekly IBD classification sync from the published GitHub bundle.
        # Each market imports after its staggered GitHub classifier slot has
        # enough room to publish. Non-US markets get the IBD coverage they
        # otherwise lack on the live site.
        # ponytail: fixed schedule table, no new config knob — the task no-ops
        # for live_only deployments and swallows GitHub outages.
        beat_schedule[f'weekly-ibd-classification-sync-{_m_lower}'] = {
            'task': 'app.tasks.industry_tasks.sync_ibd_classification',
            'schedule': crontab(
                hour=_ibd_sync_hour,
                minute=_ibd_sync_minute,
                day_of_week=_ibd_sync_day,
                app=_IBD_CLASSIFICATION_SYNC_SCHEDULE_APP,
            ),
            'options': {'queue': market_jobs_queue_for_market(_market)},
            'kwargs': {'market': _market},
        }

    # --- Market-agnostic / shared beat entries below ---
    # These tasks are not market-scoped (theme discovery, cleanup jobs, etc.)
    # so they run on the shared data_fetch queue with shared lock scope.
    #
    # NOTE: auto-refresh-after-close (4:45 PM) was removed to eliminate
    # daily schedule overlap. The per-market daily-smart-refresh entries above
    # already do a full refresh that supersedes the stale-intraday refresh.
    # The task function remains available for manual invocation via the API.
    _shared_entries = {
        'cot-refresh-weekday': {
            'task': 'app.interfaces.tasks.cot_tasks.refresh_cot',
            'schedule': crontab(
                hour=17,
                minute=0,
                day_of_week='1-5',
                app=_IBD_CLASSIFICATION_SYNC_SCHEDULE_APP,
            ),
            'options': {'queue': SHARED_DATA_FETCH_QUEUE},
            'kwargs': {'origin': 'scheduled'},
        },
        # Ken French posts daily factors about monthly, on no fixed day.
        'weekly-factor-returns-refresh': {
            'task': 'app.tasks.factor_returns_tasks.refresh_factor_returns',
            'schedule': crontab(hour=7, minute=0, day_of_week=0),
            'options': {'queue': SHARED_DATA_FETCH_QUEUE},
        },
        'theme-group-refresh': {
            'task': 'app.tasks.theme_intelligence_tasks.refresh_groups',
            'schedule': 60.0,
            'options': {'queue': 'celery', 'expires': 55},
        },
        **({
            'theme-development-preparation': {
                'task': 'app.tasks.theme_intelligence_tasks.prepare_developments',
                'schedule': crontab(minute='*'),
                'options': {'queue': SHARED_DATA_FETCH_QUEUE, 'expires': 55},
            },
        } if theme_development_tracking_enabled() else {}),
        **({
            'live-attachment-preparation': {
                'task': 'app.tasks.live_attachment_tasks.prepare_live_attachments',
                'schedule': crontab(minute='*'),
                'options': {'queue': 'celery', 'expires': 55},
            },
        } if live_attachment_preparation_enabled() else {}),
        # Delivery performs the DB-authoritative mode/provider check. Keeping
        # the clock entry stable lets an admin enable Social without restarting Beat.
        'social-signal-refresh-six-hourly': {
            'task': 'app.interfaces.tasks.social_signal_tasks.refresh_social_signals',
            'schedule': crontab(
                hour=_social_refresh_hour_expression(settings.social_refresh_hours),
                minute=17,
            ),
            'options': {'queue': 'social_ingestion'},
            'kwargs': {'origin': 'scheduled'},
        },
        # Safety sweep; deferred runs also schedule their exact next DB budget reset.
        'social-signal-budget-resume': {
            'task': 'app.interfaces.tasks.social_signal_tasks.resume_social_analysis',
            'schedule': crontab(hour=0, minute=2),
            'options': {'queue': 'social_ingestion'},
        },
        # Static-data bundle export for nginx /static-data/ (opt-in).
        # Runs after the Asia-close and US-close daily pipelines so each
        # rebuild picks up the freshest published runs.
        **({
            'static-site-data-export': {
                'task': 'app.tasks.static_export_tasks.export_static_site_data',
                'schedule': crontab(
                    hour=settings.static_export_hours,
                    minute=settings.static_export_minute,
                ),
            },
        } if settings.static_export_enabled else {}),

        # Company exposure research (dedicated, opt-in worker), scheduled only
        # while research is enabled; disabled is the default and the worker
        # is usually absent. Work dispatch no-ops unless a stage is due; hold
        # refresh, period close and evidence GC are provider-free. Expiry
        # drops a message the worker reaches late.
        **({
            'company-exposure-work': {
                'task': 'app.tasks.company_exposure_tasks.process_exposure_work',
                'schedule': crontab(minute='*/5'),
                'options': {'queue': 'exposure_research', 'expires': 290},
                'kwargs': {'max_steps': 3},
            },
            'company-exposure-holds': {
                'task': 'app.tasks.company_exposure_tasks.refresh_exposure_holds',
                'schedule': crontab(minute=23),
                'options': {'queue': 'exposure_research', 'expires': 3500},
            },
            'company-exposure-evidence-gc': {
                'task': 'app.tasks.company_exposure_tasks.collect_exposure_evidence',
                'schedule': crontab(hour=3, minute=41),
                'options': {'queue': 'exposure_research', 'expires': 3600},
            },
        } if exposure_research_enabled() else {}),

        # Weekly cleanup of orphaned scans (cancelled, stale running/queued,
        # daily scans of deleted watchlists) and of `scan:<id>` snapshot rows
        # whose scan is gone (#684).
        # Runs Sunday at 1:45 AM ET, before weekly-full-refresh at 2:00 AM.
        'weekly-orphaned-scan-cleanup': {
            'task': 'app.tasks.cache_tasks.cleanup_orphaned_scans',
            'schedule': crontab(
                hour=1,  # 1:45 AM ET
                minute=45,
                day_of_week=0  # Sunday
            ),
        },

        # Weekly deletion of failed feature runs, with their rows, a week after
        # they fail, then compaction of cold published runs' details. Sunday
        # 1:50 AM ET, after the scan cleanup that may release their last scan
        # references.
        'weekly-failed-feature-run-cleanup': {
            'task': 'app.tasks.feature_run_retention_tasks.prune_failed_feature_runs',
            'schedule': crontab(hour=1, minute=50, day_of_week=0),
        },

        # Weekly deletion of failed social runs, with their snapshots and work
        # links, a week after they fail. Sunday 1:55 AM ET, after the feature
        # run cleanup. Published runs stay (scripts/prune_social_runs.py).
        'weekly-social-run-retention': {
            'task': 'app.tasks.social_run_retention_tasks.prune_failed_social_runs',
            'schedule': crontab(hour=1, minute=55, day_of_week=0),
        },

        # Weekly refresh of per-market universe weights for RateBudgetPolicy.
        # Runs Sunday 0:30 AM ET — early in the weekly window so subsequent
        # weekly refreshes use freshly-computed budget splits.
        'weekly-rate-budget-weights-refresh': {
            'task': 'app.tasks.cache_tasks.refresh_universe_weights',
            'schedule': crontab(hour=0, minute=30, day_of_week=0),
        },

        # Weekly market-independent cleanup (#615): orphaned price-cache keys
        # and expired telemetry events. Per-market weekly refreshes skip both.
        # Sunday 6 AM ET, meant to follow the 3 AM universe refreshes. Best
        # effort: they share the data-fetch worker, so one still queued at 6 AM
        # has its deactivations cleaned the next Sunday (keys also expire).
        'weekly-global-maintenance': {
            'task': 'app.tasks.cache_tasks.weekly_global_maintenance',
            'schedule': crontab(hour=6, minute=0, day_of_week=0),
        },

        # Monthly cleanup of old price data (keep 5 years)
        # Runs 1st of each month at 1 AM ET
        # Low priority - prevents unbounded database growth over time
        'monthly-price-data-cleanup': {
            'task': 'app.tasks.cache_tasks.cleanup_old_price_data',
            'schedule': crontab(
                hour=1,  # 1 AM ET
                minute=0,
                day_of_month=1  # 1st of month
            ),
            'kwargs': {'keep_years': 5},
        },

        # Daily candidate promotion pass for theme lifecycle state machine.
        # Runs at 4:30 AM ET after nightly data refresh jobs.
        'daily-theme-candidate-promotion': {
            'task': 'app.tasks.theme_discovery_tasks.promote_candidate_themes',
            'schedule': crontab(
                hour=4,
                minute=30,
            ),
        },

        # Daily dormancy/reactivation lifecycle pass for stale/resurgent themes.
        # Runs immediately after candidate promotion.
        'daily-theme-lifecycle-policies': {
            'task': 'app.tasks.theme_discovery_tasks.apply_lifecycle_policies',
            'schedule': crontab(
                hour=4,
                minute=45,
            ),
        },

        # Poll content sources based on their fetch_interval_minutes
        # Runs every 15 minutes to check which sources are due for refresh
        # Sources are only fetched if their last_fetched_at + fetch_interval_minutes < now
        'poll-content-sources': {
            'task': 'app.tasks.theme_discovery_tasks.poll_due_sources',
            'schedule': crontab(minute='*/15'),  # Every 15 minutes
        },

        # Retry failed-retryable items before extracting new ones
        # Runs at :05 past the hour so retries are picked up each cycle
        'hourly-reprocess-failed-themes': {
            'task': 'app.tasks.theme_discovery_tasks.reprocess_failed_themes',
            'schedule': crontab(minute=5),  # :05 every hour
            'kwargs': {'limit': 200},
        },

        # Extract themes from pending content items via LLM
        # Runs at :10 and :40, staggered 5 min after reprocess_failed_themes
        # and 10 min after poll_due_sources to let ingestion complete
        'periodic-theme-extraction': {
            'task': 'app.tasks.theme_discovery_tasks.extract_themes',
            'schedule': crontab(minute='10,40'),  # Twice per hour
            'kwargs': {'limit': 200},
        },

        # Recalculate theme metrics (rankings, velocity, correlations)
        # Runs at :20 and :50, after extraction batches have completed
        'periodic-theme-metrics': {
            'task': 'app.tasks.theme_discovery_tasks.calculate_theme_metrics',
            'schedule': crontab(minute='20,50'),
        },

        # Bounded Economic Taxonomy orchestration uses the existing general
        # worker. Publication is coalesced independently from discovery so a
        # burst of sources cannot create one serving generation per source.
        'economic-taxonomy-discovery': {
            'task': 'app.tasks.economic_taxonomy_tasks.discover_economic_taxonomy_work',
            'schedule': crontab(minute='*/5'),
            'options': {'queue': 'celery', 'expires': 295},
            'kwargs': {'limit': 100},
        },
        'economic-taxonomy-processing': {
            'task': 'app.tasks.economic_taxonomy_tasks.process_economic_taxonomy_work',
            'schedule': crontab(minute='*'),
            'options': {'queue': 'celery', 'expires': 55},
            'kwargs': {'limit': 50},
        },
        'economic-taxonomy-delivery': {
            'task': 'app.tasks.economic_taxonomy_tasks.deliver_taxonomy_outbox',
            'schedule': crontab(minute='*'),
            'options': {'queue': 'celery', 'expires': 55},
            'kwargs': {'limit': 100},
        },
        'economic-taxonomy-refresh': {
            'task': 'app.tasks.economic_taxonomy_tasks.refresh_economic_taxonomy_generation',
            'schedule': crontab(minute='*'),
            'options': {'queue': 'celery', 'expires': 55},
        },
        'economic-taxonomy-development-backfill': {
            'task': 'app.tasks.economic_taxonomy_tasks.backfill_legacy_developments',
            'schedule': crontab(minute='*'),
            'options': {'queue': 'celery', 'expires': 55},
        },
        'economic-taxonomy-lifecycle': {
            'task': 'app.tasks.economic_taxonomy_tasks.apply_economic_theme_lifecycle',
            'schedule': crontab(hour=2, minute=10),
            'options': {'queue': 'celery'},
        },
        # One run per 6-hour UTC metrics bucket; these ET hours land 25-85 min
        # into each. Hourly runs would not idle: every metrics_refresh
        # publishes a new interpretation set that the next run recomputes.
        'economic-taxonomy-metrics': {
            'task': 'app.tasks.economic_taxonomy_tasks.calculate_economic_theme_metrics',
            'schedule': crontab(minute=25, hour='2,8,14,20'),
            'options': {'queue': 'celery'},
        },
        # The refresh job captures what it publishes; this catches admin
        # publishes and rollbacks, and anything a failed capture left behind.
        'economic-theme-history-capture': {
            'task': 'app.tasks.economic_taxonomy_tasks.capture_economic_theme_history',
            'schedule': crontab(minute='*/15'),
            'options': {'queue': 'celery', 'expires': 895},
            'kwargs': {'limit': 50},
        },
        # Publication stores its own price summaries; this fills a capture
        # that failed, a rollback, and a generation published before them.
        'economic-theme-market-summary-capture': {
            'task': 'app.tasks.economic_taxonomy_tasks.capture_economic_theme_market_summaries',
            'schedule': crontab(minute='*/15'),
            'options': {'queue': 'celery', 'expires': 895},
        },
        # Reads only completed sessions and rewrites only changed rows, so a
        # run before a market's price refresh is corrected by the next one.
        'economic-theme-basket-compute': {
            'task': 'app.tasks.economic_taxonomy_tasks.compute_economic_theme_baskets',
            'schedule': crontab(minute=45, hour='*/2'),
            'options': {'queue': 'celery', 'expires': 6900},
        },

        # Closes scheduled-task runs killed by a hard time limit or a lost
        # worker, or revoked, from Celery's stored result (no signal fires).
        'task-run-reconcile': {
            'task': 'app.tasks.task_history_tasks.reconcile_task_runs',
            'schedule': 300.0,
            'options': {'queue': 'celery', 'expires': 290},
        },

        # Keeps each market's daily pipeline chain claim while the chain is
        # alive and frees it once the chain is dead (#605).
        'pipeline-chain-claim-heartbeat': {
            'task': 'app.tasks.daily_market_pipeline_tasks.renew_daily_market_pipeline_claims',
            'schedule': float(PIPELINE_CHAIN_HEARTBEAT_SECONDS),
            'options': {'queue': 'celery', 'expires': PIPELINE_CHAIN_HEARTBEAT_SECONDS - 10},
        },
    }

    # Merge shared entries into the fanned-out schedule.
    beat_schedule.update(_shared_entries)
    return beat_schedule


# Celery Beat Schedule - Periodic Tasks. Social delivery remains installed when
# cache warming is disabled; its own DB runtime gate decides whether work is due.
celery_app.conf.beat_schedule = _build_cache_warmup_beat_schedule(
    settings.enabled_markets_list if settings.cache_warmup_enabled else []
)

if __name__ == '__main__':
    celery_app.start()

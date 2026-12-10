"""
Tests for Celery schedule helpers and related settings validators.
"""
import gc
import threading

import pytest
from celery import Celery
from celery.result import AsyncResult
from pydantic import ValidationError
from redis.exceptions import BusyLoadingError

from app.celery_app import _offset_schedule, celery_app
from app.celery_redis_backend import RetryableRedisBackend

# ---------------------------------------------------------------------------
# _offset_schedule helper
# ---------------------------------------------------------------------------

class TestOffsetSchedule:
    """Tests for minute-carry arithmetic in _offset_schedule."""

    @pytest.mark.parametrize(
        "hour, minute, offset, expected",
        [
            # No carry
            (17, 30, 5, (17, 35)),
            (17, 30, 10, (17, 40)),
            (9, 0, 15, (9, 15)),
            # Exact boundary (no carry at 60)
            (17, 50, 10, (18, 0)),
            # Single carry
            (17, 55, 5, (18, 0)),
            (17, 55, 10, (18, 5)),
            (17, 59, 1, (18, 0)),
            (17, 59, 2, (18, 1)),
            # Large offset crossing multiple hours: 59 + 61 = 120 min = 2h 0m
            (17, 59, 61, (19, 0)),
            # Midnight wrap
            (23, 55, 10, (0, 5)),
            (23, 50, 70, (1, 0)),
            # Zero offset
            (12, 30, 0, (12, 30)),
        ],
        ids=[
            "no-carry-5",
            "no-carry-10",
            "no-carry-from-zero",
            "exact-60",
            "carry-55+5",
            "carry-55+10",
            "carry-59+1",
            "carry-59+2",
            "large-offset-multi-hour",
            "midnight-wrap",
            "midnight-wrap-large",
            "zero-offset",
        ],
    )
    def test_offset_schedule(self, hour, minute, offset, expected):
        assert _offset_schedule(hour, minute, offset) == expected

    def test_full_day_wrap(self):
        """Offset that wraps past 24 hours."""
        # 23:30 + 1440 (24 hours) = 23:30 next day → (23, 30)
        assert _offset_schedule(23, 30, 1440) == (23, 30)

    def test_double_carry(self):
        """59 minutes + 121 offset = 180 total = 3 hours exactly."""
        h, m = _offset_schedule(10, 59, 121)
        assert (h, m) == (13, 0)


@pytest.mark.parametrize(
    "task_name",
    [
        "app.tasks.market_rs_tasks.calculate_market_rs_snapshot",
        "app.tasks.market_rs_tasks.bootstrap_balanced_market_rs",
    ],
)
def test_market_rs_task_is_registered_and_routed_to_market_jobs(task_name):

    assert "app.tasks.market_rs_tasks" in celery_app.conf.include
    assert celery_app.conf.task_routes[task_name] == {"queue": "market_jobs_us"}


def test_benchmark_refetch_stage_is_routed_to_a_data_fetch_queue():
    # It calls the price providers, so it must never land on a market_jobs
    # or general worker; the chain narrows it to the market's data_fetch queue.
    assert celery_app.conf.task_routes[
        "app.tasks.daily_market_pipeline_tasks.ensure_benchmark_prices"
    ] == {"queue": "data_fetch_shared"}


# ---------------------------------------------------------------------------
# Redis backend resilience
# ---------------------------------------------------------------------------

class TestRedisBackendRetryConfig:
    """Tests for Celery Redis backend retry behavior."""

    backend_path = "app.celery_redis_backend:RetryableRedisBackend"

    def test_result_backend_uses_retryable_redis_backend(self):
        assert celery_app.loader.override_backends["redis"] == self.backend_path
        assert celery_app.loader.override_backends["rediss"] == self.backend_path
        assert isinstance(celery_app.backend, RetryableRedisBackend)
        assert celery_app.conf.result_backend_always_retry is True

    def test_result_backend_uses_retryable_backend_for_tls_redis_url(self):
        app = Celery(
            "test_retryable_tls_backend",
            backend="rediss://localhost:6379/1?ssl_cert_reqs=CERT_NONE",
        )
        app.loader.override_backends = {
            "redis": self.backend_path,
            "rediss": self.backend_path,
        }

        assert isinstance(app.backend, RetryableRedisBackend)

    def test_result_backend_treats_busy_loading_as_retryable_explicitly(self):
        app = Celery("test_retryable_backend_classification")
        backend = RetryableRedisBackend(app=app, url="redis://localhost:6379/1")
        backend.connection_errors = tuple(
            error for error in backend.connection_errors if error is not BusyLoadingError
        )

        assert backend.exception_safe_to_retry(
            BusyLoadingError("Redis is loading the dataset in memory")
        )

    def test_result_backend_retries_busy_loading_during_metadata_read(self, monkeypatch):
        app = Celery("test_retryable_backend")
        app.conf.update(
            result_serializer="json",
            accept_content=["json"],
            result_backend_always_retry=True,
            result_backend_base_sleep_between_retries_ms=1,
            result_backend_max_sleep_between_retries_ms=1,
            result_backend_max_retries=3,
        )
        backend = RetryableRedisBackend(app=app, url="redis://localhost:6379/1")
        get_calls = 0
        set_calls = []
        sleeps = []

        def fake_get(_key):
            nonlocal get_calls
            get_calls += 1
            if get_calls == 1:
                raise BusyLoadingError("Redis is loading the dataset in memory")

        monkeypatch.setattr(backend, "get", fake_get)
        monkeypatch.setattr(backend, "set", lambda key, value: set_calls.append((key, value)))
        monkeypatch.setattr(backend, "_sleep", lambda amount: sleeps.append(amount))

        assert backend.store_result("task-id", "ok", "SUCCESS") == "ok"
        assert get_calls == 2
        assert len(set_calls) == 1
        assert len(sleeps) == 1


# ---------------------------------------------------------------------------
# Settings validators for schedule fields
# ---------------------------------------------------------------------------

class TestSettingsValidators:
    """Tests for Pydantic field validators on schedule fields."""

    def _make_settings(self, **overrides):
        """Build a Settings instance with env overrides (no .env file)."""
        from app.config.settings import Settings

        defaults = {
            "database_url": "sqlite:///test.db",
        }
        defaults.update(overrides)
        return Settings(**defaults)

    def test_invalid_celery_timezone_rejects_malformed_key(self):
        with pytest.raises(ValidationError, match="Invalid celery_timezone"):
            self._make_settings(celery_timezone="../UTC")

    def test_invalid_india_per_market_hour_too_high(self):
        with pytest.raises(ValidationError, match="per-market cache_warm_hour must be 0-23"):
            self._make_settings(cache_warm_hour_in=24)

    def test_invalid_india_per_market_minute_too_high(self):
        with pytest.raises(ValidationError, match="per-market cache_warm_minute must be 0-59"):
            self._make_settings(cache_warm_minute_in=60)

    def test_default_per_market_cache_warm_schedules_follow_close_buffer(self):
        settings = self._make_settings()

        assert {
            market: settings.cache_warm_schedule_for(market)
            for market in ("US", "HK", "IN", "JP", "KR", "TW")
        } == {
            "US": (16, 30),
            "HK": (4, 30),
            "IN": (6, 30),
            "JP": (2, 30),
            "KR": (3, 0),
            "TW": (2, 0),
        }

    def test_australia_cache_warm_schedule_uses_default_au_knobs(self):
        settings = self._make_settings()

        assert settings.cache_warm_schedule_for("AU") == (7, 0)

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("provider_snapshot_min_active_coverage_in", 1.1),
            ("provider_snapshot_min_active_coverage_kr", 1.1),
            ("provider_snapshot_min_active_coverage_au", 1.1),
            ("provider_snapshot_max_missing_ratio_in", -0.1),
            ("provider_snapshot_max_missing_ratio_kr", -0.1),
            ("provider_snapshot_max_missing_ratio_au", -0.1),
        ],
    )
    def test_invalid_market_provider_snapshot_ratio(self, field_name, value):
        with pytest.raises(ValidationError, match="provider snapshot ratio must be between 0 and 1"):
            self._make_settings(**{field_name: value})

    def test_india_bse_price_verification_period_must_not_be_blank(self):
        with pytest.raises(ValidationError, match="india_bse_price_verification_period must not be blank"):
            self._make_settings(india_bse_price_verification_period="   ")

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("india_bse_gate_global_failure_min_symbols", 0),
            ("india_bse_validation_days_back", -1),
            ("india_bse_validation_failures_threshold", 0),
        ],
    )
    def test_india_bse_gate_numeric_settings_must_be_positive(self, field_name, value):
        with pytest.raises(ValidationError, match="India BSE gate numeric settings must be > 0"):
            self._make_settings(**{field_name: value})


# ---------------------------------------------------------------------------
# Process-wide default app
# ---------------------------------------------------------------------------

def _async_result_app_on_new_thread(prepare=None):
    """Resolve a bare AsyncResult's app on a thread that never built celery_app."""
    seen = {}

    def probe():
        if prepare is not None:
            prepare()
        seen["app"] = AsyncResult("probe").app

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return seen["app"]


class TestDefaultAppOnEveryThread:
    """FastAPI runs `def` handlers in a threadpool, where no thread-local app exists."""

    def test_bare_async_result_resolves_configured_app_off_the_main_thread(self):
        app = _async_result_app_on_new_thread()

        assert app is celery_app
        assert isinstance(AsyncResult("probe", app=app).backend, RetryableRedisBackend)

    def test_thread_with_its_own_current_app_keeps_it(self):
        """The process default is only a fallback; it must not override a thread's own app."""
        own = Celery("thread-local-app", set_as_current=False)

        assert _async_result_app_on_new_thread(prepare=own.set_current) is own


def test_worker_init_freezes_the_imported_heap_before_the_pool_forks():
    from celery.signals import worker_init

    try:
        worker_init.send(sender=None)
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()


def test_celeryd_init_clears_stale_worker_heartbeat_before_worker_ready(monkeypatch):
    from celery.signals import celeryd_init
    from app.services import operations_job_service

    deleted = []

    class FakeRedis:
        def hdel(self, key, field):
            deleted.append((key, field))

    monkeypatch.setattr(operations_job_service, "get_coordination_redis_client", lambda: FakeRedis())

    celeryd_init.send(sender="general@worker-host")

    assert deleted == [(operations_job_service.WORKER_QUEUES_KEY, "general@worker-host")]

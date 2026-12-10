from __future__ import annotations

import importlib
from unittest.mock import patch


def test_get_redis_pool_short_circuits_when_disabled(monkeypatch):
    import app.services.redis_pool as module

    module = importlib.reload(module)
    monkeypatch.setattr(module.settings, "redis_enabled", False)
    module.reset_pool()

    with patch.object(module, "ConnectionPool", side_effect=AssertionError("should not connect")):
        with patch.object(module, "logger") as mock_logger:
            assert module.get_redis_pool() is None
            assert module.get_redis_pool() is None

    mock_logger.info.assert_called_once_with(
        "Redis disabled via configuration; using non-Redis fallback paths"
    )


def test_get_bulk_redis_pool_short_circuits_when_disabled(monkeypatch):
    import app.services.redis_pool as module

    module = importlib.reload(module)
    monkeypatch.setattr(module.settings, "redis_enabled", False)
    module.reset_pool()

    with patch.object(module, "ConnectionPool", side_effect=AssertionError("should not connect")):
        with patch.object(module, "logger") as mock_logger:
            assert module.get_bulk_redis_pool() is None
            assert module.get_bulk_redis_pool() is None

    mock_logger.info.assert_called_once_with(
        "Redis disabled via configuration; using non-Redis fallback paths"
    )


def test_cache_clients_follow_redis_cache_and_coordination_stays_on_the_broker(monkeypatch):
    """price:<SYM>:recent and its fetch_meta share one MULTI/EXEC, so both cache
    pools reach one server; locks, leases and the worker roster stay on the
    persistent broker Redis. Unset REDIS_CACHE_* is one Redis for all three."""
    from types import SimpleNamespace

    import app.services.redis_pool as module

    module = importlib.reload(module)
    monkeypatch.setattr(module.settings, "redis_enabled", True)
    monkeypatch.setattr(module.settings, "redis_host", "redis")
    monkeypatch.setattr(module.settings, "redis_port", 6379)
    monkeypatch.setattr(module.settings, "cache_redis_db", 2)
    monkeypatch.setattr(
        module,
        "ConnectionPool",
        lambda **kw: SimpleNamespace(server=(kw["host"], kw["port"], kw["db"]), disconnect=lambda: None),
    )
    monkeypatch.setattr(
        module,
        "Redis",
        lambda connection_pool=None, **_: SimpleNamespace(pool=connection_pool, ping=lambda: True),
    )

    def servers():
        return {
            "cache": module.get_redis_client().pool.server,
            "bulk": module.get_bulk_redis_client().pool.server,
            "coordination": module.get_coordination_redis_client().pool.server,
        }

    monkeypatch.setattr(module.settings, "redis_cache_host", None)
    monkeypatch.setattr(module.settings, "redis_cache_port", None)
    module.reset_pool()
    assert servers() == {"cache": ("redis", 6379, 2), "bulk": ("redis", 6379, 2), "coordination": ("redis", 6379, 2)}
    assert module.get_coordination_redis_client().pool is module.get_redis_client().pool

    monkeypatch.setattr(module.settings, "redis_cache_host", "redis-cache")
    monkeypatch.setattr(module.settings, "redis_cache_port", 6380)
    module.reset_pool()
    assert servers() == {
        "cache": ("redis-cache", 6380, 2),
        "bulk": ("redis-cache", 6380, 2),
        "coordination": ("redis", 6379, 2),
    }

    module.reset_pool()


def test_blank_redis_cache_address_reads_as_unset(monkeypatch):
    from app.config.settings import Settings

    monkeypatch.setenv("REDIS_CACHE_HOST", "")
    monkeypatch.setenv("REDIS_CACHE_PORT", " ")
    settings = Settings()

    assert (settings.redis_cache_host, settings.redis_cache_port) == (None, None)


def test_fail_closed_components_use_the_coordination_redis(monkeypatch):
    """Leases, cooldowns, rate budgets and circuit state must not live on the
    cache Redis, which evicts keys and restarts empty."""
    from types import SimpleNamespace

    import app.services.redis_pool as redis_pool
    from app.services.provider_circuit_breaker import ProviderCircuitBreaker
    from app.services.rate_budget_policy import RateBudgetPolicy
    from app.services.rate_limiter import RedisRateLimiter
    from app.services.task_registry_service import TaskRegistryService
    from app.wiring import use_case_factories

    def server():
        return SimpleNamespace(ping=lambda: True, register_script=lambda script: None)

    broker = server()
    monkeypatch.setattr(redis_pool, "get_redis_client", server)
    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: broker)

    assert RedisRateLimiter(jitter_ms=0)._get_redis_client() is broker
    assert RateBudgetPolicy()._redis() is broker
    assert ProviderCircuitBreaker()._redis() is broker
    assert TaskRegistryService()._gate().redis is broker
    assert use_case_factories._social_provider_lease().redis is broker
    assert use_case_factories._social_llm_request_gate().redis is broker

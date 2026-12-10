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


def test_both_pools_use_the_cache_redis_and_fall_back_to_the_broker(monkeypatch):
    """price:<SYM>:recent and its fetch_meta share one MULTI/EXEC, so both pools
    must reach the same Redis; with REDIS_CACHE_* unset that is REDIS_HOST/PORT."""
    from types import SimpleNamespace

    import app.services.redis_pool as module

    module = importlib.reload(module)
    monkeypatch.setattr(module.settings, "redis_enabled", True)
    monkeypatch.setattr(module.settings, "redis_host", "redis")
    monkeypatch.setattr(module.settings, "redis_port", 6379)
    monkeypatch.setattr(module.settings, "cache_redis_db", 2)
    connected = []

    def pool(**kwargs):
        connected.append((kwargs["host"], kwargs["port"], kwargs["db"]))
        return SimpleNamespace(disconnect=lambda: None)

    monkeypatch.setattr(module, "ConnectionPool", pool)
    monkeypatch.setattr(module, "Redis", lambda **_: SimpleNamespace(ping=lambda: True))

    for cache_host, cache_port, expected in (
        (None, None, ("redis", 6379, 2)),
        ("redis-cache", 6380, ("redis-cache", 6380, 2)),
    ):
        monkeypatch.setattr(module.settings, "redis_cache_host", cache_host)
        monkeypatch.setattr(module.settings, "redis_cache_port", cache_port)
        module.reset_pool()
        connected.clear()
        module.get_redis_pool()
        module.get_bulk_redis_pool()
        assert connected == [expected, expected]

    module.reset_pool()

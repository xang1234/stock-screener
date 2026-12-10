"""Tests for the epoch-invalidated group-rankings Redis cache."""

import json
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

import app.services.group_rankings_cache as group_rankings_cache
from app.services.group_rankings_cache import (
    TTL_SECONDS,
    bump_group_rankings_epoch,
    cached_group_payload,
)

MODULE = "app.services.group_rankings_cache"


@pytest.fixture(autouse=True)
def one_redis_for_cache_and_epochs(monkeypatch):
    """REDIS_CACHE_HOST unset: the coordination client is the cache client."""
    monkeypatch.setattr(
        group_rankings_cache,
        "get_coordination_redis_client",
        lambda: group_rankings_cache.get_redis_client(),
        raising=False,
    )


def _fake_redis(store=None):
    store = store if store is not None else {}
    client = MagicMock()
    client.get.side_effect = lambda key: store.get(key)
    client.setex.side_effect = lambda key, ttl, value: store.__setitem__(key, value)
    client.incr.side_effect = lambda key: store.__setitem__(
        key, str(int(store.get(key) or 0) + 1)
    )
    return client, store


def test_miss_computes_and_caches():
    client, store = _fake_redis()
    compute = MagicMock(return_value=[{"rank": 1, "date": date(2026, 6, 12)}])

    with patch(f"{MODULE}.get_redis_client", return_value=client):
        result = cached_group_payload(
            market="us", name="rankings", params="limit=197", compute=compute
        )

    assert result == [{"rank": 1, "date": date(2026, 6, 12)}]
    compute.assert_called_once()
    cached_keys = [k for k in store if "rankings" in k]
    assert cached_keys == ["groups:US:e0:rankings:limit=197"]
    # Dates serialize to ISO strings for the JSON round-trip
    assert json.loads(store[cached_keys[0]]) == [{"rank": 1, "date": "2026-06-12"}]


def test_hit_skips_compute():
    client, store = _fake_redis(
        {"groups:US:e0:rankings:limit=197": json.dumps([{"rank": 1}])}
    )
    compute = MagicMock()

    with patch(f"{MODULE}.get_redis_client", return_value=client):
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute
        )

    assert result == [{"rank": 1}]
    compute.assert_not_called()


def test_epoch_bump_invalidates():
    client, store = _fake_redis(
        {"groups:US:e0:rankings:limit=197": json.dumps([{"rank": 1}])}
    )
    compute = MagicMock(return_value=[{"rank": 2}])

    with patch(f"{MODULE}.get_redis_client", return_value=client):
        bump_group_rankings_epoch("US")
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute
        )

    assert result == [{"rank": 2}]
    compute.assert_called_once()
    assert "groups:US:e1:rankings:limit=197" in store


def test_empty_results_not_cached():
    client, store = _fake_redis()
    compute = MagicMock(return_value=[])

    with patch(f"{MODULE}.get_redis_client", return_value=client):
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute
        )

    assert result == []
    assert not [k for k in store if "rankings" in k]


def test_redis_unavailable_degrades_to_compute():
    # get_redis_client() returns None when the pool is down (it never raises),
    # so the cache must skip silently and still serve computed data.
    compute = MagicMock(return_value=[{"rank": 1}])

    with patch(f"{MODULE}.get_redis_client", return_value=None):
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute
        )
        bump_group_rankings_epoch("US")  # must not raise

    assert result == [{"rank": 1}]
    compute.assert_called_once()


def test_redis_runtime_error_is_swallowed():
    # If a live client raises mid-operation, the request still degrades to
    # computed data rather than surfacing the error.
    client = MagicMock()
    client.get.side_effect = ConnectionError("dropped")
    compute = MagicMock(return_value=[{"rank": 1}])

    with patch(f"{MODULE}.get_redis_client", return_value=client):
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute
        )

    assert result == [{"rank": 1}]
    compute.assert_called_once()


def test_cache_writes_use_ttl():
    client, _ = _fake_redis()
    with patch(f"{MODULE}.get_redis_client", return_value=client):
        cached_group_payload(
            market="US", name="movers", params="period=1w:limit=10",
            compute=lambda: {"gainers": [{"rank": 1}], "losers": []},
            should_cache=lambda v: bool(v.get("gainers") or v.get("losers")),
        )
    _, ttl, _ = client.setex.call_args[0]
    assert ttl == TTL_SECONDS


def test_matrix_can_use_short_metadata_ttl():
    client, _ = _fake_redis()
    with patch(f'{MODULE}.get_redis_client', return_value=client):
        cached_group_payload(market='US', name='matrix', params='run=1',
            compute=lambda: {'available': True}, ttl_seconds=60)
    assert client.setex.call_args.args[1] == 60


def test_a_cache_restart_cannot_reuse_the_epoch_of_a_late_write():
    """A request that read epoch 1 before redis-cache restarted must not write its
    old result under the key the next publication makes current."""
    cache, cache_store = _fake_redis()
    broker, _ = _fake_redis()

    def compute_old_rankings():
        cache_store.clear()  # redis-cache restarts empty mid-request
        bump_group_rankings_epoch("US")  # then new rankings are published
        return [{"rank": "old"}]

    with patch(f"{MODULE}.get_redis_client", return_value=cache), patch(
        f"{MODULE}.get_coordination_redis_client", return_value=broker, create=True
    ):
        bump_group_rankings_epoch("US")
        cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=compute_old_rankings
        )
        result = cached_group_payload(
            market="US", name="rankings", params="limit=197", compute=lambda: [{"rank": "new"}]
        )

    assert result == [{"rank": "new"}]

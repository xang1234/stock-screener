"""Unit tests for ProviderCircuitBreaker.

Tests the state machine semantics (closed → open → half_open → closed/open).
Tests taking ``new_breaker`` run twice: on the in-process fallback, and on
the Lua scripts against a throwaway redis-server, so the two stay in parity.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import redis

from app.services.provider_circuit_breaker import (
    CircuitOpenError,
    ProviderCircuitBreaker,
)


def _no_redis() -> ProviderCircuitBreaker:
    """Return a breaker pinned to the in-process fallback path."""
    return ProviderCircuitBreaker(redis_client_factory=lambda: None)


@pytest.fixture(scope="module")
def redis_client():
    import os
    import tempfile

    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")
    # Short path under /tmp so macOS stays within the 104-byte Unix socket limit.
    with tempfile.TemporaryDirectory(prefix="redis-", dir="/tmp") as socket_dir:
        socket_path = os.path.join(socket_dir, "r.sock")
        server = subprocess.Popen(
            [
                "redis-server",
                "--port", "0",
                "--unixsocket", socket_path,
                "--unixsocketperm", "700",
                "--save", "",
                "--appendonly", "no",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        conn = redis.Redis(unix_socket_path=socket_path)
        ready = False
        try:
            for _ in range(50):
                if server.poll() is not None:
                    raise RuntimeError(f"redis-server exited early with code {server.returncode}")
                try:
                    if conn.ping():
                        ready = True
                        break
                except redis.ConnectionError:
                    time.sleep(0.1)
            if not ready:
                raise RuntimeError("redis-server did not become ready on Unix socket")
            yield conn
        finally:
            server.terminate()
            server.wait()


@pytest.fixture
def redis_breaker(redis_client):
    redis_client.flushall()
    return lambda: ProviderCircuitBreaker(redis_client_factory=lambda: redis_client)


@pytest.fixture(params=["memory", "redis"])
def new_breaker(request):
    if request.param == "memory":
        return _no_redis
    return request.getfixturevalue("redis_breaker")


def _fake_clock(monkeypatch, start: float = 1000.0) -> SimpleNamespace:
    """Pin the breaker module's ``time.time()``; advance it via ``clock.now``."""
    clock = SimpleNamespace(now=start)
    monkeypatch.setattr(
        "app.services.provider_circuit_breaker.time",
        SimpleNamespace(time=lambda: clock.now),
    )
    return clock


class TestStateMachine:
    def test_starts_closed(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 3
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            assert breaker.check("finviz", "US") == "closed"

    def test_trips_to_open_at_threshold(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 3
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            for _ in range(3):
                breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "open"

    def test_below_threshold_stays_closed(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 3
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "closed"

    def test_success_resets_consecutive_counter(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 3
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            breaker.record_success("finviz", "US")
            # Two more 429s should not trip — counter was reset.
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "closed"

    def test_open_promotes_to_half_open_after_cooldown(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 0  # immediate cooldown
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"

    def test_half_open_only_admits_one_probe(self, new_breaker, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            # Second check during half-open without success/429 should refuse.
            assert breaker.check("finviz", "US") == "open"

    def test_unreported_probe_expires_after_cooldown(self, monkeypatch):
        # Matches the Redis probe key's ``EX cooldown``: a probe whose caller
        # never reports back must not wedge the in-process breaker open.
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            breaker = _no_redis()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            # Take the probe off the open boundary, so expiry is measured from
            # the probe, not from opened_at.
            clock.now = 1080.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            clock.now = 1139.0
            assert breaker.check("finviz", "US") == "open"
            clock.now = 1140.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            # The re-issued probe holds its own lease, which also expires.
            clock.now = 1199.0
            assert breaker.check("finviz", "US") == "open"
            clock.now = 1200.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            breaker.record_success("finviz", "US")
            assert breaker.check("finviz", "US") == "closed"

    def test_zero_cooldown_still_admits_one_probe_at_a_time(self, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 0
            breaker = _no_redis()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"
            assert breaker.check("finviz", "US") == "open"
            clock.now += 1
            assert breaker.check("finviz", "US") == "half_open_probe"

    def test_reports_while_open_leave_the_cooldown_alone(self, monkeypatch):
        # Matches Redis: a 429 or success from a call that started before the
        # trip neither pushes opened_at forward nor clears the count.
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            breaker = _no_redis()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            entry = breaker._fallback_state[breaker.state_key("finviz", "US")]
            clock.now = 1040.0
            breaker.record_success("finviz", "US")
            assert entry["consecutive_429"] == 2
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            assert breaker.check("finviz", "US") == "half_open_probe"

    def test_failed_probe_restarts_cooldown_from_the_failure(self, new_breaker, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            clock.now = 1090.0
            assert breaker.record_429("finviz", "US") is True
            clock.now = 1149.0
            assert breaker.check("finviz", "US") == "open"
            clock.now = 1150.0
            assert breaker.check("finviz", "US") == "half_open_probe"

    def test_half_open_success_closes_circuit(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 0
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"
            breaker.record_success("finviz", "US")
            assert breaker.check("finviz", "US") == "closed"

    def test_half_open_failure_reopens(self, new_breaker):
        # Use a non-zero cooldown so we can observe the "open" gate before
        # the auto-promotion path fires again.
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 0  # first promotion immediate
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"
            # Once the probe fires, raise the cooldown so a subsequent 429
            # actually pauses the breaker rather than instantly re-promoting.
            s.circuit_breaker_cooldown_us = 60
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "open"

    def test_disabled_breaker_always_closed(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = False
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            for _ in range(10):
                breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "closed"


class TestPerMarketIsolation:
    def test_cn_cooldown_uses_market_specific_setting(self):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_cn = 17
            breaker = _no_redis()
            assert breaker.cooldown_s("CN") == 17

    def test_different_markets_dont_share_state(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            s.circuit_breaker_cooldown_hk = 60
            breaker = new_breaker()
            # Trip US.
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "open"
            # HK still closed.
            assert breaker.check("finviz", "HK") == "closed"

    def test_different_providers_dont_share_state(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("yfinance", "US")
            breaker.record_429("yfinance", "US")
            assert breaker.check("yfinance", "US") == "open"
            assert breaker.check("finviz", "US") == "closed"


class TestRaiseIfOpen:
    def test_raises_when_open(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            with pytest.raises(CircuitOpenError) as exc_info:
                breaker.raise_if_open("finviz", "US")
            assert exc_info.value.provider == "finviz"
            assert exc_info.value.market == "US"

    def test_returns_when_closed(self, new_breaker):
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 3
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            assert breaker.raise_if_open("finviz", "US") == "closed"

    def test_reports_the_time_left_in_the_cooldown(self, new_breaker, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1020.0
            with pytest.raises(CircuitOpenError) as exc_info:
                breaker.raise_if_open("finviz", "US")
            assert exc_info.value.reopens_in_s == pytest.approx(40.0)

    def test_a_held_probe_reports_its_lease(self, new_breaker, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            assert breaker.raise_if_open("finviz", "US") == "half_open_probe"
            with pytest.raises(CircuitOpenError) as exc_info:
                breaker.raise_if_open("finviz", "US")
            assert exc_info.value.reopens_in_s == pytest.approx(60.0, abs=1.0)


class TestRedisKeys:
    def test_no_breaker_key_outlives_its_ttl(self, redis_breaker, redis_client):
        def ttl_less_keys():
            return [key for key in redis_client.keys("*") if redis_client.ttl(key) < 0]

        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 2
            s.circuit_breaker_cooldown_us = 0
            breaker = redis_breaker()
            breaker.record_success("finviz", "US")
            assert redis_client.keys("*") == []  # a healthy call writes nothing
            breaker.record_429("finviz", "US")
            breaker.record_success("finviz", "US")
            assert ttl_less_keys() == []
            breaker.record_429("finviz", "US")
            breaker.record_429("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"
            breaker.record_success("finviz", "US")
            assert ttl_less_keys() == []
            assert breaker.check("finviz", "US") == "closed"

    def test_probe_acquisition_refreshes_state_key_ttl(self, redis_breaker, redis_client, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = redis_breaker()
            breaker.record_429("finviz", "US")
            state_key = breaker.state_key("finviz", "US")
            probe_key = breaker.probe_key("finviz", "US")
            # Simulate the state key being close to expiry when cooldown elapses.
            redis_client.expire(state_key, 2)
            clock.now = 1060.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            assert redis_client.ttl(state_key) >= redis_client.ttl(probe_key)

    def test_release_probe_frees_slot_without_reopening(self, new_breaker, monkeypatch):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            assert breaker.check("finviz", "US") == "half_open_probe"
            assert breaker.check("finviz", "US") == "open"
            breaker.release_probe("finviz", "US")
            assert breaker.check("finviz", "US") == "half_open_probe"

    def test_expired_probe_cannot_release_or_resolve_replacement_probe(
        self, new_breaker, monkeypatch
    ):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 1
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1002.0

            state_a, token_a = breaker.acquire_probe("finviz", "US")
            assert state_a == "half_open_probe"
            assert token_a

            # Wait for A's 1s lease to expire in both memory and real Redis.
            clock.now = 1005.0
            time.sleep(1.1)

            state_b, token_b = breaker.acquire_probe("finviz", "US")
            assert state_b == "half_open_probe"
            assert token_b and token_b != token_a

            # A's stale release, success, and 429 must not disturb B's probe.
            breaker.release_probe("finviz", "US", probe_token=token_a)
            assert breaker.acquire_probe("finviz", "US")[0] == "open"

            breaker.record_success("finviz", "US", probe_token=token_a)
            assert breaker.acquire_probe("finviz", "US")[0] == "open"

            breaker.record_429("finviz", "US", probe_token=token_a)
            assert breaker.acquire_probe("finviz", "US")[0] == "open"

            # B's own completion closes the circuit.
            breaker.record_success("finviz", "US", probe_token=token_b)
            assert breaker.acquire_probe("finviz", "US")[0] == "closed"

            # Even after B closes the circuit, A's stale probe token must not
            # trip or clear a new 429 count on the closed circuit.
            s.circuit_breaker_threshold = 2
            breaker.record_429("finviz", "US", probe_token="")
            breaker.record_success("finviz", "US", probe_token=token_a)
            breaker.record_429("finviz", "US", probe_token=token_a)
            assert breaker.acquire_probe("finviz", "US")[0] == "closed"
            # One more real 429 still trips the threshold of 2 (proving A's late
            # success did not wipe the earlier real 429).
            assert breaker.record_429("finviz", "US", probe_token="") is True

    def test_reports_while_open_leave_cooldown_unchanged_in_both_backends(
        self, new_breaker, monkeypatch
    ):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1030.0
            breaker.record_429("finviz", "US")
            breaker.record_success("finviz", "US")
            with pytest.raises(CircuitOpenError) as exc_info:
                breaker.raise_if_open("finviz", "US")
            assert exc_info.value.reopens_in_s == pytest.approx(30.0, abs=1.0)

    def test_finviz_rate_limited_call_releases_probe_when_rate_limiter_wait_raises(
        self, new_breaker, monkeypatch
    ):
        import app.services.provider_circuit_breaker as breaker_module
        from app.services.finviz_service import FinvizService
        from app.services.rate_limiter import RateLimitTimeoutError

        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 60
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1060.0
            monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)

            class _TimingOutLimiter:
                def wait_for_market(self, *_args, **_kwargs):
                    raise RateLimitTimeoutError("timed out waiting for slot")

            service = FinvizService(rate_limiter=_TimingOutLimiter())
            with pytest.raises(RateLimitTimeoutError):
                service._rate_limited_call(lambda: "ok", market="US")

            # Probe must be released so the next caller can probe immediately.
            state, token = breaker.acquire_probe("finviz", "US")
            assert state == "half_open_probe"
            assert token

    def test_renew_probe_extends_active_lease_and_rejects_stale_owner(
        self, new_breaker, monkeypatch
    ):
        clock = _fake_clock(monkeypatch)
        with patch("app.services.provider_circuit_breaker.settings") as s:
            s.circuit_breaker_enabled = True
            s.circuit_breaker_threshold = 1
            s.circuit_breaker_cooldown_us = 2
            breaker = new_breaker()
            breaker.record_429("finviz", "US")
            clock.now = 1003.0

            state_a, token_a = breaker.acquire_probe("finviz", "US")
            assert state_a == "half_open_probe"
            assert token_a

            # Renew halfway through the 2s lease; another caller stays blocked past original expiry.
            clock.now = 1004.2
            time.sleep(1.2)
            assert breaker.renew_probe("finviz", "US", probe_token=token_a) is True
            assert breaker.renew_probe("finviz", "US", probe_token="wrong-token") is False

            clock.now = 1005.4
            time.sleep(1.1)
            assert breaker.acquire_probe("finviz", "US")[0] == "open"
            breaker.record_success("finviz", "US", probe_token=token_a)
            assert breaker.acquire_probe("finviz", "US")[0] == "closed"
            assert breaker.renew_probe("finviz", "US", probe_token=token_a) is False


class TestKeyHelpers:
    def test_state_key_format(self):
        assert ProviderCircuitBreaker.state_key("finviz", "US") == "circuit:finviz:us"
        assert ProviderCircuitBreaker.state_key("yfinance", "HK") == "circuit:yfinance:hk"
        assert ProviderCircuitBreaker.state_key("finviz", None) == "circuit:finviz:shared"

    def test_probe_key_distinct_from_state(self):
        assert ProviderCircuitBreaker.probe_key("finviz", "US") != ProviderCircuitBreaker.state_key("finviz", "US")

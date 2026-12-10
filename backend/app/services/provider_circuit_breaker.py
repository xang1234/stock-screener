"""Provider×market circuit breaker for transient 429 storms.

When an upstream provider (yfinance, finviz) sustains 429s for a single
market, every in-flight batch independently sleeps through its exponential
backoff. The breaker stores `closed | open | half_open` state in Redis so
all Celery workers agree, and short-circuits doomed calls until the
cooldown expires. State is per-(provider, market), so an open circuit on
``finviz:hk`` doesn't pause ``finviz:us``.

When no Redis client is available, the same state machine runs in-process
(per worker, not shared). A Redis error mid-call is treated as closed, so
callers fall back to the underlying rate-limiter backoff.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Optional

from ..config import settings
from ..tasks.market_queues import market_suffix
from .rate_limiter import RateLimitTimeoutError

logger = logging.getLogger(__name__)


class CircuitOpenError(RateLimitTimeoutError):
    """Raised when the breaker for (provider, market) is open.

    Subclasses ``RateLimitTimeoutError`` so existing call sites that catch
    the latter continue to handle this gracefully; new code can match the
    subclass to log "circuit open, skipping" cleanly.
    """

    def __init__(self, provider: str, market: Optional[str], reopens_in_s: float):
        self.provider = provider
        self.market = market
        self.reopens_in_s = reopens_in_s
        super().__init__(
            f"Circuit open for {provider}:{market_suffix(market)}; "
            f"reopens in {reopens_in_s:.1f}s"
        )


# Each Lua script reads and moves the state in one atomic round trip, so
# concurrent workers never act on a state another worker has just changed.
#
# KEYS[1] = state hash (e.g., "circuit:finviz:us"); a missing hash is closed
# KEYS[2] = half-open probe lock
# KEYS[3] = daily trip/close event counter (record scripts only)

# ARGV[1] = now (epoch seconds), ARGV[2] = cooldown seconds, ARGV[3] = probe token.
# Returns {state, reopens_in_s}; promotes open→half_open after the cooldown.
_LUA_CHECK = """
local state = redis.call('HGET', KEYS[1], 'state')
if state ~= 'open' and state ~= 'half_open' then
    return {'closed', '0'}
end

local cooldown = tonumber(ARGV[2])
if state == 'open' then
    local opened_at = tonumber(redis.call('HGET', KEYS[1], 'opened_at') or '0')
    local remaining = cooldown - (tonumber(ARGV[1]) - opened_at)
    if remaining > 0 then
        return {'open', tostring(remaining)}
    end
    redis.call('HSET', KEYS[1], 'state', 'half_open')
end

-- One probe at a time. The lease frees a probe whose caller never reports
-- back, and lasts at least 1 s because SET rejects EX 0. Refresh the state
-- hash TTL so it cannot expire while the probe lease is still active.
local lease = math.max(math.ceil(cooldown), 1)
if redis.call('SET', KEYS[2], ARGV[3], 'NX', 'EX', lease) then
    redis.call('EXPIRE', KEYS[1], math.max(lease * 2, 60))
    return {'half_open_probe', '0'}
end
return {'open', tostring(math.max(redis.call('PTTL', KEYS[2]), 0) / 1000)}
"""

# ARGV[1] = now, ARGV[2] = threshold, ARGV[3] = state TTL, ARGV[4] = event TTL,
# ARGV[5] = 'any' | 'owned', ARGV[6] = probe token.
# Returns {state_before, state_after}. A failed probe or the threshold-th
# 429 opens the circuit; a 429 while already open keeps the cooldown.
_LUA_RECORD_429 = """
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
if ARGV[5] == 'owned' then
    if ARGV[6] ~= '' then
        if state ~= 'half_open' or redis.call('GET', KEYS[2]) ~= ARGV[6] then
            return {state, state}
        end
    elseif state == 'half_open' then
        return {state, state}
    end
end
local consecutive = redis.call('HINCRBY', KEYS[1], 'consecutive_429', 1)
local after = state
if state == 'half_open' or (state ~= 'open' and consecutive >= tonumber(ARGV[2])) then
    after = 'open'
    redis.call('HSET', KEYS[1], 'state', 'open', 'opened_at', ARGV[1])
    redis.call('DEL', KEYS[2])
    redis.call('INCR', KEYS[3])
    redis.call('EXPIRE', KEYS[3], ARGV[4])
end
redis.call('EXPIRE', KEYS[1], ARGV[3])
return {state, after}
"""

# ARGV[1] = event TTL, ARGV[2] = 'any' | 'owned', ARGV[3] = probe token.
# Returns the state before the call (or 'stale_probe' when an expired/non-owner
# caller attempts to alter state). Closed with no 429s is the same as no hash,
# so deleting it resets the count and closes a half-open circuit without
# leaving a key behind. A late success leaves an open circuit alone.
_LUA_RECORD_SUCCESS = """
local state = redis.call('HGET', KEYS[1], 'state') or 'closed'
if ARGV[2] == 'owned' then
    if ARGV[3] ~= '' then
        if state ~= 'half_open' or redis.call('GET', KEYS[2]) ~= ARGV[3] then
            return 'stale_probe'
        end
    elseif state == 'half_open' then
        return 'stale_probe'
    end
end
if state == 'open' then
    return state
end
redis.call('DEL', KEYS[1])
if state == 'half_open' then
    redis.call('DEL', KEYS[2])
    redis.call('INCR', KEYS[3])
    redis.call('EXPIRE', KEYS[3], ARGV[1])
end
return state
"""

# KEYS[1] = probe lock. ARGV[1] = 'any' | 'owned', ARGV[2] = probe token.
_LUA_RELEASE_PROBE = """
if ARGV[1] == 'any' or (ARGV[2] ~= '' and redis.call('GET', KEYS[1]) == ARGV[2]) then
    return redis.call('DEL', KEYS[1])
end
return 0
"""

# KEYS[1] = state hash, KEYS[2] = probe lock.
# ARGV[1] = cooldown seconds, ARGV[2] = probe token.
# Extends an active half-open probe lease only if the caller still owns it.
_LUA_RENEW_PROBE = """
if ARGV[2] ~= '' and redis.call('HGET', KEYS[1], 'state') == 'half_open'
    and redis.call('GET', KEYS[2]) == ARGV[2] then
    local lease = math.max(math.ceil(tonumber(ARGV[1])), 1)
    redis.call('EXPIRE', KEYS[2], lease)
    redis.call('EXPIRE', KEYS[1], math.max(lease * 2, 60))
    return 1
end
return 0
"""

_EVENTS_TTL_S = 90 * 86400


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else value


class ProviderCircuitBreaker:
    """Distributed (provider, market) circuit breaker on top of Redis."""

    _COOLDOWN_DEFAULTS_S = {
        "US": 120,
        "HK": 300,
        "IN": 300,
        "JP": 300,
        "KR": 300,
        "TW": 300,
        "CN": 300,
    }

    def __init__(self, redis_client_factory=None):
        self._redis_client_factory = redis_client_factory
        self._fallback_lock = threading.Lock()
        self._fallback_state: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(getattr(settings, "circuit_breaker_enabled", True))

    @property
    def threshold(self) -> int:
        return int(getattr(settings, "circuit_breaker_threshold", 3) or 3)

    def cooldown_s(self, market: Optional[str]) -> int:
        if market:
            attr = f"circuit_breaker_cooldown_{market.lower()}"
            override = getattr(settings, attr, None)
            # Explicit ``is not None`` so a configured ``0`` cooldown
            # (typically only used in tests) is honoured.
            if override is not None:
                return int(override)
            return self._COOLDOWN_DEFAULTS_S.get(market.upper(), 300)
        return 120

    # ------------------------------------------------------------------
    # Key helpers
    # ------------------------------------------------------------------
    @staticmethod
    def state_key(provider: str, market: Optional[str]) -> str:
        return f"circuit:{provider}:{market_suffix(market)}"

    @staticmethod
    def probe_key(provider: str, market: Optional[str]) -> str:
        return f"circuit:{provider}:{market_suffix(market)}:probe"

    @staticmethod
    def events_key(provider: str, market: Optional[str], day: Optional[str] = None) -> str:
        from datetime import datetime
        day = day or datetime.now().strftime("%Y%m%d")
        return f"circuit:events:{provider}:{market_suffix(market)}:{day}"

    # ------------------------------------------------------------------
    # Redis access
    # ------------------------------------------------------------------
    def _redis(self):
        if self._redis_client_factory is not None:
            try:
                return self._redis_client_factory()
            except Exception:
                return None
        try:
            from .redis_pool import get_coordination_redis_client
            return get_coordination_redis_client()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------
    def check(self, provider: str, market: Optional[str]) -> str:
        """Return resolved state: ``closed``, ``open``, or ``half_open_probe``.

        ``open`` means callers should bail (raise ``CircuitOpenError`` or
        skip). ``half_open_probe`` admits exactly one probe call; the
        caller must invoke ``record_success`` or ``record_429`` afterwards
        so the breaker can transition.
        """
        return self._check_with_remaining(provider, market)[0]

    def acquire_probe(self, provider: str, market: Optional[str]) -> tuple[str, Optional[str]]:
        """Like ``check``, also returning an ownership token for a half-open probe.

        Returns ``("closed", "")``, ``("open", None)``, or
        ``("half_open_probe", token)``. Pass ``probe_token=token`` to
        ``record_success``, ``record_429``, and ``release_probe`` so an expired
        probe cannot disturb a replacement probe.
        """
        state, _, token = self._check_with_remaining(provider, market)
        return state, token

    def raise_if_open(self, provider: str, market: Optional[str]) -> str:
        """Like ``check`` but raises ``CircuitOpenError`` when open.

        Returns the resolved state when the call may proceed (``closed`` or
        ``half_open_probe``).
        """
        state, remaining, _ = self._check_with_remaining(provider, market)
        if state == "open":
            raise CircuitOpenError(provider, market, remaining)
        return state

    def acquire_probe_or_raise(self, provider: str, market: Optional[str]) -> str:
        """Like ``raise_if_open``, returning the probe ownership token (or ``""`` when closed)."""
        state, remaining, token = self._check_with_remaining(provider, market)
        if state == "open":
            raise CircuitOpenError(provider, market, remaining)
        return token or ""

    def _check_with_remaining(
        self, provider: str, market: str | None
    ) -> tuple[str, float, Optional[str]]:
        """Return the resolved state, seconds until reopen, and probe ownership token."""
        if not self.enabled:
            return "closed", 0.0, ""
        token = uuid.uuid4().hex
        client = self._redis()
        if client is None:
            return self._fallback_check(provider, market, token)
        try:
            result = client.register_script(_LUA_CHECK)(
                keys=[self.state_key(provider, market), self.probe_key(provider, market)],
                args=[time.time(), self.cooldown_s(market), token],
            )
            state, remaining = self._decode_check_result(result)
            if state == "half_open_probe":
                return state, remaining, token
            if state == "open":
                return state, remaining, None
            return state, remaining, ""
        except Exception as exc:
            logger.debug("CircuitBreaker.check: Redis error (%s); treating as closed", exc)
            return "closed", 0.0, ""

    def record_429(
        self,
        provider: str,
        market: Optional[str],
        *,
        probe_token: Optional[str] = None,
    ) -> bool:
        """Increment consecutive-429 counter; trip to ``open`` at threshold.

        Returns whether the circuit is open after this call, so a caller can
        react to a trip without a ``check`` that would claim the probe.
        """
        if not self.enabled:
            return False
        client = self._redis()
        if client is None:
            return self._fallback_record_429(provider, market, probe_token)
        cooldown = self.cooldown_s(market)
        token_mode = "any" if probe_token is None else "owned"
        try:
            before, after = map(_text, client.register_script(_LUA_RECORD_429)(
                keys=self._record_keys(provider, market),
                args=[
                    time.time(),
                    self.threshold,
                    max(int(cooldown * 2), 60),
                    _EVENTS_TTL_S,
                    token_mode,
                    probe_token or "",
                ],
            ))
        except Exception as exc:
            logger.debug("CircuitBreaker.record_429: Redis error: %s", exc)
            return False
        if before == "half_open" and after == "open":
            logger.info(
                "CircuitBreaker: half-open probe failed for %s:%s; reopening",
                provider, market_suffix(market),
            )
        elif before != after:
            logger.warning(
                "CircuitBreaker: tripping OPEN for %s:%s (threshold=%d, cooldown=%ds)",
                provider, market_suffix(market), self.threshold, cooldown,
            )
        return after == "open"

    def record_success(
        self,
        provider: str,
        market: Optional[str],
        *,
        probe_token: Optional[str] = None,
    ) -> None:
        """Reset counter; promote half_open → closed when applicable."""
        if not self.enabled:
            return
        client = self._redis()
        if client is None:
            self._fallback_record_success(provider, market, probe_token)
            return
        token_mode = "any" if probe_token is None else "owned"
        try:
            before = _text(client.register_script(_LUA_RECORD_SUCCESS)(
                keys=self._record_keys(provider, market),
                args=[_EVENTS_TTL_S, token_mode, probe_token or ""],
            ))
        except Exception as exc:
            logger.debug("CircuitBreaker.record_success: Redis error: %s", exc)
            return
        if before == "half_open":
            logger.info(
                "CircuitBreaker: closing %s:%s after successful probe",
                provider, market_suffix(market),
            )

    def release_probe(
        self,
        provider: str,
        market: Optional[str],
        *,
        probe_token: Optional[str] = None,
    ) -> None:
        """Release an unused half-open probe lease without reopening the circuit."""
        if not self.enabled:
            return
        client = self._redis()
        if client is None:
            self._fallback_release_probe(provider, market, probe_token)
            return
        token_mode = "any" if probe_token is None else "owned"
        try:
            client.register_script(_LUA_RELEASE_PROBE)(
                keys=[self.probe_key(provider, market)],
                args=[token_mode, probe_token or ""],
            )
        except Exception as exc:
            logger.debug("CircuitBreaker.release_probe: Redis error: %s", exc)

    def renew_probe(
        self,
        provider: str,
        market: Optional[str],
        *,
        probe_token: Optional[str],
    ) -> bool:
        """Extend an active half-open probe lease while the caller still owns it."""
        if not self.enabled or not probe_token:
            return False
        client = self._redis()
        if client is None:
            return self._fallback_renew_probe(provider, market, probe_token)
        try:
            renewed = client.register_script(_LUA_RENEW_PROBE)(
                keys=[self.state_key(provider, market), self.probe_key(provider, market)],
                args=[self.cooldown_s(market), probe_token],
            )
            return bool(renewed)
        except Exception as exc:
            logger.debug("CircuitBreaker.renew_probe: Redis error: %s", exc)
            return False

    def reset(self, provider: str, market: Optional[str]) -> None:
        """Force-reset state (admin/test helper)."""
        client = self._redis()
        if client is None:
            with self._fallback_lock:
                self._fallback_state.pop(self._fallback_key(provider, market), None)
            return
        try:
            client.delete(self.state_key(provider, market))
            client.delete(self.probe_key(provider, market))
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _record_keys(self, provider: str, market: str | None) -> list[str]:
        return [
            self.state_key(provider, market),
            self.probe_key(provider, market),
            self.events_key(provider, market),
        ]

    @staticmethod
    def _decode_check_result(result) -> tuple[str, float]:
        try:
            return _text(result[0]), float(_text(result[1]))
        except Exception:
            return "closed", 0.0

    # --- in-process fallback (Redis-unavailable) ----------------------
    def _fallback_key(self, provider: str, market: Optional[str]) -> str:
        return self.state_key(provider, market)

    def _fallback_owns_probe(
        self,
        entry: dict,
        now: float,
        market: Optional[str],
        probe_token: Optional[str],
    ) -> bool:
        if probe_token is None:
            return True
        if not probe_token:
            return False
        lease = max(self.cooldown_s(market), 1)
        return (
            entry.get("probe_token") == probe_token
            and "probe_at" in entry
            and (now - entry["probe_at"]) < lease
        )

    def _fallback_check(
        self, provider: str, market: Optional[str], token: str
    ) -> tuple[str, float, Optional[str]]:
        with self._fallback_lock:
            entry = self._fallback_state.get(self._fallback_key(provider, market))
            if not entry or entry["state"] not in ("open", "half_open"):
                return "closed", 0.0, ""
            now = time.time()
            cooldown = self.cooldown_s(market)
            if entry["state"] == "open":
                remaining = cooldown - (now - entry["opened_at"])
                if remaining > 0:
                    return "open", remaining, None
                entry["state"] = "half_open"
            # Like the Redis probe key's EX, a probe whose caller never
            # reports back expires after one cooldown. The lease is at
            # least 1 s, so a zero cooldown still admits one probe at a time.
            lease = max(cooldown, 1)
            if "probe_at" in entry and now - entry["probe_at"] < lease:
                return "open", lease - (now - entry["probe_at"]), None
            entry["probe_at"] = now
            entry["probe_token"] = token
            return "half_open_probe", 0.0, token

    def _fallback_record_429(
        self, provider: str, market: Optional[str], probe_token: Optional[str] = None
    ) -> bool:
        with self._fallback_lock:
            key = self._fallback_key(provider, market)
            entry = self._fallback_state.get(key)
            now = time.time()
            state = entry["state"] if entry else "closed"
            if probe_token is not None:
                if probe_token != "":
                    if state != "half_open" or not self._fallback_owns_probe(
                        entry, now, market, probe_token
                    ):
                        return state == "open"
                elif state == "half_open":
                    return False
            if entry is None:
                entry = self._fallback_state.setdefault(
                    key,
                    {"state": "closed", "consecutive_429": 0, "opened_at": 0.0},
                )
            entry["consecutive_429"] += 1
            if entry["state"] == "half_open":
                entry["state"] = "open"
                entry["opened_at"] = now
                entry.pop("probe_at", None)
                entry.pop("probe_token", None)
            elif entry["state"] != "open" and entry["consecutive_429"] >= self.threshold:
                # As in Redis, a 429 while already open keeps the cooldown.
                entry["state"] = "open"
                entry["opened_at"] = now
            return entry["state"] == "open"

    def _fallback_record_success(
        self, provider: str, market: Optional[str], probe_token: Optional[str] = None
    ) -> None:
        with self._fallback_lock:
            key = self._fallback_key(provider, market)
            entry = self._fallback_state.get(key)
            state = entry["state"] if entry else "closed"
            if probe_token is not None:
                if probe_token != "":
                    if state != "half_open" or not self._fallback_owns_probe(
                        entry, time.time(), market, probe_token
                    ):
                        return
                elif state == "half_open":
                    return
            if not entry or entry["state"] == "open":
                return  # as in Redis: a late success does not touch an open circuit
            if entry["state"] == "half_open":
                entry["state"] = "closed"
            entry["consecutive_429"] = 0
            entry.pop("probe_at", None)
            entry.pop("probe_token", None)

    def _fallback_release_probe(
        self, provider: str, market: Optional[str], probe_token: Optional[str] = None
    ) -> None:
        with self._fallback_lock:
            entry = self._fallback_state.get(self._fallback_key(provider, market))
            if not entry or entry.get("state") != "half_open":
                return
            if not self._fallback_owns_probe(entry, time.time(), market, probe_token):
                return
            entry.pop("probe_at", None)
            entry.pop("probe_token", None)

    def _fallback_renew_probe(
        self, provider: str, market: Optional[str], probe_token: str
    ) -> bool:
        with self._fallback_lock:
            entry = self._fallback_state.get(self._fallback_key(provider, market))
            now = time.time()
            if (
                not entry
                or entry.get("state") != "half_open"
                or not self._fallback_owns_probe(entry, now, market, probe_token)
            ):
                return False
            entry["probe_at"] = now
            return True


# Module-level singleton
_default_breaker: Optional[ProviderCircuitBreaker] = None
_default_breaker_lock = threading.Lock()


def get_circuit_breaker() -> ProviderCircuitBreaker:
    """Return the process-wide ProviderCircuitBreaker singleton."""
    global _default_breaker
    if _default_breaker is None:
        with _default_breaker_lock:
            if _default_breaker is None:
                _default_breaker = ProviderCircuitBreaker()
    return _default_breaker

"""How the fetcher's batch paths pulse the circuit breaker."""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yfinance as yf

import app.services.provider_circuit_breaker as breaker_module
import app.services.rate_budget_policy as policy_module
from app.config import settings
from app.services.bulk_data_fetcher import BulkDataFetcher
from app.services.provider_circuit_breaker import ProviderCircuitBreaker


def _fetch_fundamentals(monkeypatch, symbols, rate_limited, batch_size, breaker=None, sleeps=None,
                        error="429 Too Many Requests", market="US"):
    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "circuit_breaker_threshold", 3)
    breaker = breaker or ProviderCircuitBreaker(redis_client_factory=lambda: None)
    monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)

    policy_429s = []
    monkeypatch.setattr(
        policy_module,
        "get_rate_budget_policy",
        lambda: SimpleNamespace(
            get_backoff_params=lambda *_: {"base_s": 60, "max_s": 480, "factor": 2.0},
            record_429=lambda *args: policy_429s.append(args),
        ),
    )
    monkeypatch.setattr(time, "sleep", (sleeps if sleeps is not None else []).append)

    fetched_batches = []

    def fake_tickers(symbols_str, **_kwargs):
        batch = symbols_str.split()
        fetched_batches.append(batch)
        return SimpleNamespace(tickers={s: _Ticker(s, rate_limited, error) for s in batch})

    monkeypatch.setattr(yf, "Tickers", fake_tickers)
    no_wait = SimpleNamespace(wait_for_market=lambda *a, **k: None, wait=lambda *a, **k: None)
    results = BulkDataFetcher(rate_limiter=no_wait).fetch_batch_fundamentals(
        symbols,
        batch_size=batch_size,
        include_quarterly=False,
        delay_per_ticker=0,
        market=market,
    )
    return results, fetched_batches, policy_429s


class _Ticker:
    def __init__(self, symbol, rate_limited, error):
        self._rate_limited = symbol in rate_limited
        self._error = error

    @property
    def info(self):
        if self._rate_limited:
            raise RuntimeError(self._error)
        return {"marketCap": 1_000_000}


def test_scattered_429s_do_not_open_breaker(monkeypatch):
    symbols = [f"S{i:02d}" for i in range(50)]
    results, fetched_batches, policy_429s = _fetch_fundamentals(
        monkeypatch, symbols, rate_limited={"S00", "S01", "S02"}, batch_size=25
    )

    assert fetched_batches == [symbols[:25], symbols[25:]]
    assert [s for s, r in results.items() if r.get("error") == "circuit_open"] == []
    assert all(results[s]["market_cap"] == 1_000_000 for s in symbols[25:])
    assert len(policy_429s) == 3  # rate budget still counts every 429


def test_consecutive_rate_limited_batches_open_breaker(monkeypatch):
    symbols = [f"S{i:02d}" for i in range(40)]
    sleeps = []
    results, fetched_batches, _ = _fetch_fundamentals(
        monkeypatch, symbols, rate_limited=set(symbols[:30]), batch_size=10, sleeps=sleeps
    )

    assert fetched_batches == [symbols[:10], symbols[10:20], symbols[20:30]]
    assert all(results[s]["error"] == "circuit_open" for s in symbols[30:])
    # No backoff after the batch that opened the circuit: a sleep as long as
    # the cooldown would let the next batch run as a probe instead of skipping.
    assert sleeps == [60, 120]


def test_half_open_probe_with_one_429_reopens_instead_of_sticking(monkeypatch):
    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "circuit_breaker_threshold", 3)
    breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
    for _ in range(3):
        breaker.record_429("yfinance", "US")
    entry = breaker._fallback_state[breaker.state_key("yfinance", "US")]
    entry["opened_at"] -= breaker.cooldown_s("US")  # cooldown elapsed: next check probes

    symbols = ["S00", "S01", "S02", "S03"]
    _fetch_fundamentals(monkeypatch, symbols, rate_limited={"S00"}, batch_size=4, breaker=breaker)

    # The failed probe reopened the circuit, so after another cooldown it
    # probes again. A stuck half-open circuit would answer "open" forever.
    entry["opened_at"] -= breaker.cooldown_s("US")
    assert breaker.check("yfinance", "US") == "half_open_probe"


def test_half_open_probe_where_every_symbol_fails_does_not_close_the_circuit(monkeypatch):
    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "circuit_breaker_threshold", 3)
    breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
    for _ in range(3):
        breaker.record_429("yfinance", "US")
    entry = breaker._fallback_state[breaker.state_key("yfinance", "US")]
    entry["opened_at"] -= breaker.cooldown_s("US")

    symbols = ["S00", "S01"]
    _fetch_fundamentals(monkeypatch, symbols, rate_limited=set(symbols), batch_size=2,
                        breaker=breaker, error="503 Service Unavailable")

    assert entry["state"] != "closed"
    # The failed probe reopened the circuit, so after another cooldown it probes
    # again rather than answering "open" forever.
    entry["opened_at"] -= breaker.cooldown_s("US")
    assert breaker.check("yfinance", "US") == "half_open_probe"


def test_skipping_the_backoff_does_not_spend_the_recovery_probe(monkeypatch):
    # With no cooldown, an extra check() after the trip would take the probe
    # without fetching, leaving the in-process circuit open for good.
    breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
    monkeypatch.setattr(breaker, "cooldown_s", lambda _market: 0)
    symbols = [f"S{i:02d}" for i in range(40)]
    _results, fetched_batches, _ = _fetch_fundamentals(
        monkeypatch, symbols, rate_limited=set(symbols[:30]), batch_size=10, breaker=breaker
    )

    assert fetched_batches[3] == symbols[30:]  # the fourth batch ran as the probe


def test_a_trip_carried_from_earlier_calls_skips_the_backoff(monkeypatch):
    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "circuit_breaker_threshold", 3)
    breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
    for _ in range(2):  # an earlier fetch's rate-limited batches
        breaker.record_429("yfinance", "US")
    sleeps = []
    symbols = [f"S{i:02d}" for i in range(20)]
    results, fetched_batches, _ = _fetch_fundamentals(
        monkeypatch, symbols, rate_limited=set(symbols[:10]), batch_size=10,
        breaker=breaker, sleeps=sleeps,
    )

    assert fetched_batches == [symbols[:10]]
    assert sleeps == []
    assert all(results[s]["error"] == "circuit_open" for s in symbols[10:])


def test_unmarketed_fundamentals_fetch_never_records_to_the_unchecked_breaker(monkeypatch):
    # market=None skips breaker.check, so any record would drive a circuit nothing reads.
    breaker = MagicMock()
    symbols = [f"S{i:02d}" for i in range(40)]
    _fetch_fundamentals(
        monkeypatch, symbols, rate_limited=set(symbols[:30]), batch_size=10,
        breaker=breaker, market=None,
    )

    assert breaker.method_calls == []


def test_unmarketed_price_fetch_never_records_to_the_unchecked_breaker(monkeypatch):
    breaker = MagicMock()
    monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)
    fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait=lambda *a, **k: None))
    batch_size = fetcher.MIN_PRICE_BATCH_SIZE
    symbols = [f"S{i:02d}" for i in range(2 * batch_size)]
    rate_limited = set(symbols[:batch_size])

    def fake_batch(batch_symbols, *, period, initial_batch_size, market=None):
        return {
            s: {"symbol": s, "price_data": None, "has_error": True, "error": "429 rate limited"}
            if s in rate_limited
            else {"symbol": s, "price_data": object(), "has_error": False, "error": None}
            for s in batch_symbols
        }

    monkeypatch.setattr(fetcher, "_fetch_price_batch_with_retries", fake_batch)
    fetcher._fetch_yfinance_prices_in_batches(
        symbols, period="2y", start_batch_size=batch_size, market=None,
    )

    assert breaker.method_calls == []


def _price_result(symbol, error=None, error_kind=None):
    if error is None:
        return {"symbol": symbol, "price_data": object(), "has_error": False, "error": None}
    return {"symbol": symbol, "price_data": None, "has_error": True, "error": error,
            "error_kind": error_kind}


@pytest.mark.parametrize(
    "outcome, expected",
    [
        ("healthy", ["record_success"]),
        ("a few transient failures", ["record_429"]),
        ("no provider signal", ["record_429"]),
        ("raises", ["record_429"]),
    ],
)
def test_price_probe_batch_always_resolves_the_probe(monkeypatch, outcome, expected):
    # A probe left unreported holds the half-open lock until its lease runs out.
    breaker = MagicMock()
    breaker.acquire_probe.return_value = ("half_open_probe", "tok-probe")
    monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)
    fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait_for_market=lambda *a, **k: None))
    batch_size = fetcher.MIN_PRICE_BATCH_SIZE
    symbols = [f"S{i:02d}" for i in range(batch_size)]

    observed_max_retries = []

    def fake_batch(batch_symbols, *, period, initial_batch_size, market=None, max_retries=None):
        observed_max_retries.append(max_retries)
        if outcome == "raises":
            raise RuntimeError("connection reset")
        if outcome == "a few transient failures":
            return {s: _price_result(s, "429 rate limited" if s in symbols[:3] else None)
                    for s in batch_symbols}
        if outcome == "no provider signal":
            return {s: _price_result(s, "No data found", "no_price_data") for s in batch_symbols}
        return {s: _price_result(s) for s in batch_symbols}

    monkeypatch.setattr(fetcher, "_fetch_price_batch_with_retries", fake_batch)
    def fetch():
        fetcher._fetch_yfinance_prices_in_batches(
            symbols, period="2y", start_batch_size=batch_size, market="US",
        )

    if outcome == "raises":
        with pytest.raises(RuntimeError):
            fetch()
    else:
        fetch()

    assert observed_max_retries == [0]
    assert [name for name, *_ in breaker.method_calls if name.startswith("record_")] == expected


def test_retry_pacing_timeout_retains_partial_price_results(monkeypatch):
    from app.services.rate_limiter import RateLimitTimeoutError

    calls = 0

    def flaky_wait(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls >= 1:
            raise RateLimitTimeoutError("slot timed out")

    fetcher = BulkDataFetcher(rate_limiter=SimpleNamespace(wait=flaky_wait, wait_for_market=flaky_wait))
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    batch_size = fetcher.MIN_PRICE_BATCH_SIZE
    symbols = [f"S{i:03d}" for i in range(2 * batch_size)]
    attempt = 0

    def fake_fetch_batch_prices(chunk, *, period):
        nonlocal attempt
        del period
        attempt += 1
        if attempt == 1:
            # First half fails with 429 so retry splits into 2 chunks; second half succeeds.
            return {
                s: _price_result(s, "429 rate limited" if i < batch_size + 5 else None)
                for i, s in enumerate(chunk)
            }
        # Retry chunk 0 succeeds; retry chunk 1 never runs because flaky_wait raises.
        return {s: _price_result(s) for s in chunk}

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch_batch_prices)

    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=len(symbols), market="US"
    )

    # Initial successes + retry chunk 0 successes are kept; unrun chunk 1 gets rate_limit error.
    succeeded = [s for s, payload in results.items() if not payload.get("has_error")]
    failed = [s for s, payload in results.items() if payload.get("has_error")]
    assert len(succeeded) == len(symbols) - 5
    assert len(failed) == 5
    assert all(results[s]["error_kind"] == "rate_limit" for s in failed)


def test_slow_half_open_fundamentals_batch_renews_probe_and_resolves(monkeypatch):
    import app.services.bulk_data_fetcher as bulk_module

    monkeypatch.setattr(settings, "circuit_breaker_enabled", True)
    monkeypatch.setattr(settings, "circuit_breaker_threshold", 1)
    monkeypatch.setattr(settings, "circuit_breaker_cooldown_us", 10)
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(breaker_module.time, "time", lambda: clock.now)
    monkeypatch.setattr(bulk_module.time, "monotonic", lambda: clock.now)

    breaker = ProviderCircuitBreaker(redis_client_factory=lambda: None)
    breaker.record_429("yfinance", "US")
    clock.now = 1015.0  # cooldown elapsed -> next batch acquires half_open_probe

    monkeypatch.setattr(breaker_module, "get_circuit_breaker", lambda: breaker)

    class _SlowOkTicker:
        @property
        def info(self):
            clock.now += 6.0  # 3 symbols * 6s = 18s > 10s lease without renewal
            return {"marketCap": 1_000_000}

    monkeypatch.setattr(
        bulk_module,
        "_new_yf_tickers",
        lambda symbols: SimpleNamespace(tickers={s: _SlowOkTicker() for s in symbols.split()}),
    )
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(wait=lambda *a, **k: None, wait_for_market=lambda *a, **k: None)
    )

    results = fetcher.fetch_batch_fundamentals(
        ["S0", "S1", "S2"],
        batch_size=3,
        include_quarterly=False,
        delay_between_batches=0,
        delay_per_ticker=0,
        market="US",
    )

    assert len(results) == 3
    assert all(not r.get("has_error") for r in results.values())
    # Because the probe lease was renewed across slow tickers, record_success closed the circuit.
    assert breaker.acquire_probe("yfinance", "US")[0] == "closed"


def test_retry_sub_batches_are_paced_like_batches(monkeypatch):
    events = []
    fetcher = BulkDataFetcher(
        rate_limiter=SimpleNamespace(wait=lambda *a, **k: events.append("wait"))
    )
    monkeypatch.setattr(time, "sleep", lambda _s: events.append("backoff"))
    batch_size = fetcher.MIN_PRICE_BATCH_SIZE
    symbols = [f"S{i:02d}" for i in range(2 * batch_size)]

    def fake_fetch(chunk, period="2y"):
        first_attempt = not events
        events.append(f"fetch {len(chunk)}")
        return {s: _price_result(s, "429 rate limited" if first_attempt else None) for s in chunk}

    monkeypatch.setattr(fetcher, "fetch_batch_prices", fake_fetch)
    results = fetcher._fetch_price_batch_with_retries(
        symbols, period="2y", initial_batch_size=len(symbols),
    )

    assert not any(r["has_error"] for r in results.values())
    assert events == [
        f"fetch {2 * batch_size}", "backoff", f"fetch {batch_size}", "wait", f"fetch {batch_size}",
    ]

from app.tasks.cache_tasks import _active_benchmark_markets
import app.tasks.cache_tasks as cache_tasks


class _FakeQuery:
    def __init__(self, rows):
        self._rows = rows

    def filter(self, *_args, **_kwargs):
        return self

    def all(self):
        return self._rows


class _FakeDB:
    def __init__(self, rows):
        self._rows = rows

    def query(self, *_args, **_kwargs):
        return _FakeQuery(self._rows)


def test_active_benchmark_markets_infers_non_us_when_market_blank():
    db = _FakeDB(
        [
            ("", "XHKG", "0700"),
            (None, "XTKS", "9984"),
            ("US", "NASDAQ", "AAPL"),
        ]
    )

    markets = _active_benchmark_markets(db)

    assert markets == ["HK", "JP", "US"]


def test_active_benchmark_markets_always_includes_us():
    db = _FakeDB([("HK", "XHKG", "0700.HK")])

    markets = _active_benchmark_markets(db)

    assert markets == ["HK", "US"]


def test_warm_spy_cache_returns_error_when_any_market_warm_fails(monkeypatch):
    from datetime import date

    from app.services.cache_manager import BenchmarkWarmResult

    class _FakeCacheManager:
        @staticmethod
        def warm_benchmark_cache(*, period, market):
            if market == "HK" and period == "1y":
                return BenchmarkWarmResult(
                    ok=False, required_date=date(2026, 3, 16), reason="no_benchmark_data",
                )
            return BenchmarkWarmResult(ok=True, required_date=date(2026, 3, 16), latest_date=date(2026, 3, 16))

    class _FakeSession:
        @staticmethod
        def close():
            return None

    monkeypatch.setattr(cache_tasks, "SessionLocal", lambda: _FakeSession())
    monkeypatch.setattr(cache_tasks, "CacheManager", lambda: _FakeCacheManager())
    monkeypatch.setattr(cache_tasks, "_active_benchmark_markets", lambda _db, scope_market=None: ["HK", "US"])
    monkeypatch.setattr(cache_tasks, "format_market_status", lambda: "closed")

    result = cache_tasks.warm_spy_cache()

    assert result["error"] == "Benchmark warm failed for HK:1y (no_benchmark_data: latest none, required 2026-03-16)"
    assert "by_market" in result
    assert result["by_market"]["US"]["2y"] is True


def _run_auto_refresh_on_us_holiday(monkeypatch, market):
    from datetime import date, datetime
    from unittest.mock import MagicMock

    from app.services.price_refresh_planning import PriceRefreshPlan

    # 2026-01-19 is Martin Luther King Jr. Day: NYSE closed, TSE open.
    class _Calendar:
        def market_now(self, market_code, now=None):
            return datetime(2026, 1, 19, 15, 0)

        def is_trading_day(self, market_code, day=None):
            return market_code != "US"

        def last_completed_trading_day(self, market_code, now=None):
            return date(2026, 1, 16)

    planned = []

    def build_plan(_db, **kwargs):
        planned.append(kwargs["effective_market"])
        return PriceRefreshPlan(symbols=(), all_symbols=())

    monkeypatch.setattr(cache_tasks, "get_market_calendar_service", lambda: _Calendar())
    monkeypatch.setattr(cache_tasks, "get_eastern_now", lambda: datetime(2026, 1, 19, 1, 0))
    monkeypatch.setattr(cache_tasks, "build_market_price_refresh_plan", build_plan)
    monkeypatch.setattr(cache_tasks, "SessionLocal", MagicMock)
    monkeypatch.setattr(cache_tasks, "mark_market_activity_started", MagicMock())
    monkeypatch.setattr(cache_tasks, "mark_market_activity_completed", MagicMock())
    monkeypatch.setattr(cache_tasks, "_record_market_refresh_success_safely", MagicMock())
    monkeypatch.setattr("app.wiring.bootstrap.get_price_cache", MagicMock)
    monkeypatch.setattr(
        "app.services.runtime_preferences_service.is_market_enabled_now", lambda _m: True
    )
    result = cache_tasks.smart_refresh_cache.run.__wrapped__(
        cache_tasks.smart_refresh_cache, "auto", market=market
    )
    return result, planned


def test_auto_refresh_runs_for_open_market_on_us_holiday(monkeypatch):
    result, planned = _run_auto_refresh_on_us_holiday(monkeypatch, "JP")

    assert planned == ["JP"]
    assert not result.get("skipped")


def test_auto_refresh_skips_us_on_us_holiday(monkeypatch):
    result, planned = _run_auto_refresh_on_us_holiday(monkeypatch, "US")

    assert planned == []
    assert result["skipped"] is True
    assert result["date"] == "2026-01-19"


class _PipelineRedis:
    def __init__(self):
        self.values = {}

    def setex(self, key, _ttl, value):
        self.values[key] = value

    def pipeline(self):
        return _Pipeline(self)


class _Pipeline:
    def __init__(self, redis_client):
        self._redis = redis_client
        self._writes = []

    def setex(self, key, ttl, value):
        self._writes.append((key, ttl, value))

    def execute(self, raise_on_error=True):
        for write in self._writes:
            self._redis.setex(*write)
        return [True] * len(self._writes)


def test_weekly_full_refresh_caches_non_us_prices_under_their_market_key(monkeypatch):
    from unittest.mock import MagicMock

    import pandas as pd

    from app.services.price_cache_service import PriceCacheService

    from .daily_price_bundle_test_helpers import make_session, stock_row

    session_factory = make_session()
    seed = session_factory()
    seed.add(stock_row("0700.HK", "HK", "XHKG", 800.0))
    seed.commit()
    seed.close()

    redis_client = _PipelineRedis()
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    for name in ("update_warmup_heartbeat", "save_warmup_metadata", "complete_warmup_heartbeat"):
        monkeypatch.setattr(price_cache, name, MagicMock())
    frame = pd.DataFrame(
        {
            "Open": [300.0, 301.0],
            "High": [302.0, 303.0],
            "Low": [299.0, 300.0],
            "Close": [301.0, 302.0],
            "Adj Close": [301.0, 302.0],
            "Volume": [1_000_000, 1_100_000],
        },
        index=pd.to_datetime(["2026-12-03", "2026-12-04"]),
    )

    monkeypatch.setattr(cache_tasks, "SessionLocal", session_factory)
    monkeypatch.setattr(cache_tasks, "CacheManager", MagicMock())
    monkeypatch.setattr(cache_tasks, "warm_spy_cache", MagicMock(return_value={}))
    monkeypatch.setattr(
        cache_tasks,
        "_fetch_with_backoff",
        MagicMock(return_value={"0700.HK": {"has_error": False, "price_data": frame}}),
    )
    monkeypatch.setattr(cache_tasks, "_track_symbol_failures", MagicMock())
    monkeypatch.setattr(cache_tasks.weekly_full_refresh, "update_state", MagicMock(), raising=False)
    monkeypatch.setattr("app.wiring.bootstrap.get_price_cache", lambda: price_cache)
    monkeypatch.setattr("app.wiring.bootstrap.get_data_fetch_lock", MagicMock)
    monkeypatch.setattr("app.services.bulk_data_fetcher.BulkDataFetcher", MagicMock)
    monkeypatch.setattr(
        "app.services.runtime_preferences_service.is_market_enabled_now", lambda _m: True
    )

    result = cache_tasks.weekly_full_refresh.run.__wrapped__(
        cache_tasks.weekly_full_refresh, market="HK"
    )

    assert result["refreshed"] == 1
    # Market-scoped readers (get_many(market="HK"), scans) read the HK keys.
    assert "price:HK:0700.HK:recent" in redis_client.values
    assert "price:HK:0700.HK:fetch_meta" in redis_client.values


def test_fetch_with_backoff_does_not_double_count_progress_on_retry(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    attempts = 0

    class _RetryingFetcher:
        def fetch_prices_in_batches(self, symbols, *, period, market=None, progress_callback=None):
            nonlocal attempts
            del period, market
            attempts += 1
            if attempts == 1:
                progress_callback(40)
                progress_callback(60)
                raise RuntimeError("429 Too Many Requests")
            progress_callback(50)
            progress_callback(50)
            return {s: {"has_error": False} for s in symbols}

    reported = []
    results = cache_tasks._fetch_with_backoff(
        _RetryingFetcher(),
        [f"S{i}" for i in range(100)],
        market="KR",
        progress_callback=reported.append,
    )

    assert attempts == 2
    assert len(results) == 100
    assert reported == [40, 60]
    assert sum(reported) == 100


def test_fetch_with_backoff_advances_high_water_before_callback_failure(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    counted = []

    def flaky_callback(delta):
        counted.append(delta)
        if len(counted) == 1:
            raise RuntimeError("lock extend failed after counting")

    class _Fetcher:
        def fetch_prices_in_batches(self, symbols, *, period, market=None, progress_callback=None):
            del period, market
            try:
                progress_callback(100)
            except RuntimeError:
                pass
            progress_callback(100)
            return {s: {"has_error": False} for s in symbols}

    cache_tasks._fetch_with_backoff(
        _Fetcher(),
        [f"S{i}" for i in range(200)],
        market="KR",
        progress_callback=flaky_callback,
    )

    # First callback counted 100 before raising; second callback only adds the new 100 (total 200, not 300).
    assert counted == [100, 100]

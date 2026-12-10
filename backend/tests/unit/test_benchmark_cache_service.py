import pandas as pd
import pytest
from datetime import date, datetime
from pathlib import Path

from app.services.benchmark_cache_service import (
    BenchmarkCacheService,
    BenchmarkCandidateOutcome,
    BenchmarkCandidateSource,
    BenchmarkFallbackPolicy,
)
import app.services.benchmark_cache_service as benchmark_cache_module
from app.services.benchmark_registry_service import benchmark_registry
from app.services.benchmark_resolution import BenchmarkResolver


def test_benchmark_cache_service_stays_below_giant_file_threshold():
    service_path = Path(benchmark_cache_module.__file__)

    assert len(service_path.read_text(encoding="utf-8").splitlines()) < 1_000


def _ohlcv_frame(closes: list[float], days: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=pd.to_datetime(days),
    )


def test_get_benchmark_symbol_supports_all_markets():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)

    assert service.get_benchmark_symbol("US") == "SPY"
    assert service.get_benchmark_symbol("HK") == "^HSI"
    assert service.get_benchmark_symbol("JP") == "^N225"
    assert service.get_benchmark_symbol("TW") == "^TWII"


def test_non_us_candidates_do_not_include_spy():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)

    assert "SPY" not in service.get_benchmark_candidates("HK")
    assert "SPY" not in service.get_benchmark_candidates("JP")
    assert "SPY" not in service.get_benchmark_candidates("TW")


def test_get_spy_data_delegates_to_market_api():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)

    captured = {}

    def fake_get_benchmark_data(*, market, period, force_refresh):
        captured["market"] = market
        captured["period"] = period
        captured["force_refresh"] = force_refresh
        return "ok"

    service.get_benchmark_data = fake_get_benchmark_data  # type: ignore[assignment]
    result = service.get_spy_data(period="1y", force_refresh=True)

    assert result == "ok"
    assert captured == {"market": "US", "period": "1y", "force_refresh": True}


def test_market_scoped_redis_keys_are_deterministic():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)

    data_key = service._redis_data_key("^N225", "2y", market="JP")
    lock_key = service._redis_lock_key("^N225", "2y", market="JP")

    assert data_key == "benchmark:JP:^N225:2y"
    assert lock_key == "benchmark:JP:^N225:2y:lock"


def test_fetch_and_cache_benchmark_without_redis_fetches_directly_and_persists():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    calls = {"wait": 0, "store_db": 0}
    data = _ohlcv_frame([100.0], ["2026-04-10"])

    def fail_if_wait(*args, **kwargs):
        calls["wait"] += 1
        raise AssertionError("wait path must not run when redis is unavailable")

    def fake_store_db(*, benchmark_symbol, data):
        calls["store_db"] += 1
        assert benchmark_symbol == "^HSI"
        assert not data.empty

    service._wait_for_cache = fail_if_wait  # type: ignore[assignment]
    service._store_in_database = fake_store_db  # type: ignore[assignment]
    service._fetch_from_yfinance = lambda benchmark_symbol, period: data  # type: ignore[assignment]

    result = service._fetch_and_cache_benchmark("^HSI", "HK", "2y")

    assert result is data
    assert calls["wait"] == 0
    assert calls["store_db"] == 1


def test_fetch_from_yfinance_bypasses_general_price_cache(monkeypatch):
    from app.services import yfinance_service as yfinance_module

    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    data = _ohlcv_frame([100.0], ["2026-07-24"])
    captured: dict[str, object] = {}

    class FakeYFinanceService:
        def get_historical_data(self, symbol, *, period, use_cache):
            captured.update(
                {
                    "symbol": symbol,
                    "period": period,
                    "use_cache": use_cache,
                }
            )
            return data

    monkeypatch.setattr(yfinance_module, "YFinanceService", FakeYFinanceService)

    result = service._fetch_from_yfinance("^STI", "2y")

    assert result is data
    assert captured == {"symbol": "^STI", "period": "2y", "use_cache": False}


def test_fetch_and_cache_benchmark_cleans_non_finite_rows_before_cache_db_and_return():
    class FakeRedis:
        def __init__(self):
            self.deleted = []

        def set(self, *_args, **_kwargs):
            return True

        def delete(self, key):
            self.deleted.append(key)

    service = BenchmarkCacheService(redis_client=FakeRedis(), session_factory=lambda: None)
    raw = _ohlcv_frame([100.0, float("nan")], ["2026-04-10", "2026-04-11"])
    captured = {}

    service._fetch_from_yfinance = lambda benchmark_symbol, period: raw  # type: ignore[assignment]
    service._store_in_redis = lambda **kwargs: captured.setdefault("redis", kwargs["data"])  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: captured.setdefault("db", kwargs["data"])  # type: ignore[assignment]

    result = service._fetch_and_cache_benchmark("SPY", "US", "2y")

    assert result is not None
    assert result["Close"].tolist() == [100.0]
    assert captured["redis"]["Close"].tolist() == [100.0]
    assert captured["db"]["Close"].tolist() == [100.0]


class _TokenRedis:
    """SET NX, GET, DEL, and the compare-and-delete release script."""

    def __init__(self):
        self.values = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.values:
            return None
        self.values[key] = value
        return True

    def delete(self, key):
        return int(self.values.pop(key, None) is not None)

    def eval(self, _script, _numkeys, key, token):
        return self.delete(key) if self.values.get(key) == token else 0


def _fetch_spy_with_lock(redis, on_fetch=lambda: None):
    service = BenchmarkCacheService(redis_client=redis, session_factory=lambda: None)
    data = _ohlcv_frame([100.0], ["2026-04-10"])

    def fetch(benchmark_symbol, period):
        on_fetch()
        return data

    service._fetch_from_yfinance = fetch  # type: ignore[assignment]
    service._store_in_redis = lambda **kwargs: None  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: None  # type: ignore[assignment]
    service._fetch_and_cache_benchmark("SPY", "US", "2y")


def test_slow_lock_holder_leaves_its_successors_lock_in_place():
    redis = _TokenRedis()

    def lock_expires_and_worker_b_takes_it():
        (lock_key,) = redis.values
        redis.values[lock_key] = "worker-b-token"

    _fetch_spy_with_lock(redis, on_fetch=lock_expires_and_worker_b_takes_it)

    assert list(redis.values.values()) == ["worker-b-token"]


def test_lock_holder_releases_its_own_lock():
    redis = _TokenRedis()

    _fetch_spy_with_lock(redis)

    assert redis.values == {}


def test_fetch_and_cache_benchmark_uses_cn_index_provider_before_yfinance():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    data = _ohlcv_frame([100.0], ["2026-07-08"])
    captured = {}
    provider_calls = []

    def fake_cn_provider(benchmark_symbol, period, *, required_as_of_date=None):
        assert required_as_of_date is None
        provider_calls.append((benchmark_symbol, period))
        return data

    def fail_yfinance(benchmark_symbol, period):  # pragma: no cover - should not be called
        raise AssertionError(f"CN benchmark should not use yfinance first: {benchmark_symbol} {period}")

    service._fetch_from_cn_index_provider = fake_cn_provider  # type: ignore[assignment]
    service._fetch_from_yfinance = fail_yfinance  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: captured.setdefault("db", kwargs["data"])  # type: ignore[assignment]

    result = service._fetch_and_cache_benchmark("000001.SS", "CN", "2y")

    assert result is data
    assert captured["db"] is data
    assert provider_calls == [("000001.SS", "2y")]


def test_fetch_and_cache_benchmark_falls_back_to_yfinance_when_cn_provider_is_stale_for_required_date():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    stale_provider = _ohlcv_frame([100.0], ["2026-07-07"])
    current_yfinance = _ohlcv_frame([101.0], ["2026-07-08"])
    provider_calls = []
    yfinance_calls = []
    captured = {}

    def fake_cn_provider(benchmark_symbol, period, *, required_as_of_date=None):
        provider_calls.append((benchmark_symbol, period, required_as_of_date))
        return stale_provider

    def fake_yfinance(benchmark_symbol, period):
        yfinance_calls.append((benchmark_symbol, period))
        return current_yfinance

    service._fetch_from_cn_index_provider = fake_cn_provider  # type: ignore[assignment]
    service._fetch_from_yfinance = fake_yfinance  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: captured.setdefault("db", kwargs["data"])  # type: ignore[assignment]

    result = service._fetch_and_cache_benchmark(
        "000300.SS",
        "CN",
        "2y",
        required_as_of_date=date(2026, 7, 8),
    )

    assert result is current_yfinance
    assert captured["db"] is current_yfinance
    assert provider_calls == [("000300.SS", "2y", date(2026, 7, 8))]
    assert yfinance_calls == [("000300.SS", "2y")]


def test_get_benchmark_data_uses_fallback_when_primary_fails():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    calls = []
    fallback_df = _ohlcv_frame([1.0], ["2026-04-10"])

    def fake_fetch(symbol, period):
        calls.append(symbol)
        if symbol == "^HSI":
            return pd.DataFrame()
        if symbol == "2800.HK":
            return fallback_df
        return pd.DataFrame()

    service._fetch_from_yfinance = fake_fetch  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: None  # type: ignore[assignment]

    result = service.get_benchmark_data(market="HK", period="2y", force_refresh=True)

    assert calls[:2] == ["^HSI", "2800.HK"]
    assert result is fallback_df


def test_get_benchmark_bundle_uses_current_fallback_when_primary_fetch_is_stale():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    calls = []
    stale_primary_df = _ohlcv_frame([1.0], ["2026-07-03"])
    current_fallback_df = _ohlcv_frame([2.0], ["2026-07-07"])

    def fake_fetch(symbol, period):
        calls.append(symbol)
        if symbol == "000300.SS":
            return stale_primary_df
        if symbol == "000001.SS":
            return current_fallback_df
        return pd.DataFrame()

    service._fetch_from_yfinance = fake_fetch  # type: ignore[assignment]
    service._fetch_from_cn_index_provider = (  # type: ignore[assignment]
        lambda benchmark_symbol, period, *, required_as_of_date=None: None
    )
    service._store_in_database = lambda **kwargs: None  # type: ignore[assignment]

    bundle = service.get_benchmark_bundle(
        market="CN",
        period="2y",
        force_refresh=True,
        required_as_of_date=date(2026, 7, 7),
    )

    assert calls == ["000300.SS", "000001.SS"]
    assert bundle is not None
    assert bundle.benchmark_symbol == "000001.SS"
    assert bundle.benchmark_role == "fallback"
    assert bundle.data is current_fallback_df


def test_resolve_benchmark_bundle_reports_typed_stale_candidates_without_side_channel():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    stale_primary_df = _ohlcv_frame([1.0], ["2026-07-03"])

    def fake_fetch(symbol, period):
        if symbol == "000300.SS":
            return stale_primary_df
        return pd.DataFrame()

    service._fetch_from_yfinance = fake_fetch  # type: ignore[assignment]
    service._fetch_from_cn_index_provider = (  # type: ignore[assignment]
        lambda benchmark_symbol, period, *, required_as_of_date=None: None
    )
    service._store_in_database = lambda **kwargs: None  # type: ignore[assignment]

    resolution = service.resolve_benchmark_bundle(
        market="CN",
        period="2y",
        force_refresh=True,
        required_as_of_date=date(2026, 7, 7),
    )

    assert resolution.bundle is None
    assert resolution.error == "benchmark_not_current"
    assert not hasattr(service, "last_candidate_statuses")
    assert resolution.candidate_statuses[0].symbol == "000300.SS"
    assert resolution.candidate_statuses[0].source is BenchmarkCandidateSource.FETCH
    assert resolution.candidate_statuses[0].outcome is BenchmarkCandidateOutcome.STALE_REQUIRED_DATE
    assert resolution.candidate_statuses[0].as_diagnostic() == {
        "symbol": "000300.SS",
        "role": "primary",
        "source": "fetch",
        "status": "stale_required_date",
        "latest_date": "2026-07-03",
    }


def test_resolve_benchmark_bundle_uses_latest_eligible_date_for_unsorted_data():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None
    unsorted_primary_df = _ohlcv_frame(
        [1.0, 2.0, 3.0],
        ["2026-07-07", "2026-07-03", "2026-07-06"],
    )

    def fake_fetch(symbol, period):
        if symbol == "000300.SS":
            return unsorted_primary_df
        return pd.DataFrame()

    service._fetch_from_yfinance = fake_fetch  # type: ignore[assignment]
    service._store_in_database = lambda **kwargs: None  # type: ignore[assignment]

    resolution = service.resolve_benchmark_bundle(
        market="CN",
        period="2y",
        force_refresh=True,
        required_as_of_date=date(2026, 7, 7),
    )

    assert resolution.bundle is not None
    assert resolution.bundle.benchmark_symbol == "000300.SS"
    assert resolution.candidate_statuses[0].latest_date == date(2026, 7, 7)


def test_benchmark_resolver_uses_public_adapter_contract():
    fallback_df = _ohlcv_frame([1.0], ["2026-04-10"])

    class PublicOnlyAdapter:
        def __init__(self):
            self.fetch_calls = []
            self.redis_writes = []

        def load_benchmark_from_redis(self, *, benchmark_symbol, period, market):
            return None

        def load_benchmark_from_database(self, *, benchmark_symbol, period, market):
            if benchmark_symbol == "2800.HK":
                return fallback_df
            return None

        def benchmark_data_is_fresh(self, data, market="US", max_age_hours=24):
            return True

        def store_benchmark_in_redis(self, *, benchmark_symbol, period, data, market):
            self.redis_writes.append((benchmark_symbol, period, data, market))

        def fetch_and_cache_benchmark(self, *, benchmark_symbol, market, period, required_as_of_date=None):
            assert required_as_of_date is None
            self.fetch_calls.append(benchmark_symbol)
            return pd.DataFrame()

    adapter = PublicOnlyAdapter()

    resolution = BenchmarkResolver(adapter=adapter, registry=benchmark_registry).resolve(
        market="HK",
        period="2y",
        force_refresh=False,
    )

    assert resolution.bundle is not None
    assert resolution.bundle.benchmark_symbol == "2800.HK"
    assert resolution.bundle.data is fallback_df
    assert adapter.redis_writes == [("2800.HK", "2y", fallback_df, "HK")]
    assert adapter.fetch_calls == []


def test_get_benchmark_data_prefers_cached_fallback_before_primary_network_fetch():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    fallback_df = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-04-10"]))
    calls = []

    def fake_get_from_db(*, benchmark_symbol, period, market):
        if benchmark_symbol == "2800.HK":
            return fallback_df
        return None

    def fake_fetch(*, benchmark_symbol, market, period, required_as_of_date=None):
        assert required_as_of_date is None
        calls.append(benchmark_symbol)
        return pd.DataFrame()

    service._get_from_database = fake_get_from_db  # type: ignore[assignment]
    service._is_data_fresh = lambda data, market="US", max_age_hours=24: True  # type: ignore[assignment]
    service._fetch_and_cache_benchmark = fake_fetch  # type: ignore[assignment]

    result = service.get_benchmark_data(market="HK", period="2y", force_refresh=False)

    assert result is fallback_df
    assert calls == []


def test_get_benchmark_bundle_primary_only_policy_fetches_primary():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    cached_fallback_df = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-04-10"]))
    fetched_primary_df = pd.DataFrame({"Close": [2.0]}, index=pd.to_datetime(["2026-04-10"]))
    fetch_calls = []

    def fake_get_from_db(*, benchmark_symbol, period, market):
        if benchmark_symbol == "IVV":
            return cached_fallback_df
        return None

    def fake_fetch(*, benchmark_symbol, market, period, required_as_of_date=None):
        assert required_as_of_date is None
        fetch_calls.append(benchmark_symbol)
        if benchmark_symbol == "SPY":
            return fetched_primary_df
        return pd.DataFrame()

    service._get_from_database = fake_get_from_db  # type: ignore[assignment]
    service._is_data_fresh = lambda data, market="US", max_age_hours=24: True  # type: ignore[assignment]
    service._fetch_and_cache_benchmark = fake_fetch  # type: ignore[assignment]

    bundle = service.get_benchmark_bundle(
        market="US",
        period="2y",
        fallback_policy=BenchmarkFallbackPolicy.PRIMARY_ONLY,
    )

    assert bundle is not None
    assert bundle.benchmark_symbol == "SPY"
    assert bundle.benchmark_role == "primary"
    assert bundle.candidate_symbols == ("SPY",)
    assert bundle.data is fetched_primary_df
    assert fetch_calls == ["SPY"]


def test_get_benchmark_data_skips_stale_redis_hit():
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    service._redis_client = None

    stale_df = pd.DataFrame({"Close": [1.0]}, index=pd.to_datetime(["2026-04-01"]))
    fresh_df = pd.DataFrame({"Close": [2.0]}, index=pd.to_datetime(["2026-04-10"]))

    def fake_get_from_redis(*, benchmark_symbol, period, market="US"):
        assert market == "HK"
        if benchmark_symbol == "^HSI":
            return stale_df
        return None

    def fake_get_from_db(*, benchmark_symbol, period, market):
        if benchmark_symbol == "2800.HK":
            return fresh_df
        return None

    def fake_is_fresh(data, market="US", max_age_hours=24):
        return data is fresh_df

    service._get_from_redis = fake_get_from_redis  # type: ignore[assignment]
    service._get_from_database = fake_get_from_db  # type: ignore[assignment]
    service._is_data_fresh = fake_is_fresh  # type: ignore[assignment]

    result = service.get_benchmark_data(market="HK", period="2y", force_refresh=False)

    assert result is fresh_df


def test_is_data_fresh_fallback_allows_weekend_without_calendar(monkeypatch):
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    data = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2026-04-10"]))  # Friday
    service._market_calendar.last_completed_trading_day = lambda market: None  # type: ignore[method-assign]

    monkeypatch.setattr(
        pd.Timestamp,
        "utcnow",
        lambda: pd.Timestamp(datetime(2026, 4, 12, 12, 0), tz="UTC"),
    )

    assert service._is_data_fresh(data, market="HK") is True


def test_is_data_fresh_uses_us_market_hours_fallback_when_calendar_unavailable(monkeypatch):
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    data = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2026-04-10"]))  # Friday
    service._market_calendar.last_completed_trading_day = lambda market: (_ for _ in ()).throw(RuntimeError("no calendar"))  # type: ignore[method-assign]

    monkeypatch.setattr(
        benchmark_cache_module,
        "get_eastern_now",
        lambda: datetime.fromisoformat("2026-04-13T10:00:00-04:00"),  # Monday, market open
    )
    monkeypatch.setattr(benchmark_cache_module, "is_market_open", lambda _dt=None: True)
    monkeypatch.setattr(
        benchmark_cache_module,
        "get_last_trading_day",
        lambda d=None: pd.Timestamp("2026-04-10").date(),
    )
    monkeypatch.setattr(benchmark_cache_module, "is_trading_day", lambda d=None: True)

    assert service._is_data_fresh(data, market="US") is True


def test_is_data_fresh_us_fallback_premarket_uses_previous_trading_day(monkeypatch):
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    data = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2026-04-10"]))  # Friday close
    service._market_calendar.last_completed_trading_day = lambda market: (_ for _ in ()).throw(RuntimeError("no calendar"))  # type: ignore[method-assign]

    monkeypatch.setattr(
        benchmark_cache_module,
        "get_eastern_now",
        lambda: datetime.fromisoformat("2026-04-13T08:00:00-04:00"),  # Monday pre-market
    )
    monkeypatch.setattr(benchmark_cache_module, "is_market_open", lambda _dt=None: False)
    monkeypatch.setattr(benchmark_cache_module, "is_trading_day", lambda d=None: True)
    monkeypatch.setattr(
        benchmark_cache_module,
        "get_last_trading_day",
        lambda d=None: pd.Timestamp("2026-04-10").date(),
    )

    assert service._is_data_fresh(data, market="US") is True


def test_is_data_fresh_us_fallback_after_close_requires_same_day(monkeypatch):
    service = BenchmarkCacheService(redis_client=None, session_factory=lambda: None)
    stale_data = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2026-04-10"]))  # Friday close
    service._market_calendar.last_completed_trading_day = lambda market: (_ for _ in ()).throw(RuntimeError("no calendar"))  # type: ignore[method-assign]

    monkeypatch.setattr(
        benchmark_cache_module,
        "get_eastern_now",
        lambda: datetime.fromisoformat("2026-04-13T17:30:00-04:00"),  # Monday after close buffer
    )
    monkeypatch.setattr(benchmark_cache_module, "is_market_open", lambda _dt=None: False)
    monkeypatch.setattr(benchmark_cache_module, "is_trading_day", lambda d=None: True)
    monkeypatch.setattr(
        benchmark_cache_module,
        "get_last_trading_day",
        lambda d=None: pd.Timestamp("2026-04-10").date(),
    )

    assert service._is_data_fresh(stale_data, market="US") is False


@pytest.mark.parametrize("period, days", [("1y", 365), ("2y", 730), ("5y", 1825)])
def test_database_read_returns_the_whole_requested_period(period, days):
    # A 5y read used to come back as one year: every period but 2y read 365 days.
    from datetime import timedelta

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.models.stock import StockPrice

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    service = BenchmarkCacheService(redis_client=None, session_factory=session_factory)
    end = service._market_calendar.market_now("US").date()
    sessions = pd.bdate_range(end=end, periods=1600)  # ~6 years
    with session_factory() as db:
        db.add_all(
            StockPrice(symbol="SPY", date=day.date(), open=1.0, high=2.0, low=0.5, close=1.5, volume=10)
            for day in sessions
        )
        db.commit()

    frame = service._get_from_database("SPY", period, market="US")

    expected = sessions[sessions.date >= end - timedelta(days=days)]
    assert list(frame.index) == list(expected)
    assert list(frame.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_invalidating_every_period_drops_the_five_year_benchmark_too():
    class _Redis:
        def __init__(self):
            self.deleted = set()

        def delete(self, *keys):
            self.deleted.update(keys)

    redis = _Redis()
    service = BenchmarkCacheService(redis_client=redis, session_factory=lambda: None)

    service.invalidate_cache()

    for period in ("1y", "2y", "5y"):
        assert service._redis_data_key("SPY", period, market="US") in redis.deleted

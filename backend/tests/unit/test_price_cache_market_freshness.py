"""Price-cache freshness follows each symbol's own market calendar (issue #413).

Real ``MarketCalendarService`` calendars with a frozen clock. 2026-07-03 is a
US holiday (Independence Day observed) and an HK trading day; HK trades
09:30-16:00 HKT (01:30-08:00 UTC), US 09:30-16:00 ET (13:30-20:00 UTC).
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest
from redis.exceptions import ResponseError as RedisResponseError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.services.cache.redis_codec import decode_frame, encode_frame
from app.database import Base
from app.models.stock import StockPrice
from app.models.stock_universe import UNIVERSE_STATUS_ACTIVE, StockUniverse
from app.services.market_calendar_service import (
    CalendarCoverageExpired,
    MarketCalendarService,
)
from app.services.price_cache_service import _COVERAGE_ATTR as _COVERAGE, PriceCacheService


def _utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


class _FrozenCalendar:
    """Real calendars, frozen 'now' for the methods that default to the clock."""

    def __init__(self, now: datetime) -> None:
        self._calendar = MarketCalendarService()
        self.now = now

    def __getattr__(self, name):
        return getattr(self._calendar, name)

    def last_completed_trading_day(self, market, now=None, **kwargs):
        return self._calendar.last_completed_trading_day(market, now or self.now, **kwargs)


class _BrokenCalendar:
    def __getattr__(self, name):
        def _raise(*args, **kwargs):
            raise CalendarCoverageExpired(
                market="US", requested_date=date(2026, 7, 2), verified_through=date(2026, 6, 30),
                source_url="test", operations_doc="test",
            )

        return _raise


class _DictRedis:
    def __init__(self, values: dict[str, str] | None = None) -> None:
        self.values = dict(values or {})

    def get(self, key):
        return self.values.get(key)

    def setex(self, key, ttl, value):
        self.values[key] = value

    def scan(self, cursor, match=None, count=None):
        prefix, _, suffix = match.partition("*")
        suffix = suffix.split("*")[-1]
        keys = [
            key for key in self.values
            if key.startswith(prefix) and key.endswith(suffix)
            and key.count(":") == match.count(":")
        ]
        return 0, keys

    def pipeline(self, transaction=True):
        redis = self

        class _Pipeline:
            def __init__(self):
                self.calls = []

            def get(self, key):
                self.calls.append(("get", key, None))
                return self

            def setex(self, key, ttl, value):
                self.calls.append(("set", key, value))
                return self

            def execute(self, raise_on_error=True):
                results = []
                for op, key, value in self.calls:
                    if op == "set":
                        redis.values[key] = value
                        results.append(True)
                    else:
                        results.append(redis.values.get(key))
                return results

        return _Pipeline()


def _frame_keys(redis: "_DictRedis") -> set[str]:
    """Keys the price cache wrote, other than prior-volume tombstones."""
    return {key for key in redis.values if not key.endswith(":prior_volume")}


def _meta(fetched_at: datetime, *, legacy_flag: bool) -> str:
    """Metadata as the old US-clock writer stored it."""
    eastern = fetched_at.astimezone(pd.Timestamp.now(tz="America/New_York").tz)
    return json.dumps({
        "fetch_timestamp": eastern.isoformat(),
        "market_was_open": legacy_flag,
        "data_type": "intraday" if legacy_flag else "closing",
        "needs_refresh_after_close": legacy_flag,
    })


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = factory()
    for symbol, market in (("0700.HK", "HK"), ("9988.HK", "HK"), ("AAPL", "US"), ("MSFT", "US")):
        db.add(StockUniverse(
            symbol=symbol,
            market=market,
            exchange="XHKG" if market == "HK" else "XNAS",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            status_reason="active",
        ))
    db.commit()
    db.close()
    return factory


def _service(session_factory, calendar, redis=None) -> PriceCacheService:
    return PriceCacheService(
        redis_client=redis,
        session_factory=session_factory,
        market_calendar=calendar,
    )


# ── Expected session per market ────────────────────────────────────────


def test_expected_session_follows_each_market_calendar(session_factory):
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)))

    assert service._get_expected_data_date("HK") == date(2026, 7, 3)
    assert service._get_expected_data_date("US") == date(2026, 7, 2)  # US holiday


def test_calendar_failure_makes_non_us_data_stale(session_factory):
    service = _service(session_factory, _BrokenCalendar())

    assert service._is_data_fresh(date(2026, 7, 3), market="HK") is False


@pytest.mark.parametrize(
    ("et_hour", "et_minute", "expected"),
    [
        (16, 15, date(2026, 11, 18)),  # inside the grace period: Wednesday's close
        (16, 45, date(2026, 11, 19)),  # after 4:30 PM ET: today's close
    ],
)
def test_us_calendar_failure_falls_back_to_the_us_clock_and_warns(
    session_factory, monkeypatch, caplog, et_hour, et_minute, expected,
):
    import app.services.price_cache_service as module

    now_et = module.EASTERN.localize(datetime(2026, 11, 19, et_hour, et_minute))  # Thursday
    monkeypatch.setattr(module, "get_eastern_now", lambda: now_et)
    _end_calendar_outage(session_factory, "US")
    service = _service(session_factory, _BrokenCalendar())
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger=module.__name__):
        assert service._get_expected_data_date("US") == expected

    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def _end_calendar_outage(session_factory, market):
    """A successful lookup ends any calendar outage an earlier test left open."""
    _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)))._get_expected_data_date(market)


def test_a_calendar_outage_warns_once_per_market_until_a_lookup_succeeds(session_factory, caplog):
    import app.services.price_cache_service as module

    symbols = [f"S{i:04d}" for i in range(1000)]
    db = session_factory()
    db.add_all(
        StockPrice(symbol=symbol, date=date(2026, 7, 2), open=1, high=1, low=1, close=1, adj_close=1, volume=1)
        for symbol in symbols
    )
    db.commit()
    db.close()
    _end_calendar_outage(session_factory, "US")
    broken = _service(session_factory, _BrokenCalendar())

    def warnings_after_a_bulk_read():
        broken.get_many_cached_only_fresh(symbols, period="2y", minimum_rows=1)
        return sum("Calendar unavailable" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.WARNING, logger=module.__name__):
        assert warnings_after_a_bulk_read() == 1
        assert warnings_after_a_bulk_read() == 1  # the same outage
        _end_calendar_outage(session_factory, "US")
        assert warnings_after_a_bulk_read() == 2  # a new outage


def test_calendar_falls_back_to_standalone_service_outside_runtime(monkeypatch):
    import app.wiring.bootstrap as bootstrap

    def _uninitialized():
        raise RuntimeError("RuntimeServices are not initialized for this context.")

    monkeypatch.setattr(bootstrap, "get_market_calendar_service", _uninitialized)
    service = PriceCacheService(redis_client=None, session_factory=lambda: None)

    assert isinstance(service._calendar(), MarketCalendarService)


# ── Intraday staleness judged from fetch_timestamp ─────────────────────


def test_hk_bar_fetched_mid_session_goes_stale_after_hk_close(session_factory):
    # Stamped "closing" by the old US-clock writer (US was shut at 11:00 HKT).
    meta = json.loads(_meta(_utc(2026, 7, 2, 3, 0), legacy_flag=False))
    during = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 2, 7, 0)))   # 15:00 HKT
    after = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 2, 9, 0)))    # 17:00 HKT

    assert during._is_fetch_metadata_stale(meta, market="HK") is False
    assert after._is_fetch_metadata_stale(meta, market="HK") is True


def test_hk_bar_fetched_after_hk_close_is_final_even_if_us_was_open(session_factory):
    # Old writer flagged it intraday because the US session was open (10:00 ET).
    meta = json.loads(_meta(_utc(2026, 7, 2, 14, 0), legacy_flag=True))
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 2, 21, 0)))

    assert service._is_fetch_metadata_stale(meta, market="HK") is False


def test_us_intraday_fetch_goes_stale_after_us_close(session_factory):
    meta = json.loads(_meta(_utc(2026, 7, 1, 18, 0), legacy_flag=True))  # 14:00 ET
    before = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 1, 19, 0)))  # 15:00 ET
    after = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 1, 21, 0)))   # 17:00 ET

    assert before._is_fetch_metadata_stale(meta, market="US") is False
    assert after._is_fetch_metadata_stale(meta, market="US") is True


def test_us_early_close_day_expects_same_day_after_half_day_close(session_factory):
    # 2026-11-27: NYSE closes at 13:00 ET; 14:00 ET is past the 30-minute buffer.
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 11, 27, 19, 0)))

    assert service._get_expected_data_date("US") == date(2026, 11, 27)


def test_us_fetch_inside_settlement_buffer_is_partial(session_factory):
    meta = json.loads(_meta(_utc(2026, 7, 1, 20, 15), legacy_flag=False))  # 16:15 ET
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 1, 21, 0)))  # 17:00 ET

    assert service._is_fetch_metadata_stale(meta, market="US") is True


def test_calendar_failure_makes_non_us_metadata_stale(session_factory):
    meta = json.loads(_meta(_utc(2026, 7, 2, 9, 0), legacy_flag=False))
    service = _service(session_factory, _BrokenCalendar())

    assert service._is_fetch_metadata_stale(meta, market="HK") is True


class _CountingCalendar(_FrozenCalendar):
    def __init__(self, now):
        super().__init__(now)
        self.calls = 0

    def session_close(self, *args, **kwargs):
        self.calls += 1
        return self._calendar.session_close(*args, **kwargs)

    def last_completed_trading_day(self, *args, **kwargs):
        self.calls += 1
        return super().last_completed_trading_day(*args, **kwargs)


def test_bulk_freshness_checks_reuse_calendar_answers(session_factory):
    """Per-symbol checks must not repeat calendar work (~2 ms/call) for every symbol."""
    calendar = _CountingCalendar(_utc(2026, 7, 2, 9, 0))
    service = _service(session_factory, calendar)
    metas = [json.loads(_meta(_utc(2026, 7, 2, 3, minute % 60), legacy_flag=False)) for minute in range(500)]

    for meta in metas:
        assert service._is_fetch_metadata_stale(meta, market="HK") is True
    for _ in range(500):
        service._get_expected_data_date("HK")

    assert calendar.calls <= 4


# ── Cache-only reads use the symbol's market ───────────────────────────


def _store_hk_prices(session_factory, symbol: str, last_day: date) -> None:
    days = pd.bdate_range(end=pd.Timestamp(last_day), periods=60)
    db = session_factory()
    for index, day in enumerate(days):
        close = 300.0 + index
        db.add(StockPrice(
            symbol=symbol, date=day.date(), open=close, high=close + 1,
            low=close - 1, close=close, adj_close=close, volume=1_000_000,
        ))
    db.commit()
    db.close()


def test_cached_only_fresh_uses_hk_session_on_us_holiday(session_factory):
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)))

    frame = service.get_cached_only_fresh("0700.HK", period="2y")

    assert frame is not None
    assert frame.index[-1].date() == date(2026, 7, 3)


def test_many_cached_only_fresh_rejects_hk_bar_fetched_mid_session(session_factory):
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    _store_hk_prices(session_factory, "9988.HK", date(2026, 7, 3))
    redis = _DictRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),
        "price:9988.HK:fetch_meta": _meta(_utc(2026, 7, 3, 9, 0), legacy_flag=False),
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many_cached_only_fresh(["0700.HK", "9988.HK"], period="2y")

    assert result["0700.HK"] is None          # partial bar from 11:00 HKT
    assert result["9988.HK"] is not None      # fetched at 17:00 HKT, final


class _CountingRedis(_DictRedis):
    """Counts direct GETs and pipeline executions to pin Redis round-trips."""

    def __init__(self, values=None, *, fail_pipeline=False, error_keys=()):
        super().__init__(values)
        self.direct_gets = 0
        self.pipeline_executes = 0
        self.fail_pipeline = fail_pipeline
        self.error_keys = set(error_keys)

    def get(self, key):
        self.direct_gets += 1
        return super().get(key)

    def pipeline(self):
        redis = self

        class _CountingPipeline:
            def __init__(self):
                self.keys = []

            def get(self, key):
                self.keys.append(key)
                return self

            def execute(self, raise_on_error=True):
                """Mirrors redis-py: command errors raise unless raise_on_error=False."""
                redis.pipeline_executes += 1
                if redis.fail_pipeline:
                    raise ConnectionError("redis down")
                results = []
                for key in self.keys:
                    if key in redis.error_keys:
                        error = RedisResponseError(f"WRONGTYPE {key}")
                        if raise_on_error:
                            raise error
                        results.append(error)
                    else:
                        results.append(redis.values.get(key))
                return results

        return _CountingPipeline()


def _store_bulk_prices(session_factory):
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    _store_hk_prices(session_factory, "9988.HK", date(2026, 7, 3))
    _store_hk_prices(session_factory, "AAPL", date(2026, 7, 2))  # US holiday on 07-03


def test_many_cached_only_fresh_reads_metadata_in_one_pipeline(session_factory):
    _store_bulk_prices(session_factory)
    redis = _CountingRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),  # partial
        "price:9988.HK:fetch_meta": _meta(_utc(2026, 7, 3, 9, 0), legacy_flag=False),  # final
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many_cached_only_fresh(["0700.HK", "9988.HK", "AAPL"], period="2y")

    assert result["0700.HK"] is None
    assert result["9988.HK"] is not None
    assert result["AAPL"] is not None
    assert redis.direct_gets == 0
    # Frames with their metadata, then the database rows' metadata after the rows.
    assert redis.pipeline_executes == 2


def test_many_cached_only_fresh_keeps_redis_failure_behaviour(session_factory):
    """A Redis error means no metadata, as the per-symbol reads did: rows stay fresh by date."""
    _store_bulk_prices(session_factory)
    redis = _CountingRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),
    }, fail_pipeline=True)
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many_cached_only_fresh(["0700.HK", "9988.HK", "AAPL"], period="2y")

    assert all(result[symbol] is not None for symbol in ("0700.HK", "9988.HK", "AAPL"))


def test_many_cached_only_fresh_isolates_a_failing_metadata_key(session_factory):
    """One corrupted key (e.g. WRONGTYPE) must not discard every other symbol's metadata."""
    _store_bulk_prices(session_factory)
    redis = _CountingRedis(
        {
            "price:9988.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),  # partial
        },
        error_keys={"price:0700.HK:fetch_meta"},
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many_cached_only_fresh(["0700.HK", "9988.HK", "AAPL"], period="2y")

    assert result["9988.HK"] is None       # its partial marker is still honoured
    assert result["0700.HK"] is not None   # only the failing key is treated as missing
    assert result["AAPL"] is not None


def test_many_cached_only_fresh_uses_chunked_bulk_client(session_factory, monkeypatch):
    """Full-universe metadata reads go through the long-timeout bulk client, in chunks;
    a failing chunk loses only its own metadata."""
    import app.services.price_cache_service as module

    _store_bulk_prices(session_factory)
    metas = {
        "price:9988.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),  # partial
    }
    own_client = _CountingRedis(metas)
    bulk_client = _CountingRedis(metas)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: bulk_client)
    monkeypatch.setattr(module.settings, "redis_pipeline_chunk_size", 1)
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), own_client)

    original_pipeline = bulk_client.pipeline
    calls = {"n": 0}

    def _first_chunk_times_out():
        pipeline = original_pipeline()
        calls["n"] += 1
        # Calls 1-3 read frames; 4-6 read the database rows' metadata after the rows.
        if calls["n"] == 4:
            def _timeout(raise_on_error=True):
                raise TimeoutError("socket timeout")
            pipeline.execute = _timeout
        return pipeline

    bulk_client.pipeline = _first_chunk_times_out

    result = service.get_many_cached_only_fresh(["0700.HK", "9988.HK", "AAPL"], period="2y")

    assert own_client.pipeline_executes == 0 and own_client.direct_gets == 0
    assert calls["n"] == 6                  # one pipeline per symbol per read, chunk size 1
    assert result["9988.HK"] is None        # a later chunk's partial marker still honoured


def test_bulk_get_many_isolates_a_failing_redis_key(session_factory, monkeypatch):
    """One corrupted key must not turn the whole get_many request into None."""
    import app.services.price_cache_service as module

    _store_bulk_prices(session_factory)
    redis = _CountingRedis(error_keys={"price:9988.HK:recent"})
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many(["0700.HK", "9988.HK"], period="2y")

    assert result["0700.HK"] is not None
    assert result["9988.HK"] is not None  # the failing key reads as a miss -> DB fallback


def test_stale_scan_isolates_a_failing_metadata_key(session_factory):
    redis = _CountingRedis(
        {
            "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 2, 3, 0), legacy_flag=False),
            "price:AAPL:fetch_meta": "corrupt",
        },
        error_keys={"price:AAPL:fetch_meta"},
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    assert service.get_stale_intraday_symbols() == ["0700.HK"]


def test_unscoped_bulk_get_rejects_a_db_row_fetched_mid_session(session_factory, monkeypatch):
    """An unscoped get_many must not accept today's HK DB row fetched mid-session."""
    import app.services.bulk_data_fetcher as bulk_module
    import app.services.price_cache_service as module

    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    redis = _DictRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    monkeypatch.setattr(service, "_store_batch_in_cache_for_market", lambda *args, **kwargs: 0)
    fetched: list[str] = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            fetched.extend(symbols)
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)

    service.get_many(["0700.HK"], period="2y")

    assert fetched == ["0700.HK"]


def test_scoped_bulk_get_rejects_a_db_row_fetched_mid_session(session_factory, monkeypatch):
    """A scoped HK read must not accept today's DB row fetched mid-session either."""
    import app.services.bulk_data_fetcher as bulk_module
    import app.services.price_cache_service as module

    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    redis = _DictRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),  # 11:00 HKT
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    monkeypatch.setattr(service, "_store_batch_in_cache_for_market", lambda *args, **kwargs: 0)
    fetched: list[str] = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            fetched.extend(symbols)
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)

    service.get_many(["0700.HK"], period="2y", market_by_symbol={"0700.HK": "HK"})

    assert fetched == ["0700.HK"]
    assert service.get_cached_only_fresh("0700.HK", period="2y", market="HK") is None


def test_registered_non_universe_instrument_uses_its_own_market(session_factory):
    # ^HSI is fetched via the key-market registry, not stock_universe.
    redis = _DictRedis({
        "price:^HSI:fetch_meta": _meta(_utc(2026, 7, 2, 3, 0), legacy_flag=False),  # 11:00 HKT
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 2, 9, 0)), redis)  # 17:00 HKT

    assert service._calendar_markets(["^HSI", "BTC-USD"]) == {"^HSI": "HK", "BTC-USD": "US"}
    assert service._is_intraday_data_stale("^HSI") is True


def test_bulk_fallback_refreshes_registered_non_universe_instruments(session_factory, monkeypatch):
    """^HSI is not in stock_universe but is a registered key-market instrument: fetch it as HK."""
    import app.services.bulk_data_fetcher as bulk_module

    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)))
    fetched: list[tuple[tuple[str, ...], str | None]] = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            fetched.append((tuple(symbols), kwargs.get("market")))
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)

    service.get_many(["^HSI"], period="2y")

    assert fetched == [(("^HSI",), "HK")]


def test_warming_redis_from_database_does_not_stamp_fetch_metadata(session_factory, monkeypatch):
    """A copy of DB rows is not a provider fetch; stamping it would vouch for the DB row later."""
    import app.services.price_cache_service as module

    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)

    frame = service.get_many(["0700.HK"], period="2y")["0700.HK"]
    service.get_historical_data("0700.HK", period="2y")

    assert frame is not None
    assert any(key.endswith(":recent") for key in redis.values)  # the warm still happens
    assert not [key for key in redis.values if key.endswith(":fetch_meta")]


# ── A short live top-up keeps the full cached history (#493) ───────────


def _bars(end, periods: int, close: float = 1.0) -> pd.DataFrame:
    days = pd.bdate_range(end=end, periods=periods)
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": close, "Volume": 1},
        index=days,
    )


def _store_bars(session_factory, symbol: str, frame: pd.DataFrame) -> None:
    db = session_factory()
    for day, row in frame.iterrows():
        db.add(StockPrice(
            symbol=symbol, date=day.date(), open=row["Open"], high=row["High"], low=row["Low"],
            close=row["Close"], adj_close=row["Adj Close"], volume=int(row["Volume"]),
        ))
    db.commit()
    db.close()


_HISTORY_BARS = 600  # more than 2y, so a 2y re-read would visibly truncate


def _redis_window(frame: pd.DataFrame) -> pd.DataFrame:
    """The part of ``frame`` the price cache keeps in Redis: its last RECENT_DAYS."""
    return frame[frame.index >= pd.Timestamp(PriceCacheService._recent_cutoff_date())]


def _claims_the_redis_window(frame: pd.DataFrame) -> bool:
    return frame.attrs.get(_COVERAGE) == PriceCacheService.RECENT_DAYS


def _top_up_after_history(session_factory, symbols):
    """~2.3y of stored bars ending a few days ago, then a top-up overlapping two of them."""
    today = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=1)[0]
    history_end = today - pd.offsets.BDay(3)
    for symbol in symbols:
        _store_bars(session_factory, symbol, _bars(history_end, _HISTORY_BARS))
    return _bars(today, 5, close=2.0)


# "5d" is not in PERIOD_DAYS: an unknown short period must not pass as 2y.
@pytest.mark.parametrize("period", ["7d", "5d"])
def test_short_top_up_caches_full_history(session_factory, period):
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    top_up = _top_up_after_history(session_factory, ("AAPL", "0700.HK"))

    service.store_refreshed_batch({"AAPL": top_up, "0700.HK": top_up}, period=period)

    # Stored history + 5 fetched - 2 overlapping, cut to the Redis window (not to 2y).
    history = _bars(top_up.index[1], _HISTORY_BARS)
    expected = _redis_window(pd.concat([history.iloc[:-2], top_up]))
    for key in ("price:AAPL:recent", "price:0700.HK:recent"):
        frame = decode_frame(redis.values[key])
        assert list(frame.index) == list(expected.index), key
        assert _claims_the_redis_window(frame)
    for key in ("price:AAPL:fetch_meta", "price:0700.HK:fetch_meta"):
        assert key in redis.values


def test_get_many_after_short_top_up_hits_redis_without_refill(session_factory, monkeypatch):
    import app.services.price_cache_service as module

    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    top_up = _top_up_after_history(session_factory, ("AAPL", "0700.HK"))
    service.store_refreshed_batch({"AAPL": top_up, "0700.HK": top_up}, period="7d")

    # Freshness has its own tests; this checks key, coverage and length.
    monkeypatch.setattr(service, "_get_expected_data_date", lambda market: top_up.index[-1].date())
    monkeypatch.setattr(service, "_is_fetch_metadata_stale", lambda *args, **kwargs: False)

    def no_refill(*args, **kwargs):
        raise AssertionError("served from Redis; no DB refill or provider fetch")

    monkeypatch.setattr(service, "_resolve_bulk_fallback", no_refill)

    for symbols, market in ((["AAPL"], None), (["0700.HK"], "HK"), (["0700.HK"], None)):
        frame = service.get_many(symbols, period="2y", market=market)[symbols[0]]
        assert frame is not None, (symbols, market)
        assert len(frame) >= 500 and frame.index[-1] == top_up.index[-1]


def test_short_top_up_for_new_listing_caches_only_its_real_bars(session_factory):
    """The re-read returns just the committed bars; none are invented, so
    readers still find too little history for a full window."""
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    top_up = _bars(pd.Timestamp.today().normalize(), 5)

    service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    frame = decode_frame(redis.values["price:AAPL:recent"])
    assert list(frame.index) == list(top_up.index)


def test_short_top_up_symbol_missing_from_reread_keeps_a_short_claim(session_factory, monkeypatch):
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    top_up = _top_up_after_history(session_factory, ("AAPL",))
    monkeypatch.setattr(
        service, "_get_many_from_database", lambda symbols, *a, **k: {s: (None, None) for s in symbols}
    )

    service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    frame = decode_frame(redis.values["price:AAPL:recent"])
    assert len(frame) == 5
    assert not service._covers_period(frame, "2y")
    assert "price:AAPL:fetch_meta" in redis.values


def test_short_top_up_reread_failure_leaves_redis_untouched(session_factory, monkeypatch):
    """The rows are committed; a failed re-read must not replace good cached
    history with the short frame. Readers fall back to the database."""
    old = {"price:AAPL:recent": "old-frame", "price:AAPL:fetch_meta": "old-meta"}
    redis = _DictRedis(old)
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(service, "_store_batch_in_database", lambda batch: None)

    class _FailingQuerySession:
        """Opens fine, fails mid-query: the case the helper used to swallow."""

        def query(self, *args, **kwargs):
            raise RuntimeError("database unavailable")

        def close(self):
            pass

    service._session_factory = _FailingQuerySession

    stored = service.store_refreshed_batch({"AAPL": _bars(pd.Timestamp.today(), 5)}, period="7d")

    assert stored == 0
    assert redis.values == old


def test_short_top_up_without_usable_rows_writes_nothing(session_factory):
    """A suspended stock returns NaN prices: nothing was stored, so nothing is vouched for."""
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    top_up = _top_up_after_history(session_factory, ("AAPL",))
    for column in ("Open", "High", "Low", "Close", "Adj Close"):
        top_up[column] = float("nan")
    top_up["Volume"] = 0

    service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    assert redis.values == {}


# ── A 7d top-up merges into a valid cached frame (Wave 4E) ─────────────


_POISON_AT = 100  # a DB row the cached frame does not have; visible only after a DB re-read


def _merge_setup(session_factory, redis, service):
    """600 stored bars (one poisoned in the DB only), the cached 5y frame, and a top-up
    whose first two bars repeat the last two stored bars."""
    today = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=1)[0]
    history = _bars(today - pd.offsets.BDay(3), _HISTORY_BARS)
    stored = history.copy()
    stored.iloc[_POISON_AT] = [5.0, 5.0, 5.0, 5.0, 5.0, 1]
    _store_bars(session_factory, "AAPL", stored)
    service.store_batch_in_cache({"AAPL": history}, also_store_db=False, period="5y", from_database=True)
    top_up = _bars(today, 5, close=2.0)
    top_up.iloc[:2] = history.iloc[-2:].values
    return history, top_up


def _cached_frame(redis) -> pd.DataFrame:
    return decode_frame(redis.values["price:AAPL:recent"])


def test_short_top_up_merges_into_the_cached_frame_without_a_5y_reread(session_factory):
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    history, top_up = _merge_setup(session_factory, redis, service)

    service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    merged = _cached_frame(redis)
    expected = _redis_window(pd.concat([history.iloc[:-2], top_up]))
    columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    pd.testing.assert_frame_equal(
        merged[columns], expected[columns], check_dtype=False, check_freq=False, check_names=False
    )
    assert _claims_the_redis_window(merged)
    assert "price:AAPL:fetch_meta" in redis.values


def _split(redis, history, top_up):
    # Back-adjusted 2:1 split: every overlapping bar halves.
    for column in ("Open", "High", "Low", "Close", "Adj Close"):
        top_up.iloc[:2, top_up.columns.get_loc(column)] = 0.5


def _dividend(redis, history, top_up):
    top_up.iloc[:2, top_up.columns.get_loc("Adj Close")] = 0.98


def _gap(redis, history, top_up):
    redis.values["price:AAPL:recent"] = encode_frame(
        PriceCacheService._mark_coverage(history.iloc[:-5].copy(), "5y", from_database=True)
    )


def _short_coverage(redis, history, top_up):
    redis.values["price:AAPL:recent"] = encode_frame(
        PriceCacheService._mark_coverage(history.copy(), "2y", from_database=True)
    )


def _corrupt(redis, history, top_up):
    redis.values["price:AAPL:recent"] = b"not a frame"


@pytest.mark.parametrize("unsafe", [_split, _dividend, _gap, _short_coverage, _corrupt])
def test_short_top_up_rereads_5y_history_when_the_cached_frame_cannot_be_extended(
    session_factory, unsafe
):
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    history, top_up = _merge_setup(session_factory, redis, service)
    unsafe(redis, history, top_up)

    service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    frame = _cached_frame(redis)
    assert list(frame.index) == list(_redis_window(pd.concat([history.iloc[:-2], top_up])).index)
    assert float(frame["Close"].loc[history.index[_POISON_AT]]) == 5.0
    assert _claims_the_redis_window(frame)


def test_failed_db_write_leaves_a_mergeable_cached_frame_untouched(session_factory):
    from sqlalchemy.exc import OperationalError

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    _, top_up = _merge_setup(session_factory, redis, service)
    before = dict(redis.values)
    service._session_factory = _commit_fails(session_factory)

    with pytest.raises(OperationalError):
        service.store_refreshed_batch({"AAPL": top_up}, period="7d")

    assert redis.values == before


# ── One Redis namespace per symbol (Wave 4E) ───────────────────────────


def _final_hk_frame() -> pd.DataFrame:
    return _bars(pd.Timestamp("2026-07-03"), 250, close=300.0)


@pytest.mark.parametrize(
    ("write", "read_market"),
    [
        (lambda service, frame: service.store_batch_in_cache({"0700.HK": frame}, also_store_db=False, market="HK"), None),
        (lambda service, frame: service.store_batch_in_cache({"0700.HK": frame}, also_store_db=False), "HK"),
        (lambda service, frame: service.store_refreshed_batch({"0700.HK": frame}), None),
        (lambda service, frame: service.store_in_cache("0700.HK", frame, also_store_db=False, market="HK"), None),
    ],
    ids=["batch_hk_read_unscoped", "batch_unscoped_read_hk", "refreshed_read_unscoped", "single_hk_read_unscoped"],
)
def test_non_us_symbol_is_cached_once_and_served_from_redis_for_any_market(
    session_factory, monkeypatch, write, read_market
):
    import app.services.price_cache_service as module

    monkeypatch.setattr(module, "get_eastern_now", lambda: _utc(2026, 7, 3, 9, 0).astimezone(module.EASTERN))
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(service, "_store_batch_in_database", lambda batch: None)
    frame = _final_hk_frame()

    write(service, frame)

    assert _frame_keys(redis) == {
        "price:0700.HK:recent", "price:0700.HK:fetch_meta",
    }

    def no_fallback(*args, **kwargs):
        raise AssertionError("served from Redis; no database fallback")

    monkeypatch.setattr(service, "_resolve_bulk_fallback", no_fallback)
    served = service.get_many(["0700.HK"], period="2y", market=read_market)["0700.HK"]
    assert float(served["Close"].iloc[-1]) == 300.0


class _WriteCountingRedis(_DictRedis):
    def __init__(self) -> None:
        super().__init__()
        self.direct_setex = 0
        self.pipeline_executes = 0

    def setex(self, key, ttl, value):
        self.direct_setex += 1
        super().setex(key, ttl, value)

    def pipeline(self):
        pipe = super().pipeline()
        execute = pipe.execute

        def counted(raise_on_error=True):
            self.pipeline_executes += 1
            return execute(raise_on_error)

        pipe.execute = counted
        return pipe


def test_database_hits_are_backfilled_to_redis_in_chunked_pipelines(session_factory, monkeypatch):
    import app.services.price_cache_service as module

    _store_bulk_prices(session_factory)
    _store_hk_prices(session_factory, "MSFT", date(2026, 7, 2))
    symbols = ["0700.HK", "9988.HK", "AAPL", "MSFT"]
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    monkeypatch.setattr(module.settings, "redis_pipeline_chunk_size", 2)
    redis = _WriteCountingRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    result = service.get_many(symbols, period="2y")

    assert all(result[symbol] is not None for symbol in symbols)
    assert {f"price:{symbol}:recent" for symbol in symbols} <= set(redis.values)
    assert redis.direct_setex == 0
    assert redis.pipeline_executes == 4  # two read chunks, two write chunks


def test_bulk_fallback_looks_up_the_universe_once(session_factory, monkeypatch):
    import app.services.bulk_data_fetcher as bulk_module
    import app.services.price_cache_service as module
    from sqlalchemy import event

    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), _DictRedis())

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)
    engine = session_factory.kw["bind"]
    universe_queries = []

    def record(conn, cursor, statement, *args):
        if "stock_universe" in statement:
            universe_queries.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        service.get_many(["0700.HK", "AAPL", "NEWCO"], period="2y")
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert len(universe_queries) == 1


# ── After-close stale scan covers every market ─────────────────────────


def test_stale_intraday_scan_finds_mid_session_bars_in_any_market(session_factory):
    redis = _DictRedis({
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 2, 3, 0), legacy_flag=False),
        # 12:00 HKT: lunch break, market "closed" but the day's bar is still partial.
        "price:9988.HK:fetch_meta": _meta(_utc(2026, 7, 2, 4, 0), legacy_flag=False),
        "price:AAPL:fetch_meta": _meta(_utc(2026, 7, 2, 18, 0), legacy_flag=True),
        "price:MSFT:fetch_meta": _meta(_utc(2026, 7, 2, 21, 0), legacy_flag=False),
    })
    # 06:00 ET on the US holiday: the old scan returned nothing before 16:30 ET.
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    assert sorted(service.get_stale_intraday_symbols()) == ["0700.HK", "9988.HK", "AAPL"]


# ── Writers record the market-aware session state ──────────────────────


def test_fetch_metadata_marks_hk_fetch_during_hk_session_as_intraday(session_factory, monkeypatch):
    import app.services.price_cache_service as module

    fetched_at = _utc(2026, 7, 2, 3, 0)  # 11:00 HKT, US closed
    monkeypatch.setattr(module, "get_eastern_now", lambda: fetched_at.astimezone(module.EASTERN))
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(fetched_at), redis)

    service._store_fetch_metadata("0700.HK", market="HK")

    meta = json.loads(redis.values["price:0700.HK:fetch_meta"])
    assert meta["market"] == "HK"
    assert meta["needs_refresh_after_close"] is True
    assert meta["market_was_open"] is True


# ── Fetch metadata is stamped only after the DB write succeeds (#437) ──


def _commit_fails(session_factory):
    from sqlalchemy.exc import OperationalError

    def factory():
        db = session_factory()

        def commit():
            raise OperationalError("COMMIT", {}, Exception("lock timeout"))

        db.commit = commit
        return db

    return factory


def _recent_frame() -> pd.DataFrame:
    days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=5)
    return pd.DataFrame(
        {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Adj Close": 1.0, "Volume": 1},
        index=days,
    )


def _full_fetch(service, frame):
    service._fetch_direct_historical_data = lambda symbol, period: frame
    service._fetch_full_and_cache("AAPL", "2y")


def _incremental_fetch(service, frame):
    # Two uncached bars, so a rejected latest bar still leaves one row to write.
    service._fetch_direct_historical_data = lambda symbol, period: frame
    service._fetch_incremental_and_merge(
        "AAPL", "2y", cached_data=frame.iloc[:-2], last_cached_date=frame.index[-3].date()
    )


_PRICE_WRITERS = {
    "batch": lambda service, frame: service.store_batch_in_cache({"AAPL": frame}),
    "refreshed_batch": lambda service, frame: service.store_refreshed_batch({"AAPL": frame}),
    "refreshed_batch_7d": lambda service, frame: service.store_refreshed_batch(
        {"AAPL": frame}, period="7d"
    ),
    "single": lambda service, frame: service.store_in_cache("AAPL", frame),
    "full_fetch": _full_fetch,
    "incremental_fetch": _incremental_fetch,
}


_BATCH_WRITERS = {"batch", "refreshed_batch", "refreshed_batch_7d"}


@pytest.mark.parametrize("name", _PRICE_WRITERS)
def test_failed_db_write_leaves_redis_frame_and_metadata_untouched(session_factory, name):
    # Writing the frame without fresh metadata would pair today's bar with the
    # older record, so a partial bar could pass as final; keep the old pair.
    from sqlalchemy.exc import OperationalError

    redis = _DictRedis()
    service = _service(_commit_fails(session_factory), _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    if name in _BATCH_WRITERS:
        # Refresh runners classify the error (retry transient ones) and mark the
        # batch failed; swallowing it would report a lost write as refreshed.
        with pytest.raises(OperationalError):
            _PRICE_WRITERS[name](service, _recent_frame())
    else:
        _PRICE_WRITERS[name](service, _recent_frame())

    assert redis.values == {}


def test_bulk_fallback_still_returns_fetched_frames_when_db_write_fails(session_factory, monkeypatch):
    import app.services.bulk_data_fetcher as bulk_module
    import app.services.price_cache_service as module

    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    redis = _DictRedis()
    service = _service(_commit_fails(session_factory), _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    frame = _recent_frame()

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            return {symbol: {"has_error": False, "price_data": frame} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)

    result = service.get_many(["AAPL"], period="2y")

    assert result["AAPL"] is not None
    assert redis.values == {}


@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_successful_db_write_stamps_fetch_metadata(session_factory, write):
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    write(service, _recent_frame())

    assert "price:AAPL:fetch_meta" in redis.values
    assert "price:AAPL:recent" in redis.values


# ── A dropped latest bar must not certify the row it failed to replace (#449) ──


def _frame_with_nan_latest_close() -> pd.DataFrame:
    frame = _recent_frame()
    frame.loc[frame.index[-1], "Close"] = float("nan")
    return frame


def _store_partial_row(session_factory, day) -> None:
    db = session_factory()
    db.add(StockPrice(symbol="AAPL", date=day, open=0.5, high=0.5, low=0.5, close=0.5, volume=1))
    db.commit()
    db.close()


@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_dropped_latest_bar_does_not_vouch_for_the_stored_partial_row(session_factory, write):
    frame = _frame_with_nan_latest_close()
    _store_partial_row(session_factory, frame.index[-1].date())
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    write(service, frame)

    # The committed rows retire any cached prior volume; nothing vouches for them.
    assert _frame_keys(redis) == set()


@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_dropped_latest_bar_without_a_stored_row_is_still_stamped(session_factory, write):
    # Illiquid tickers get NaN rows on no-trade days; they must keep caching.
    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    write(service, _frame_with_nan_latest_close())

    assert "price:AAPL:fetch_meta" in redis.values
    assert "price:AAPL:recent" in redis.values


def test_unavailable_stored_row_check_does_not_vouch_for_the_dropped_bar():
    def no_session():
        raise RuntimeError("database unavailable")

    service = _service(no_session, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), _DictRedis())
    raw = _frame_with_nan_latest_close()

    assert service._unreplaced_rejected_rows({"AAPL": raw}, {"AAPL": raw.iloc[:-1]}) == {"AAPL"}


def test_a_us_calendar_failure_on_the_write_path_warns(session_factory, caplog):
    import app.services.price_cache_service as module

    broken = _service(session_factory, _BrokenCalendar())
    with caplog.at_level(logging.WARNING, logger=module.__name__):
        broken._fetch_metadata_payload("US", _utc(2026, 7, 2, 15, 0))

    assert any("Calendar unavailable for US" in r.getMessage() for r in caplog.records)


def test_get_many_rejects_partial_db_bar_marked_by_legacy_fetch_meta(session_factory, monkeypatch):
    import app.services.bulk_data_fetcher as bulk_module
    import app.services.price_cache_service as module

    class _PinnedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 7, 3, 10, 0, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", _PinnedDatetime)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    # Verify the DB fixture itself is fresh and readable without the legacy partial marker.
    baseline_service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), _DictRedis())
    assert baseline_service.get_cached_only_fresh("0700.HK", period="2y", market="HK") is not None

    redis = _DictRedis({"price:HK:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 4, 0), legacy_flag=True)})
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    fetched: list[str] = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            fetched.extend(symbols)
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)

    service.get_many(["0700.HK"], period="2y", market="HK")

    assert fetched == ["0700.HK"]
    assert "price:0700.HK:recent" not in redis.values
    assert service.get_cached_only_fresh("0700.HK", period="2y", market="HK") is None


def test_delta_merge_cas_falls_back_to_5y_reread_when_bundle_invalidates_recent(session_factory):
    from app.services.price_cache_service import _COVERAGE_ATTR

    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    old_df = pd.DataFrame(
        {
            "Open": 10.0,
            "High": 11.0,
            "Low": 9.0,
            "Close": 10.0,
            "Adj Close": 1.0,
            "Volume": 100,
        },
        index=dates[:-1],
    )
    old_df.attrs[_COVERAGE_ATTR] = 1825
    with session_factory() as db:
        db.add(StockUniverse(symbol="CAS1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.add_all(
            [
                StockPrice(
                    symbol="CAS1",
                    date=day.date(),
                    open=10.0,
                    high=11.0,
                    low=9.0,
                    close=10.0,
                    adj_close=0.8,  # Repaired in DB by concurrent bundle import
                    volume=100,
                )
                for day in dates[:-1]
            ]
        )
        db.commit()

    redis = _DictRedis({"price:CAS1:recent": encode_frame(old_df)})
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)

    original_get_db = service._get_many_from_database
    db_periods: list[str] = []

    def _invalidate_mid_merge(symbols, period, *args, **kwargs):
        db_periods.append(period)
        if period == "7d":
            # Simulate a concurrent bundle import deleting Redis keys mid-merge.
            redis.values.pop("price:CAS1:recent", None)
        return original_get_db(symbols, period, *args, **kwargs)

    service._get_many_from_database = _invalidate_mid_merge
    top_up = pd.DataFrame(
        {
            "Open": [10.0, 10.5],
            "High": [11.0, 11.5],
            "Low": [9.0, 9.5],
            "Close": [10.0, 10.5],
            "Adj Close": [1.0, 1.05],
            "Volume": [100, 120],
        },
        index=dates[-2:],
    )

    service.store_refreshed_batch({"CAS1": top_up}, period="7d")
    assert db_periods == ["7d", "5y"]
    stored = decode_frame(redis.values["price:CAS1:recent"])
    # Historical rows must carry the DB's repaired 0.8, not the invalidated cached 1.0.
    assert float(stored.iloc[0]["Adj Close"]) == pytest.approx(0.8)


def test_delta_merge_rejects_bad_adj_close_and_handles_unsorted_top_up(session_factory):
    from app.services.price_cache_service import _COVERAGE_ATTR

    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    with session_factory() as db:
        for sym in ("NOADJ", "UNSORT"):
            db.add(StockUniverse(symbol=sym, market="US", exchange="NASDAQ", is_active=True, status="active"))
            db.add_all(
                [
                    StockPrice(
                        symbol=sym,
                        date=day.date(),
                        open=10.0,
                        high=11.0,
                        low=9.0,
                        close=10.0,
                        adj_close=9.5,
                        volume=1,
                    )
                    for day in dates[:-1]
                ]
            )
        db.commit()

    # NOADJ cached frame is missing Adj Close entirely; UNSORT has valid Adj Close.
    noadj_cached = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Volume": 1},
        index=dates[:-1],
    )
    noadj_cached.attrs[_COVERAGE_ATTR] = 1825
    unsort_cached = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 9.5, "Volume": 1},
        index=dates[:-1],
    )
    unsort_cached.attrs[_COVERAGE_ATTR] = 1825

    redis = _DictRedis(
        {
            "price:NOADJ:recent": encode_frame(noadj_cached),
            "price:UNSORT:recent": encode_frame(unsort_cached),
        }
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    original_get_db = service._get_many_from_database
    db_calls: list[tuple[list[str], str]] = []

    def _record_db(symbols, period, *args, **kwargs):
        db_calls.append((list(symbols), period))
        return original_get_db(symbols, period, *args, **kwargs)

    service._get_many_from_database = _record_db

    # Unsorted top-up: earliest overlap date appears at position 1 with repaired volume 4321.
    unsorted_idx = [dates[-2], dates[-3], dates[-1]]
    unsort_top_up = pd.DataFrame(
        {
            "Open": [10.0, 10.0, 10.5],
            "High": [11.0, 11.0, 11.5],
            "Low": [9.0, 9.0, 9.5],
            "Close": [10.0, 10.0, 10.5],
            "Adj Close": [9.5, 9.5, 10.0],
            "Volume": [1, 4321, 50],
        },
        index=pd.DatetimeIndex(unsorted_idx),
    )
    noadj_top_up = pd.DataFrame(
        {
            "Open": [10.0, 10.5],
            "High": [11.0, 11.5],
            "Low": [9.0, 9.5],
            "Close": [10.0, 10.5],
            "Volume": [1, 50],
        },
        index=dates[-2:],
    )

    service.store_refreshed_batch({"NOADJ": noadj_top_up, "UNSORT": unsort_top_up}, period="7d")

    # UNSORT took the 7d delta merge without a 5y reread; NOADJ fell back to 5y DB reread.
    assert db_calls == [(["UNSORT"], "7d"), (["NOADJ"], "5y")]
    stored_noadj = decode_frame(redis.values["price:NOADJ:recent"])
    assert "Adj Close" in stored_noadj.columns
    assert stored_noadj["Adj Close"].notna().all()

    stored_unsort = decode_frame(redis.values["price:UNSORT:recent"])
    assert int(stored_unsort.loc[dates[-3], "Volume"]) == 4321


def test_real_redis_bundle_import_evicts_delta_merge_published_between_commit_and_invalidation(
    session_factory, tmp_path
):
    import shutil
    import subprocess
    import tempfile
    import time
    import redis as redis_pkg
    from app.services.daily_price_bundle_service import DailyPriceBundleService
    from app.services.price_cache_service import _COVERAGE_ATTR

    redis_server = shutil.which("redis-server")
    if redis_server is None:
        pytest.skip("redis-server binary is not installed")

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="redis-") as sock_dir:
        socket_path = f"{sock_dir}/r.sock"
        server = subprocess.Popen(
            [redis_server, "--port", "0", "--unixsocket", socket_path, "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            conn = redis_pkg.Redis(unix_socket_path=socket_path)
            for _ in range(50):
                if server.poll() is not None:
                    raise RuntimeError(f"redis-server exited early: {server.returncode}")
                try:
                    if conn.ping():
                        break
                except redis_pkg.ConnectionError:
                    time.sleep(0.1)

            dates = pd.bdate_range("2025-01-02", "2026-07-03")
            bundle_dates = dates[:-1]  # Through 2026-07-02
            old_df = pd.DataFrame(
                {
                    "Open": 10.0,
                    "High": 11.0,
                    "Low": 9.0,
                    "Close": 10.0,
                    "Adj Close": 1.0,
                    "Volume": 100,
                },
                index=bundle_dates,
            )
            old_df.attrs[_COVERAGE_ATTR] = 1825

            for sym in ("SAME1", "AHEAD1"):
                with session_factory() as db:
                    db.add(StockUniverse(symbol=sym, market="US", exchange="NASDAQ", is_active=True, status="active"))
                    db.commit()
                conn.set(f"price:{sym}:recent", encode_frame(old_df))

            price_cache = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), conn)
            bundle_service = DailyPriceBundleService()
            bundle_path = tmp_path / "daily-price-us.json"
            bundle_path.write_text(
                json.dumps(
                    {
                        "schema_version": bundle_service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                        "market": "US",
                        "generated_at": "2026-07-02T22:00:00Z",
                        "as_of_date": bundle_dates[-1].strftime("%Y-%m-%d"),
                        "bar_period": bundle_service.DAILY_PRICE_BAR_PERIOD,
                        "source_revision": "daily_prices_us:20260702220000",
                        "symbol_count": 2,
                        "rows": [
                            {
                                "symbol": sym,
                                "prices": [
                                    {
                                        "date": day.strftime("%Y-%m-%d"),
                                        "open": 10.0,
                                        "high": 11.0,
                                        "low": 9.0,
                                        "close": 10.0,
                                        "adj_close": (
                                            0.8 if day < bundle_dates[-2] else 1.0
                                        ),  # Repaired older history before overlap window
                                        "volume": 100,
                                    }
                                    for day in bundle_dates
                                ],
                            }
                            for sym in ("SAME1", "AHEAD1")
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Interleave: delta publishes AFTER bundle commits, BEFORE bundle invalidation.
            # SAME1 writes a same-date delta; AHEAD1 writes a newer-date (2026-07-03) delta.
            same_top_up = pd.DataFrame(
                {
                    "Open": [10.0],
                    "High": [11.0],
                    "Low": [9.0],
                    "Close": [10.0],
                    "Adj Close": [1.0],
                    "Volume": [100],
                },
                index=bundle_dates[-1:],
            )
            ahead_top_up = pd.DataFrame(
                {
                    "Open": [10.0, 10.5],
                    "High": [11.0, 11.5],
                    "Low": [9.0, 9.5],
                    "Close": [10.0, 10.5],
                    "Adj Close": [1.0, 1.05],
                    "Volume": [100, 120],
                },
                index=dates[-2:],
            )

            with session_factory() as db:
                original_commit = db.commit

                def _commit_then_delta_publish():
                    original_commit()
                    price_cache.store_refreshed_batch(
                        {"SAME1": same_top_up, "AHEAD1": ahead_top_up},
                        period="7d",
                    )

                db.commit = _commit_then_delta_publish
                bundle_service.import_daily_price_bundle(
                    db,
                    input_path=bundle_path,
                    price_cache=price_cache,
                    checkpoint=True,
                )

            # Both recycled delta frames must be evicted; AHEAD1 keeps its fetch_meta marker.
            assert conn.get("price:SAME1:recent") is None
            assert conn.get("price:AHEAD1:recent") is None
            assert conn.get("price:AHEAD1:fetch_meta") is not None

            # Next cache-only reads reload repaired 0.8 history from PostgreSQL/DB.
            reloaded = price_cache.get_many_cached_only_fresh(["SAME1", "AHEAD1"], period="2y")
            assert float(reloaded["SAME1"].iloc[0]["Adj Close"]) == pytest.approx(0.8)
            assert float(reloaded["AHEAD1"].iloc[0]["Adj Close"]) == pytest.approx(0.8)
            assert reloaded["AHEAD1"].index[-1] == dates[-1]
        finally:
            server.terminate()
            server.wait()


def test_real_redis_bundle_import_evicts_unchanged_ahead_recent_breaking_inflight_delta_cas(
    session_factory, tmp_path
):
    """B_snap -> B_commit -> D_commit + D_read -> B_inv -> D_cas must never cache stale 1.0."""
    import shutil
    import subprocess
    import tempfile
    import time
    import redis as redis_pkg
    from app.services.daily_price_bundle_service import DailyPriceBundleService
    from app.services.price_cache_service import _COVERAGE_ATTR

    redis_server = shutil.which("redis-server")
    if redis_server is None:
        pytest.skip("redis-server binary is not installed")

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="redis-") as sock_dir:
        socket_path = f"{sock_dir}/r.sock"
        server = subprocess.Popen(
            [redis_server, "--port", "0", "--unixsocket", socket_path, "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            conn = redis_pkg.Redis(unix_socket_path=socket_path)
            for _ in range(50):
                if server.poll() is not None:
                    raise RuntimeError(f"redis-server exited early: {server.returncode}")
                try:
                    if conn.ping():
                        break
                except redis_pkg.ConnectionError:
                    time.sleep(0.1)

            dates = pd.bdate_range("2025-01-02", "2026-07-03")
            bundle_dates = dates[:-1]
            old_df = pd.DataFrame(
                {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 1.0, "Volume": 100},
                index=bundle_dates,
            )
            old_df.attrs[_COVERAGE_ATTR] = 1825

            with session_factory() as db:
                db.add(StockUniverse(symbol="RACE1", market="US", exchange="NASDAQ", is_active=True, status="active"))
                db.commit()
            conn.set("price:RACE1:recent", encode_frame(old_df))
            conn.set(
                "price:RACE1:fetch_meta",
                json.dumps({"fetch_timestamp": "2026-07-02T21:00:00+00:00", "market": "US"}),
            )

            price_cache = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), conn)
            bundle_service = DailyPriceBundleService()
            bundle_path = tmp_path / "daily-price-us-race.json"
            bundle_path.write_text(
                json.dumps(
                    {
                        "schema_version": bundle_service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                        "market": "US",
                        "generated_at": "2026-07-02T22:00:00Z",
                        "as_of_date": bundle_dates[-1].strftime("%Y-%m-%d"),
                        "bar_period": bundle_service.DAILY_PRICE_BAR_PERIOD,
                        "source_revision": "daily_prices_us:20260702220000",
                        "symbol_count": 1,
                        "rows": [
                            {
                                "symbol": "RACE1",
                                "prices": [
                                    {
                                        "date": day.strftime("%Y-%m-%d"),
                                        "open": 10.0,
                                        "high": 11.0,
                                        "low": 9.0,
                                        "close": 10.0,
                                        "adj_close": 0.8 if day < bundle_dates[-2] else 1.0,
                                        "volume": 100,
                                    }
                                    for day in bundle_dates
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            top_up = pd.DataFrame(
                {
                    "Open": [10.0, 10.5],
                    "High": [11.0, 11.5],
                    "Low": [9.0, 9.5],
                    "Close": [10.0, 10.5],
                    "Adj Close": [1.0, 1.05],
                    "Volume": [100, 120],
                },
                index=dates[-2:],
            )

            staged: dict[str, Any] = {}
            with session_factory() as db:
                original_commit = db.commit

                def _commit_then_delta_reads_before_invalidation():
                    original_commit()
                    # Delta commits D+1 and reads R0 BEFORE bundle invalidation runs.
                    price_cache._store_batch_in_database({"RACE1": top_up})
                    (
                        staged["merged"],
                        staged["expected_raw"],
                        staged["expected_lineage"],
                        staged["validated_revisions"],
                    ) = price_cache._extend_cached_frames({"RACE1": top_up})

                db.commit = _commit_then_delta_reads_before_invalidation
                bundle_service.import_daily_price_bundle(
                    db, input_path=bundle_path, price_cache=price_cache, checkpoint=True
                )

            # Bundle invalidation must have evicted R0 while preserving fetch_meta.
            assert conn.get("price:RACE1:recent") is None
            assert conn.get("price:RACE1:fetch_meta") is not None

            # Now the in-flight delta CAS runs and MUST conflict instead of writing stale 1.0.
            written, conflicted = price_cache._write_delta_merged_frames(
                staged["merged"],
                staged["expected_raw"],
                staged["expected_lineage"],
                validated_revisions=staged["validated_revisions"],
            )
            assert written == 0
            assert conflicted == ["RACE1"]
        finally:
            server.terminate()
            server.wait()


def test_get_many_cached_only_fresh_respects_legacy_four_part_fetch_meta_for_all_markets(
    session_factory, monkeypatch
):
    import app.services.price_cache_service as module

    class _PinnedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 7, 3, 21, 0, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", _PinnedDatetime)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    dates = pd.bdate_range("2026-04-01", "2026-07-03")
    with session_factory() as db:
        if db.query(StockUniverse).filter_by(symbol="0005.HK").first() is None:
            db.add(StockUniverse(symbol="0005.HK", market="HK", exchange="HKEX", is_active=True, status="active"))
        for sym in ("0700.HK", "0005.HK", "AAPL"):
            db.add_all(
                [
                    StockPrice(
                        symbol=sym,
                        date=day.date(),
                        open=10.0,
                        high=11.0,
                        low=9.0,
                        close=10.0,
                        adj_close=10.0,
                        volume=100,
                    )
                    for day in dates
                ]
            )
        db.commit()

    # Verify the DB fixtures are fresh and readable when no legacy partial markers exist.
    baseline = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), _DictRedis())
    baseline_res = baseline.get_many_cached_only_fresh(["0700.HK", "0005.HK", "AAPL"], period="2y")
    assert all(baseline_res[sym] is not None for sym in ("0700.HK", "0005.HK", "AAPL"))

    # Pre-cutover legacy 4-part partial markers:
    # - 0700.HK under price:HK:... (2026-07-03 04:00 UTC = 12:00 HKT mid-session)
    # - 0005.HK under unscoped price:US:... (2026-07-03 04:00 UTC = 12:00 HKT mid-session)
    # - AAPL under price:US:... (2026-07-02 17:00 UTC = 13:00 ET mid-session; 2026-07-03 is US holiday)
    redis = _DictRedis(
        {
            "price:HK:0700.HK:fetch_meta": json.dumps(
                {"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"}
            ),
            "price:US:0005.HK:fetch_meta": json.dumps(
                {"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "US"}
            ),
            "price:US:AAPL:fetch_meta": json.dumps(
                {"fetch_timestamp": "2026-07-02T17:00:00+00:00", "market": "US"}
            ),
        }
    )
    # At 2026-07-03 21:00 UTC, HK July 3 and US July 2 sessions are both closed.
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)

    results = service.get_many_cached_only_fresh(["0700.HK", "0005.HK", "AAPL"], period="2y")
    assert {sym: (val is None) for sym, val in results.items()} == {
        "0700.HK": True,
        "0005.HK": True,
        "AAPL": True,
    }
    assert service.get_cached_only_fresh("0005.HK", period="2y", market="HK") is None


def test_non_us_unscoped_legacy_us_fetch_meta_cleanup_and_deterministic_scan(session_factory):
    import fnmatch

    class _GlobRedis(_DictRedis):
        def scan(self, cursor, match=None, count=None):
            return 0, [k for k in self.values if fnmatch.fnmatchcase(k, match)]

        def delete(self, *keys):
            for key in keys:
                self.values.pop(key, None)

    partial_hk = json.dumps({"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"})
    final_hk = json.dumps({"fetch_timestamp": "2026-07-03T10:00:00+00:00", "market": "HK"})

    # 1. Dual legacy keys (HK partial + US newer final) must be SCAN-order-independent.
    for key_order in (
        {"price:HK:0700.HK:fetch_meta": partial_hk, "price:US:0700.HK:fetch_meta": final_hk},
        {"price:US:0700.HK:fetch_meta": final_hk, "price:HK:0700.HK:fetch_meta": partial_hk},
    ):
        redis = _GlobRedis(key_order)
        service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)
        assert service.get_stale_intraday_symbols() == []

    # 2. Bundle invalidation for HK must also delete leftover price:US:0700.HK:fetch_meta.
    redis = _GlobRedis(
        {
            "price:0700.HK:recent": b"blob",
            "price:0700.HK:fetch_meta": final_hk,
            "price:HK:0700.HK:fetch_meta": partial_hk,
            "price:US:0700.HK:fetch_meta": partial_hk,
        }
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)
    snapshot = service.snapshot_symbol_keys(["0700.HK"], market="HK")
    cleared = service.invalidate_symbols_if_unchanged(["0700.HK"], snapshot, market="HK")
    assert cleared == 1
    assert "price:US:0700.HK:fetch_meta" not in redis.values
    assert service.get_stale_intraday_symbols() == []


def test_unusable_canonical_fetch_meta_falls_back_to_legacy_across_all_readers(
    session_factory, monkeypatch
):
    import fnmatch
    import app.services.price_cache_service as module

    class _PinnedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 7, 3, 12, 0, tzinfo=tz)

    class _GlobRedis(_DictRedis):
        def scan(self, cursor, match=None, count=None):
            return 0, [k for k in self.values if fnmatch.fnmatchcase(k, match)]

    monkeypatch.setattr(module, "datetime", _PinnedDatetime)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    legacy_partial = json.dumps({"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"})

    for bad_canonical in ("not-json", "{}"):
        redis = _GlobRedis(
            {
                "price:0700.HK:fetch_meta": bad_canonical,
                "price:HK:0700.HK:fetch_meta": legacy_partial,
            }
        )
        service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)
        assert service.get_stale_intraday_symbols() == ["0700.HK"]
        assert service.get_cached_only_fresh("0700.HK", period="2y", market="HK") is None
        assert service.get_many_cached_only_fresh(["0700.HK"], period="2y")["0700.HK"] is None


def test_store_batch_fallback_skips_acknowledged_chunks_and_newer_uncertain_writes(
    session_factory, monkeypatch
):
    import app.services.price_cache_service as module

    monkeypatch.setattr(module.settings, "redis_pipeline_chunk_size", 1)
    _pin_service_clock(monkeypatch, 2026, 7, 3, 10, 0)
    monkeypatch.setattr(module, "get_eastern_now", lambda: _utc(2026, 7, 3, 10, 0))

    class _ChunkFailRedis(_DictRedis):
        def __init__(self):
            super().__init__()
            self.exec_calls = 0

        def pipeline(self):
            parent = self

            class _P:
                def __init__(self):
                    self.ops = []

                def setex(self, key, ttl, value):
                    self.ops.append(("setex", key, value))
                    return self

                def delete(self, *keys):
                    self.ops.append(("delete", keys, None))
                    return self

                def execute(self):
                    parent.exec_calls += 1
                    if parent.exec_calls == 2:
                        # Simulate a concurrent newer write arriving on the uncertain symbol.
                        parent.values["price:SYM2:fetch_meta"] = json.dumps(
                            {"fetch_timestamp": "2026-07-03T11:00:00+00:00", "market": "US"}
                        )
                        raise RuntimeError("chunk 2 timeout")
                    for op, key, val in self.ops:
                        if op == "setex":
                            parent.values[key] = val
                        elif op == "delete":
                            for k in key:
                                parent.values.pop(k, None)
                    return [True] * len(self.ops)

            return _P()

    redis = _ChunkFailRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)
    df = pd.DataFrame(
        {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.0], "Adj Close": [10.0], "Volume": [10]},
        index=pd.DatetimeIndex(["2026-07-03"]),
    )
    fallback_calls: list[str] = []
    real_store = service._store_recent_in_redis

    def _spy_store(symbol, *args, **kwargs):
        fallback_calls.append(symbol)
        return real_store(symbol, *args, **kwargs)

    service._store_recent_in_redis = _spy_store
    written = service.store_batch_in_cache(
        {"SYM1": df, "SYM2": df, "SYM3": df},
        also_store_db=False,
        market="US",
    )

    # SYM1 was acknowledged in chunk 1 (never retried), SYM2 had a newer timestamp (skipped),
    # and SYM3 was unattempted (written via fallback).
    assert fallback_calls == ["SYM3"]
    assert written == 2
    assert json.loads(redis.values["price:SYM2:fetch_meta"])["fetch_timestamp"] == "2026-07-03T11:00:00+00:00"
    assert json.loads(redis.values["price:SYM3:fetch_meta"])["fetch_timestamp"] == "2026-07-03T10:00:00+00:00"


def _pin_service_clock(
    monkeypatch,
    year: int = 2026,
    month: int = 7,
    day: int = 3,
    hour: int = 21,
    minute: int = 0,
) -> None:
    """Pin ``price_cache_service.datetime.now`` so fixed-date fixtures never drift."""
    import app.services.price_cache_service as module

    class _PinnedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(year, month, day, hour, minute, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", _PinnedDatetime)


def test_delta_merge_forces_5y_reread_on_unobserved_bundle_repair_or_committed_basis_mismatch(
    session_factory, tmp_path, monkeypatch
):
    from app.services.daily_price_bundle_service import DailyPriceBundleService
    from app.services.price_cache_service import _BUNDLE_REVISION_ATTR, _COVERAGE_ATTR

    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)

    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    bundle_dates = dates[:-1]

    # Case 1: Bundle fills a missing historical bar and advances AppSetting bundle_revision
    # while Redis snapshot fails (skipping invalidation). Next 7d top-up MUST reread 5y DB.
    gapped_dates = bundle_dates.delete(10)  # Missing 2025-01-16 in cached prefix
    gapped_df = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 1.0, "Volume": 100},
        index=gapped_dates,
    )
    gapped_df.attrs[_COVERAGE_ATTR] = 1825

    with session_factory() as db:
        db.add(StockUniverse(symbol="GAP1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.add(StockUniverse(symbol="BASIS1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        # BASIS1 already holds repaired 50.0 on the overlap bar in DB, while cache+provider have 100.0.
        db.add_all(
            [
                StockPrice(
                    symbol="BASIS1",
                    date=day.date(),
                    open=50.0,
                    high=51.0,
                    low=49.0,
                    close=50.0,
                    adj_close=50.0,
                    volume=100,
                )
                for day in bundle_dates
            ]
        )
        db.commit()

    redis = _DictRedis(
        {
            "price:GAP1:recent": encode_frame(gapped_df),
            "price:GAP1:fetch_meta": json.dumps({"fetch_timestamp": "2026-07-02T21:00:00+00:00", "market": "US"}),
        }
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)

    # Import bundle filling GAP1's missing bar while snapshot_symbol_keys fails.
    bundle_service = DailyPriceBundleService()
    bundle_path = tmp_path / "us-gap.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": bundle_service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "generated_at": "2026-07-02T22:00:00Z",
                "as_of_date": bundle_dates[-1].strftime("%Y-%m-%d"),
                "bar_period": bundle_service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260702220000",
                "symbol_count": 1,
                "rows": [
                    {
                        "symbol": "GAP1",
                        "prices": [
                            {
                                "date": day.strftime("%Y-%m-%d"),
                                "open": 10.0,
                                "high": 11.0,
                                "low": 9.0,
                                "close": 10.0,
                                "adj_close": 1.0,
                                "volume": 100,
                            }
                            for day in bundle_dates
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    class _SnapFailProxy:
        def snapshot_symbol_keys(self, *args, **kwargs):
            raise RuntimeError("redis temporarily unreachable")

    with session_factory() as db:
        bundle_service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=_SnapFailProxy())

    # Cache BASIS1 with matching bundle_revision on the frame but 100.0 basis while DB holds 50.0 on overlap date.
    basis_cached = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Adj Close": 100.0, "Volume": 100},
        index=bundle_dates,
    )
    basis_cached.attrs[_COVERAGE_ATTR] = 1825
    basis_cached.attrs[_BUNDLE_REVISION_ATTR] = "daily_prices_us:20260702220000"
    redis.values["price:BASIS1:recent"] = encode_frame(basis_cached)
    redis.values["price:BASIS1:fetch_meta"] = json.dumps(
        {
            "fetch_timestamp": "2026-07-02T22:30:00+00:00",
            "market": "US",
            "bundle_revision": "daily_prices_us:20260702220000",
        }
    )

    gap_top_up = pd.DataFrame(
        {"Open": [10.0, 10.5], "High": [11.0, 11.5], "Low": [9.0, 9.5], "Close": [10.0, 10.5], "Adj Close": [1.0, 1.05], "Volume": [100, 120]},
        index=dates[-2:],
    )
    basis_top_up = pd.DataFrame(
        {"Open": [100.0, 101.0], "High": [101.0, 102.0], "Low": [99.0, 100.0], "Close": [100.0, 101.0], "Adj Close": [100.0, 101.0], "Volume": [100, 120]},
        index=dates[-2:],
    )

    service.store_refreshed_batch({"GAP1": gap_top_up, "BASIS1": basis_top_up}, period="7d")

    stored_gap = decode_frame(redis.values["price:GAP1:recent"])
    assert len(stored_gap) == len(dates)  # Missing bar 2025-01-16 was restored!
    assert bundle_dates[10] in stored_gap.index

    stored_basis = decode_frame(redis.values["price:BASIS1:recent"])
    assert float(stored_basis.iloc[0]["Close"]) == pytest.approx(50.0)  # Repaired 50-basis prefix, not mixed 100+50!


def test_stale_scan_uses_canonical_metadata_market_when_universe_lookup_fails(session_factory):
    import fnmatch

    class _GlobRedis(_DictRedis):
        def scan(self, cursor, match=None, count=None):
            return 0, [k for k in self.values if fnmatch.fnmatchcase(k, match)]

    # 2026-07-03 is a US holiday and an HK trading day; 04:00 UTC is mid-session in HK.
    # With an empty universe lookup result, canonical metadata's "market": "HK" must still
    # judge 0700.HK by the HK calendar so it is flagged stale after the HK close.
    redis = _GlobRedis(
        {
            "price:0700.HK:fetch_meta": json.dumps(
                {"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"}
            )
        }
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)
    service._lookup_active_markets = lambda _symbols: {}
    assert service.get_stale_intraday_symbols() == ["0700.HK"]


def test_get_fetch_metadata_falls_back_to_legacy_on_canonical_wrongtype(session_factory):
    class _WrongTypeRedis(_DictRedis):
        def get(self, key):
            if key == "price:0700.HK:fetch_meta":
                raise RedisResponseError("WRONGTYPE Operation against a key holding the wrong kind of value")
            return super().get(key)

    legacy = json.dumps({"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"})
    redis = _WrongTypeRedis({"price:HK:0700.HK:fetch_meta": legacy})
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)

    meta = service._get_fetch_metadata("0700.HK", market="HK")
    assert meta == {"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"}


def test_delta_publish_and_reread_do_not_stamp_or_overwrite_newer_bundle_revision(
    session_factory, monkeypatch
):
    from app.models.app_settings import AppSetting
    from app.services.daily_price_bundle_contract import daily_price_sync_state_key
    from app.services.price_cache_service import _BUNDLE_REVISION_ATTR, _COVERAGE_ATTR

    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)

    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    bundle_dates = dates[:-1]
    cached_df = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 1.0, "Volume": 100},
        index=bundle_dates,
    )
    cached_df.attrs[_COVERAGE_ATTR] = 1825
    cached_df.attrs[_BUNDLE_REVISION_ATTR] = "rev-0"

    with session_factory() as db:
        db.add(StockUniverse(symbol="REV1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.add(
            AppSetting(
                key=daily_price_sync_state_key("US"),
                value=json.dumps({"source_revision": "rev-0"}),
            )
        )
        db.add_all(
            [
                StockPrice(
                    symbol="REV1",
                    date=day.date(),
                    open=10.0,
                    high=11.0,
                    low=9.0,
                    close=10.0,
                    adj_close=1.0,
                    volume=100,
                )
                for day in bundle_dates
            ]
        )
        db.commit()

    redis = _DictRedis(
        {
            "price:REV1:recent": encode_frame(cached_df),
            "price:REV1:fetch_meta": json.dumps(
                {"fetch_timestamp": "2026-07-02T21:00:00+00:00", "market": "US", "bundle_revision": "rev-0"}
            ),
        }
    )
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    top_up = pd.DataFrame(
        {"Open": [10.0, 10.5], "High": [11.0, 11.5], "Low": [9.0, 9.5], "Close": [10.0, 10.5], "Adj Close": [1.0, 1.05], "Volume": [100, 120]},
        index=dates[-2:],
    )
    service._store_batch_in_database({"REV1": top_up})
    merged, exp_raw, exp_lineage, validated_revs = service._extend_cached_frames({"REV1": top_up})
    assert "REV1" in merged
    assert validated_revs["REV1"] == "rev-0"

    # Bundle commits rev-1 between _extend_cached_frames and _write_delta_merged_frames.
    with session_factory() as db:
        db.query(AppSetting).filter_by(key=daily_price_sync_state_key("US")).update(
            {"value": json.dumps({"source_revision": "rev-1"})}
        )
        db.commit()

    written, conflicted = service._write_delta_merged_frames(
        merged, exp_raw, exp_lineage, validated_revisions=validated_revs
    )
    assert written == 0
    assert conflicted == ["REV1"]

    # Also verify store_refreshed_batch skips publishing a 5y reread if bundle revision
    # advances while _get_many_from_database is reading pre-repair history.
    redis.values.clear()
    original_get_db = service._get_many_from_database

    def _bump_rev_during_5y_read(symbols, period, *args, **kwargs):
        result = original_get_db(symbols, period, *args, **kwargs)
        if period == "5y":
            with session_factory() as db:
                db.query(AppSetting).filter_by(key=daily_price_sync_state_key("US")).update(
                    {"value": json.dumps({"source_revision": "rev-2"})}
                )
                db.commit()
        return result

    service._get_many_from_database = _bump_rev_during_5y_read
    service.store_refreshed_batch({"REV1": top_up}, period="7d")
    assert "price:REV1:recent" not in redis.values


def test_midday_boundary_bar_matches_between_recent_window_and_prefix_count(
    session_factory, monkeypatch
):
    import app.services.price_cache_service as module

    class _NoonDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 7, 3, 12, 0, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", _NoonDatetime)
    boundary_date = date(2026, 7, 3) - pd.Timedelta(days=PriceCacheService.RECENT_DAYS)
    dates = pd.bdate_range(boundary_date, date(2026, 7, 3))
    # Ensure the exact boundary_date itself is in the frame (midnight timestamp).
    if pd.Timestamp(boundary_date) not in dates:
        dates = pd.DatetimeIndex([pd.Timestamp(boundary_date), *dates])
    history = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 10.0, "Volume": 100},
        index=dates[:-1],
    )
    with session_factory() as db:
        db.add(StockUniverse(symbol="BOUND1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.add_all(
            [
                StockPrice(
                    symbol="BOUND1",
                    date=day.date(),
                    open=10.0,
                    high=11.0,
                    low=9.0,
                    close=10.0,
                    adj_close=10.0,
                    volume=100,
                )
                for day in dates[:-1]
            ]
        )
        db.commit()

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), redis)
    service.store_batch_in_cache({"BOUND1": history}, also_store_db=False, period="5y", from_database=True)

    db_periods: list[str] = []
    real_get_db = service._get_many_from_database

    def _spy_db(symbols, period, *args, **kwargs):
        db_periods.append(period)
        return real_get_db(symbols, period, *args, **kwargs)

    service._get_many_from_database = _spy_db
    top_up = pd.DataFrame(
        {"Open": [10.0, 10.5], "High": [11.0, 11.5], "Low": [9.0, 9.5], "Close": [10.0, 10.5], "Adj Close": [10.0, 10.5], "Volume": [100, 120]},
        index=dates[-2:],
    )
    service.store_refreshed_batch({"BOUND1": top_up}, period="7d")
    # Exact boundary alignment means the 7d merge succeeds with zero 5y DB reread.
    assert db_periods == ["7d"]


def test_real_redis_atomic_uncertain_chunk_fallback_blocks_stale_overwrite(
    session_factory, monkeypatch
):
    import shutil
    import subprocess
    import tempfile
    import time
    import redis as redis_pkg
    import app.services.price_cache_service as module

    redis_server = shutil.which("redis-server")
    if redis_server is None:
        pytest.skip("redis-server binary is not installed")

    _pin_service_clock(monkeypatch, 2026, 7, 3, 10, 0)
    monkeypatch.setattr(module, "get_eastern_now", lambda: _utc(2026, 7, 3, 10, 0))
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="redis-") as sock_dir:
        sock = f"{sock_dir}/r.sock"
        server = subprocess.Popen(
            [redis_server, "--port", "0", "--unixsocket", sock, "--save", "", "--appendonly", "no"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            conn = redis_pkg.Redis(unix_socket_path=sock)
            for _ in range(50):
                try:
                    if conn.ping():
                        break
                except redis_pkg.ConnectionError:
                    time.sleep(0.1)

            # Wrap real Redis so pipeline.execute() fails once (marking ATOM1 uncertain),
            # and a concurrent writer updates fetch_meta AFTER fallback's GET but BEFORE Lua CAS.
            newer_meta = json.dumps({"fetch_timestamp": "2026-07-03T11:00:00+00:00", "market": "US"})

            class _RacyRealRedis:
                def __getattr__(self, name):
                    return getattr(conn, name)

                def pipeline(self):
                    class _FailPipe:
                        def setex(self, *a, **kw):
                            return self

                        def delete(self, *a, **kw):
                            return self

                        def execute(self):
                            raise RuntimeError("pipeline timeout")

                    return _FailPipe()

                def get(self, key):
                    val = conn.get(key)
                    if key == "price:ATOM1:fetch_meta":
                        # Concurrent writer publishes newer frame right after GET!
                        conn.set("price:ATOM1:recent", b"newer-frame")
                        conn.set("price:ATOM1:fetch_meta", newer_meta)
                    return val

            service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), _RacyRealRedis())
            df = pd.DataFrame(
                {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.0], "Adj Close": [10.0], "Volume": [10]},
                index=pd.DatetimeIndex(["2026-07-03"]),
            )
            written = service.store_batch_in_cache({"ATOM1": df}, also_store_db=False, market="US")
            assert written == 0
            assert conn.get("price:ATOM1:recent") == b"newer-frame"
            assert conn.get("price:ATOM1:fetch_meta") == newer_meta.encode()

            # Control 1: same pipeline failure, no competing write, fetch_meta initially absent -> succeeds.
            written_ok_nil = service.store_batch_in_cache({"ATOM_OK_NIL": df}, also_store_db=False, market="US")
            assert written_ok_nil == 1
            stored_nil = decode_frame(conn.get("price:ATOM_OK_NIL:recent"))
            assert stored_nil is not None and float(stored_nil.iloc[0]["Close"]) == pytest.approx(10.0)
            assert json.loads(conn.get("price:ATOM_OK_NIL:fetch_meta"))["fetch_timestamp"] == "2026-07-03T10:00:00+00:00"

            # Control 2: same pipeline failure, older existing fetch_meta + stale legacy key, no competing write -> succeeds.
            older_meta = json.dumps({"fetch_timestamp": "2026-07-03T09:00:00+00:00", "market": "US"})
            conn.set("price:ATOM_OK_OLD:fetch_meta", older_meta)
            conn.set("price:US:ATOM_OK_OLD:fetch_meta", older_meta)
            written_ok_old = service.store_batch_in_cache({"ATOM_OK_OLD": df}, also_store_db=False, market="US")
            assert written_ok_old == 1
            stored_old = decode_frame(conn.get("price:ATOM_OK_OLD:recent"))
            assert stored_old is not None and float(stored_old.iloc[0]["Close"]) == pytest.approx(10.0)
            assert json.loads(conn.get("price:ATOM_OK_OLD:fetch_meta"))["fetch_timestamp"] == "2026-07-03T10:00:00+00:00"
            assert conn.get("price:US:ATOM_OK_OLD:fetch_meta") is None
        finally:
            server.terminate()
            server.wait()


def test_store_batch_fallback_preserves_observed_absent_bundle_revision(session_factory, monkeypatch):
    from app.models.app_settings import AppSetting
    from app.services.daily_price_bundle_contract import daily_price_sync_state_key
    from app.services.price_cache_service import _BUNDLE_REVISION_ATTR

    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)

    class _CommitOnPipelineFailRedis(_DictRedis):
        def pipeline(self, *args, **kwargs):
            # First bundle commits R1 right when pipeline setup fails, after pre-read observed None.
            with session_factory() as db:
                db.add(
                    AppSetting(
                        key=daily_price_sync_state_key("US"),
                        value=json.dumps({"source_revision": "rev-1"}),
                    )
                )
                db.commit()
            raise RuntimeError("pipeline setup failed")

    redis = _CommitOnPipelineFailRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    df = pd.DataFrame(
        {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.0], "Adj Close": [10.0], "Volume": [10]},
        index=pd.DatetimeIndex(["2026-07-03"]),
    )

    written = service.store_batch_in_cache(
        {"FALL1": df},
        also_store_db=False,
        market="US",
        period="5y",
        from_database=True,
        bundle_revisions_by_market={"US": None},
    )
    assert written == 1
    stored_frame = decode_frame(redis.values["price:FALL1:recent"])
    assert stored_frame is not None
    assert _BUNDLE_REVISION_ATTR not in stored_frame.attrs
    meta = json.loads(redis.values["price:FALL1:fetch_meta"])
    assert "bundle_revision" not in meta


def test_db_warmup_overwriting_recent_cannot_inherit_fetch_meta_bundle_revision(
    session_factory, monkeypatch
):
    from app.models.app_settings import AppSetting
    from app.services.daily_price_bundle_contract import daily_price_sync_state_key

    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)
    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    hist_dates = dates[:-1]
    repaired_adj = [0.8 if i == 5 else 1.0 for i in range(len(hist_dates))]
    pre_repair_df = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 1.0, "Volume": 100},
        index=hist_dates,
    )
    repaired_df = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": repaired_adj, "Volume": 100},
        index=hist_dates,
    )

    with session_factory() as db:
        db.add(StockUniverse(symbol="WARM1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.add(
            AppSetting(
                key=daily_price_sync_state_key("US"),
                value=json.dumps({"source_revision": "rev-1"}),
            )
        )
        db.add_all(
            [
                StockPrice(
                    symbol="WARM1",
                    date=day.date(),
                    open=10.0,
                    high=11.0,
                    low=9.0,
                    close=10.0,
                    adj_close=adj,
                    volume=100,
                )
                for day, adj in zip(hist_dates, repaired_adj)
            ]
        )
        db.commit()

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    # 1. Full writer publishes repaired 5y frame + fetch_meta with rev-1.
    service.store_batch_in_cache(
        {"WARM1": repaired_df},
        also_store_db=False,
        market="US",
        period="5y",
        from_database=True,
    )
    assert json.loads(redis.values["price:WARM1:fetch_meta"])["bundle_revision"] == "rev-1"

    # 2. Slow DB-only warmup overwrites `recent` with pre-repair history (stamp_fetch_metadata=False),
    # leaving the full writer's `fetch_meta` (which still says rev-1) untouched.
    service._store_recent_in_redis(
        "WARM1",
        pre_repair_df,
        market="US",
        stamp_fetch_metadata=False,
        period="5y",
        from_database=True,
    )
    assert json.loads(redis.values["price:WARM1:fetch_meta"])["bundle_revision"] == "rev-1"
    assert float(decode_frame(redis.values["price:WARM1:recent"]).iloc[5]["Adj Close"]) == pytest.approx(1.0)

    # 3. Next 7d delta merge must reject the uncertified warmup frame and reread repaired 5y DB history.
    top_up = pd.DataFrame(
        {"Open": [10.0, 10.5], "High": [11.0, 11.5], "Low": [9.0, 9.5], "Close": [10.0, 10.5], "Adj Close": [1.0, 1.05], "Volume": [100, 120]},
        index=dates[-2:],
    )
    service.store_refreshed_batch({"WARM1": top_up}, period="7d")

    healed = decode_frame(redis.values["price:WARM1:recent"])
    assert healed is not None
    assert float(healed.iloc[5]["Adj Close"]) == pytest.approx(0.8)


def test_delta_merge_uses_min_start_for_suffix_splice_across_staggered_topups(
    session_factory, monkeypatch
):
    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)
    # Mon=2026-06-29, Tue=2026-06-30, Wed=2026-07-01, Thu=2026-07-02, Fri=2026-07-03.
    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    mon, tue, wed = pd.Timestamp("2026-06-29"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01")
    hist_dates = dates[:-1]  # Through Thu 2026-07-02

    with session_factory() as db:
        for sym in ("STAGA", "STAGB"):
            db.add(StockUniverse(symbol=sym, market="US", exchange="NASDAQ", is_active=True, status="active"))
            db.add_all(
                [
                    StockPrice(
                        symbol=sym,
                        date=day.date(),
                        open=10.0,
                        high=11.0,
                        low=9.0,
                        close=10.0,
                        adj_close=10.0,
                        volume=100,
                    )
                    for day in hist_dates
                ]
            )
        db.commit()

    full_hist = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 10.0, "Volume": 100},
        index=hist_dates,
    )
    # STAGB's cached frame lacks Tuesday (between STAGA's Monday start and STAGB's Wednesday start).
    stagb_cached = full_hist.drop(index=[tue])

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    service.store_batch_in_cache(
        {"STAGA": full_hist, "STAGB": stagb_cached},
        also_store_db=False,
        market="US",
        period="5y",
        from_database=True,
    )

    staga_top_up = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 10.0, "Volume": 100},
        index=dates[dates >= mon],  # Starts Monday
    )
    stagb_top_up = pd.DataFrame(
        {"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.0, "Adj Close": 10.0, "Volume": 100},
        index=dates[dates >= wed],  # Starts Wednesday
    )

    service.store_refreshed_batch({"STAGA": staga_top_up, "STAGB": stagb_top_up}, period="7d")

    stored_b = decode_frame(redis.values["price:STAGB:recent"])
    assert stored_b is not None
    assert tue in stored_b.index
    assert len(stored_b) == len(dates)


def test_get_many_reads_frame_and_legacy_fetch_meta_in_single_pipeline_without_double_download(
    session_factory, monkeypatch
):
    import app.services.price_cache_service as module

    _pin_service_clock(monkeypatch, 2026, 7, 3, 12, 0)
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    dates = pd.bdate_range("2025-01-02", "2026-07-03")
    partial_frame = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Adj Close": 100.0, "Volume": 100},
        index=dates,
    )
    closing_frame = pd.DataFrame(
        {"Open": 105.0, "High": 106.0, "Low": 104.0, "Close": 105.0, "Adj Close": 105.0, "Volume": 200},
        index=dates,
    )
    legacy_partial = json.dumps({"fetch_timestamp": "2026-07-03T04:00:00+00:00", "market": "HK"})
    canonical_closing = json.dumps({"fetch_timestamp": "2026-07-03T10:00:00+00:00", "market": "HK"})

    class _CountingPipeRedis(_DictRedis):
        def __init__(self, values):
            super().__init__(values)
            self.pipe_calls = 0
            self.recent_gets = 0

        def pipeline(self):
            parent = self
            parent.pipe_calls += 1

            class _P:
                def __init__(self):
                    self.keys: list[str] = []

                def get(self, key):
                    self.keys.append(key)
                    if key.endswith(":recent"):
                        parent.recent_gets += 1
                    return self

                def execute(self, raise_on_error=True):
                    return [parent.values.get(key) for key in self.keys]

            return _P()

    # 1. DB-warmed hit with no fetch_meta: must download the frame once in a single pipeline.
    warm_redis = _CountingPipeRedis({"price:0700.HK:recent": encode_frame(closing_frame)})
    warm_service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), warm_redis)
    warm_res = warm_service.get_many(["0700.HK"], period="2y", market="HK")
    assert warm_res["0700.HK"] is not None
    assert float(warm_res["0700.HK"].iloc[-1]["Close"]) == pytest.approx(105.0)
    assert warm_redis.pipe_calls == 1
    assert warm_redis.recent_gets == 1

    # 2. Cutover hit with only a legacy partial marker: rejected in the same single pipeline snapshot.
    cutover_redis = _CountingPipeRedis(
        {
            "price:0700.HK:recent": encode_frame(partial_frame),
            "price:HK:0700.HK:fetch_meta": legacy_partial,
        }
    )
    cutover_service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), cutover_redis)
    cutover_res = cutover_service.get_many(["0700.HK"], period="2y", market="HK", cache_only=True)
    assert cutover_res["0700.HK"] is None
    assert cutover_redis.pipe_calls == 1
    assert cutover_redis.recent_gets == 1

    # 3. Usable canonical closing marker takes precedence over leftover legacy partial marker.
    canonical_redis = _CountingPipeRedis(
        {
            "price:0700.HK:recent": encode_frame(closing_frame),
            "price:0700.HK:fetch_meta": canonical_closing,
            "price:HK:0700.HK:fetch_meta": legacy_partial,
        }
    )
    canonical_service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 12, 0)), canonical_redis)
    canonical_res = canonical_service.get_many(["0700.HK"], period="2y", market="HK")
    assert canonical_res["0700.HK"] is not None
    assert float(canonical_res["0700.HK"].iloc[-1]["Close"]) == pytest.approx(105.0)
    assert canonical_redis.pipe_calls == 1
    assert canonical_redis.recent_gets == 1


def test_store_batch_pipeline_failure_fallback_preserves_symbol_market_and_count(
    session_factory, monkeypatch
):
    import app.services.price_cache_service as pcs_module

    _pin_service_clock(monkeypatch, 2026, 7, 3, 4, 0)

    class _PipeFailRedis(_DictRedis):
        def pipeline(self, *args, **kwargs):
            raise RuntimeError("pipeline down")

    redis = _PipeFailRedis()
    # 04:00 UTC on 2026-07-03 is mid-session in HK (partial=True) and closed in US (partial=False).
    monkeypatch.setattr(pcs_module, "get_eastern_now", lambda: _utc(2026, 7, 3, 4, 0))
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 4, 0)), redis)
    df = pd.DataFrame(
        {"Open": [10.0], "High": [11.0], "Low": [9.0], "Close": [10.0], "Adj Close": [10.0], "Volume": [10]},
        index=pd.DatetimeIndex(["2026-07-03"]),
    )

    written = service.store_batch_in_cache(
        {"PROBE": df},
        also_store_db=False,
        market_by_symbol={"PROBE": "HK"},
    )

    assert written == 1
    meta = json.loads(redis.values["price:PROBE:fetch_meta"])
    assert meta["market"] == "HK"
    assert meta["needs_refresh_after_close"] is True


def test_volume_before_joins_a_two_year_read_into_the_five_year_read(session_factory):
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), _DictRedis())
    history = _bars(pd.Timestamp.today().normalize(), 1600)  # past the 5y window
    history["Volume"] = range(len(history))
    # A 5y read drops bars with a NaN or infinite price; so must the volume read.
    history.iloc[-900, history.columns.get_loc("Close")] = float("nan")
    history.iloc[-950, history.columns.get_loc("High")] = float("inf")
    _store_bars(session_factory, "AAPL", history)
    five_year = service._get_many_from_database(["AAPL"], "5y")["AAPL"][0]
    two_year = service._get_many_from_database(["AAPL"], "2y")["AAPL"][0]

    first_bar = two_year.index[0].date()
    older = service.get_volume_before({"AAPL": first_bar, "MSFT": first_bar}, period="5y")

    pd.testing.assert_series_equal(
        pd.concat([older["AAPL"], two_year["Volume"]]), five_year["Volume"]
    )
    assert "MSFT" not in older


# ── Redis-first fresh bulk read ────────────────────────────────────────
# Dates are relative to today and required_as_of_date pins the session, so
# these tests need no market calendar for a fixed date.


def _last_weekday() -> date:
    return (pd.Timestamp.today().normalize() - pd.offsets.BDay(1)).date()


def _session_bars(last_day: date, periods: int, *, close_base: float) -> pd.DataFrame:
    days = pd.bdate_range(end=pd.Timestamp(last_day), periods=periods)
    close = [close_base + index for index in range(len(days))]
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": close, "Volume": 1_000_000},
        index=pd.DatetimeIndex(days, name="Date"),
    )


def _warm_frame(frame: pd.DataFrame, *, coverage: int = 760) -> bytes:
    frame = frame.copy()
    frame.attrs[_COVERAGE] = coverage
    return encode_frame(frame)


def _redis_first_read(session_factory, monkeypatch, recent: bytes | None, *, since_days: int = 120):
    """AAPL with 300 database bars (closes 100..399); Redis may hold another frame."""
    import app.services.price_cache_service as price_cache_module

    monkeypatch.setattr(price_cache_module, "get_bulk_redis_client", lambda: None)
    last_day = _last_weekday()
    _store_bars(session_factory, "AAPL", _session_bars(last_day, 300, close_base=100.0))
    redis = _CountingRedis({"price:AAPL:recent": recent} if recent else {})
    service = _service(session_factory, _FrozenCalendar(datetime.now(timezone.utc)), redis)
    since = last_day - timedelta(days=since_days)
    frame = service.get_many_cached_only_fresh(
        ["AAPL"], period="2y", since=since, required_as_of_date=last_day
    )["AAPL"]
    return frame, since


def test_fresh_bulk_read_serves_a_matching_redis_frame_cut_at_since(session_factory, monkeypatch):
    warm = _session_bars(_last_weekday(), 300, close_base=900.0)

    frame, since = _redis_first_read(session_factory, monkeypatch, _warm_frame(warm))

    assert frame["Close"].iloc[-1] == 1199.0  # the Redis frame, not the database rows
    assert frame.index[0] == warm.index[warm.index.searchsorted(pd.Timestamp(since))]
    # The cut frame claims only the window it now covers.
    assert frame.attrs[_COVERAGE] == min(760, (date.today() - since).days)


def _gap(frame: pd.DataFrame, column: str, value: float) -> pd.DataFrame:
    frame = frame.copy()
    frame[column] = frame[column].astype(float)
    frame.iloc[-40, frame.columns.get_loc(column)] = value
    return frame


_FALLBACK_FRAMES = {
    "no_adj_close": lambda bars: _warm_frame(bars.drop(columns="Adj Close")),
    "short_coverage": lambda bars: _warm_frame(bars, coverage=30),
    "missing_session": lambda bars: _warm_frame(bars.iloc[:-1]),
    "nan_adj_close": lambda bars: _warm_frame(_gap(bars, "Adj Close", float("nan"))),
    "inf_adj_close": lambda bars: _warm_frame(_gap(bars, "Adj Close", float("inf"))),
    "nan_volume": lambda bars: _warm_frame(_gap(bars, "Volume", float("nan"))),
    "fractional_volume": lambda bars: _warm_frame(_gap(bars, "Volume", 1_000.5)),
    "short_frame": lambda bars: _warm_frame(bars.iloc[-150:]),
    "unsorted_index": lambda bars: _warm_frame(bars.iloc[::-1]),
}


@pytest.mark.parametrize("case", sorted(_FALLBACK_FRAMES))
def test_fresh_bulk_read_falls_back_to_the_database(session_factory, monkeypatch, case):
    warm = _session_bars(_last_weekday(), 300, close_base=900.0)

    frame, _ = _redis_first_read(session_factory, monkeypatch, _FALLBACK_FRAMES[case](warm))

    assert frame["Close"].iloc[-1] == 399.0


def test_fresh_bulk_read_skips_redis_for_a_window_longer_than_it_keeps(session_factory, monkeypatch):
    warm = _session_bars(_last_weekday(), 300, close_base=900.0)

    frame, _ = _redis_first_read(
        session_factory, monkeypatch, _warm_frame(warm, coverage=5000), since_days=800
    )

    assert frame["Close"].iloc[-1] == 399.0


def test_fresh_bulk_read_reads_database_metadata_after_the_rows(session_factory, monkeypatch):
    import app.services.price_cache_service as price_cache_module

    monkeypatch.setattr(price_cache_module, "get_bulk_redis_client", lambda: None)
    last_day = _last_weekday()
    _store_bars(session_factory, "AAPL", _session_bars(last_day, 300, close_base=100.0))
    events: list = []

    class _OrderedRedis(_DictRedis):
        def pipeline(self):
            inner = super().pipeline()
            execute = inner.execute

            def logged(raise_on_error=True):
                events.append(("redis", tuple(key for _, key, _ in inner.calls)))
                return execute(raise_on_error)

            inner.execute = logged
            return inner

    service = _service(session_factory, _FrozenCalendar(datetime.now(timezone.utc)), _OrderedRedis())
    read_database = service._get_many_from_database

    def logged_database(*args, **kwargs):
        events.append(("database",))
        return read_database(*args, **kwargs)

    service._get_many_from_database = logged_database

    service.get_many_cached_only_fresh(["AAPL"], period="2y", required_as_of_date=last_day)

    database_at = events.index(("database",))
    assert any(
        "price:AAPL:fetch_meta" in event[1] for event in events[database_at + 1:] if event[0] == "redis"
    )


def test_fresh_bulk_read_rejects_a_redis_frame_fetched_mid_session(session_factory):
    _store_hk_prices(session_factory, "0700.HK", date(2026, 7, 3))
    redis = _DictRedis({
        "price:0700.HK:recent": _warm_frame(_session_bars(date(2026, 7, 3), 300, close_base=900.0)),
        "price:0700.HK:fetch_meta": _meta(_utc(2026, 7, 3, 3, 0), legacy_flag=False),
    })
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 10, 0)), redis)

    assert service.get_many_cached_only_fresh(["0700.HK"], period="2y")["0700.HK"] is None


def test_required_session_check_reads_wall_dates_of_any_index():
    index = pd.DatetimeIndex(["2026-07-02 16:00", "2026-07-03 09:30"]).tz_localize("Asia/Hong_Kong")
    frame = pd.DataFrame({"Close": [1.0, 2.0]}, index=index)

    assert PriceCacheService._contains_required_as_of_date(frame, date(2026, 7, 3))
    assert not PriceCacheService._contains_required_as_of_date(frame, date(2026, 7, 4))


# ── Pipelined digest compare-and-set for delta-merged frames ────────────


@pytest.fixture
def real_redis():
    import shutil
    import socket
    import subprocess
    import time
    import redis as redis_pkg

    if shutil.which("redis-server") is None:
        pytest.skip("redis-server binary is not installed")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no"],
        stdout=subprocess.DEVNULL,
    )
    try:
        client = redis_pkg.Redis(port=port)
        for _ in range(50):
            try:
                client.ping()
                break
            except redis_pkg.ConnectionError:
                time.sleep(0.1)
        yield client
    finally:
        server.terminate()
        server.wait()


def _merged_frame(close_base: float) -> pd.DataFrame:
    days = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=300)
    close = [close_base + index for index in range(len(days))]
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Adj Close": close, "Volume": 1_000_000},
        index=pd.DatetimeIndex(days, name="Date"),
    )


def test_delta_cas_pipeline_matches_frames_by_content(session_factory, real_redis, monkeypatch):
    import app.services.price_cache_service as price_cache_module

    monkeypatch.setattr(price_cache_module, "_DELTA_CAS_CHUNK", 1)  # one pipeline per symbol
    monkeypatch.setattr(price_cache_module, "get_bulk_redis_client", lambda: real_redis)
    service = _service(session_factory, _FrozenCalendar(datetime.now(timezone.utc)), real_redis)
    # Frames as any earlier writer left them: plain values with no stored token.
    before = {symbol: encode_frame(_merged_frame(base)) for symbol, base in (("AAPL", 10.0), ("MSFT", 20.0), ("0700.HK", 30.0))}
    for symbol, raw in before.items():
        real_redis.set(f"price:{symbol}:recent", raw)
    real_redis.set("price:MSFT:recent", encode_frame(_merged_frame(99.0)))  # replaced meanwhile
    real_redis.delete("price:0700.HK:recent")  # invalidated meanwhile

    written, conflicted = service._write_delta_merged_frames(
        {symbol: _merged_frame(500.0) for symbol in before},
        expected_raw=before,
        expected_lineage={symbol: f"lineage-{symbol}" for symbol in before},
    )

    assert (written, sorted(conflicted)) == (1, ["0700.HK", "MSFT"])
    assert decode_frame(real_redis.get("price:AAPL:recent"))["Close"].iloc[-1] == 799.0
    assert json.loads(real_redis.get("price:AAPL:fetch_meta"))["delta_lineage"] == "lineage-AAPL"
    assert decode_frame(real_redis.get("price:MSFT:recent"))["Close"].iloc[-1] == 398.0
    assert real_redis.get("price:MSFT:fetch_meta") is None
    assert real_redis.get("price:0700.HK:recent") is None


def test_conditional_invalidation_sends_digests_and_spares_changed_keys(session_factory, real_redis):
    service = _service(session_factory, _FrozenCalendar(datetime.now(timezone.utc)), real_redis)
    for symbol, base in (("AAPL", 10.0), ("MSFT", 20.0)):
        real_redis.set(f"price:{symbol}:recent", encode_frame(_merged_frame(base)))
    snapshot = service.snapshot_symbol_keys(["AAPL", "MSFT"])
    real_redis.set("price:MSFT:recent", encode_frame(_merged_frame(99.0)))

    cleared = service.invalidate_symbols_if_unchanged(["AAPL", "MSFT"], snapshot)

    assert cleared == 1
    assert real_redis.get("price:AAPL:recent") is None
    assert real_redis.get("price:MSFT:recent") is not None


def test_stale_db_warm_cannot_clobber_concurrent_refresh_or_certify_partial_frame(
    session_factory, monkeypatch
):
    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)
    last_day = date(2026, 7, 3)
    partial_df = _session_bars(last_day, 260, close_base=100.0)
    partial_df.iloc[-1, partial_df.columns.get_loc("Close")] = 105.0
    partial_df.iloc[-1, partial_df.columns.get_loc("Adj Close")] = 105.0
    final_df = _session_bars(last_day, 260, close_base=100.0)
    final_df.iloc[-1, final_df.columns.get_loc("Close")] = 95.0
    final_df.iloc[-1, final_df.columns.get_loc("Adj Close")] = 95.0

    with session_factory() as db:
        db.add(StockUniverse(symbol="RACE1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.commit()

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    service._store_batch_in_database({"RACE1": partial_df})

    real_db_read = service._get_from_database

    def _interleaved_db_read(symbol, period):
        # Reader observes the partial DB frame, then a concurrent refresh commits
        # final rows + closing fetch_meta before the reader finishes warming Redis.
        result = real_db_read(symbol, period)
        service.store_batch_in_cache({"RACE1": final_df}, also_store_db=True, market="US", period="2y")
        return result

    monkeypatch.setattr(service, "_get_from_database", _interleaved_db_read)
    service.get_historical_data("RACE1", period="2y")

    # 1. Conditional DB warm spared the newer Redis frame from the concurrent refresh.
    assert float(decode_frame(redis.values["price:RACE1:recent"])["Close"].iloc[-1]) == 95.0
    fresh = service.get_many_cached_only_fresh(["RACE1"], period="2y", required_as_of_date=last_day)
    assert float(fresh["RACE1"]["Close"].iloc[-1]) == 95.0

    # 2. Even if an unguarded DB warm overwrites `recent` without updating `fetch_meta`,
    # frame_sha1 detects the mismatched pair and falls back to the final DB rows.
    service._store_recent_in_redis(
        "RACE1", partial_df, market="US", stamp_fetch_metadata=False, period="2y", from_database=True
    )
    assert float(decode_frame(redis.values["price:RACE1:recent"])["Close"].iloc[-1]) == 105.0
    healed = service.get_many_cached_only_fresh(["RACE1"], period="2y", required_as_of_date=last_day)
    assert float(healed["RACE1"]["Close"].iloc[-1]) == 95.0


def test_conditional_db_warm_lua_cas_spares_concurrent_refresh_on_real_redis(
    session_factory, real_redis, monkeypatch
):
    import app.services.price_cache_service as price_cache_module

    monkeypatch.setattr(price_cache_module, "get_bulk_redis_client", lambda: real_redis)
    service = _service(session_factory, _FrozenCalendar(datetime.now(timezone.utc)), real_redis)

    stale_aapl = _merged_frame(10.0)
    stale_msft = _merged_frame(20.0)
    final_msft = _merged_frame(99.0)

    # Pre-DB state: neither symbol was cached yet.
    expected = {"AAPL": (None, None), "MSFT": (None, None)}
    # Concurrent refresh publishes MSFT (frame + fetch_meta) before the DB warm runs.
    service.store_batch_in_cache({"MSFT": final_msft}, also_store_db=False, market="US", period="2y")

    written = service._warm_frames_if_unchanged(
        {"AAPL": stale_aapl, "MSFT": stale_msft},
        period="2y",
        expected_redis_state=expected,
    )

    assert written == 1
    assert decode_frame(real_redis.get("price:AAPL:recent"))["Close"].iloc[-1] == stale_aapl["Close"].iloc[-1]
    assert decode_frame(real_redis.get("price:MSFT:recent"))["Close"].iloc[-1] == final_msft["Close"].iloc[-1]
    assert "frame_sha1" in json.loads(real_redis.get("price:MSFT:fetch_meta"))


def test_get_historical_data_rechecks_post_read_intraday_marker_written_during_db_read(
    session_factory, monkeypatch
):
    _pin_service_clock(monkeypatch, 2026, 7, 2, 21, 0)
    last_day = date(2026, 7, 2)
    partial_df = _session_bars(last_day, 260, close_base=100.0)
    partial_df.iloc[-1, partial_df.columns.get_loc("Close")] = 105.0
    partial_df.iloc[-1, partial_df.columns.get_loc("Adj Close")] = 105.0
    final_df = _session_bars(last_day, 260, close_base=100.0)
    final_df.iloc[-1, final_df.columns.get_loc("Close")] = 95.0
    final_df.iloc[-1, final_df.columns.get_loc("Adj Close")] = 95.0

    with session_factory() as db:
        db.add(StockUniverse(symbol="POST1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.commit()

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 2, 21, 0)), redis)
    service._store_batch_in_database({"POST1": partial_df})

    real_db_read = service._get_from_database
    refreshed: list[str] = []

    def _interleaved_db_read(symbol, period):
        # Pre-read snapshot had no marker; an intraday marker lands during the DB read.
        redis.values["price:POST1:fetch_meta"] = _meta(_utc(2026, 7, 2, 15, 0), legacy_flag=True)
        return real_db_read(symbol, period)

    def _fake_incremental(symbol, period, cached_data, last_date, **kwargs):
        refreshed.append((symbol, kwargs.get("force_same_day_refresh")))
        return final_df

    monkeypatch.setattr(service, "_get_from_database", _interleaved_db_read)
    monkeypatch.setattr(service, "_fetch_incremental_and_merge", _fake_incremental)

    got = service.get_historical_data("POST1", period="2y")
    assert refreshed == [("POST1", True)]
    assert float(got["Close"].iloc[-1]) == 95.0


def test_db_warm_preserves_existing_frame_sha1_bound_provider_pair(session_factory, monkeypatch):
    _pin_service_clock(monkeypatch, 2026, 7, 3, 21, 0)
    last_day = date(2026, 7, 3)
    one_year_df = _session_bars(last_day, 260, close_base=100.0)
    two_year_df = _session_bars(last_day, 520, close_base=100.0)

    with session_factory() as db:
        db.add(StockUniverse(symbol="COV1", market="US", exchange="NASDAQ", is_active=True, status="active"))
        db.commit()

    redis = _DictRedis()
    service = _service(session_factory, _FrozenCalendar(_utc(2026, 7, 3, 21, 0)), redis)
    service._store_batch_in_database({"COV1": two_year_df})
    # Publish a valid 1y provider frame + bound fetch_meta.frame_sha1.
    service.store_batch_in_cache({"COV1": one_year_df}, also_store_db=False, market="US", period="1y")
    original_recent = redis.values["price:COV1:recent"]

    # A 2y read misses Redis on coverage and reads DB; DB warm must NOT replace
    # `recent` with unbound 2y bytes that would invalidate the 1y `frame_sha1`.
    got_2y = service.get_many(["COV1"], period="2y", cache_only=True)["COV1"]
    assert len(got_2y) == len(two_year_df)
    assert redis.values["price:COV1:recent"] == original_recent

    # A subsequent 1y read still hits Redis cleanly without falling back to DB.
    monkeypatch.setattr(
        service,
        "_resolve_bulk_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("expected Redis hit")),
    )
    got_1y = service.get_many(["COV1"], period="1y", cache_only=True)["COV1"]
    assert len(got_1y) == len(one_year_df)


# ── The partial-bar marker survives a cache Redis restart or eviction ──


class _BrokerRedis(_DictRedis):
    """The AOF broker Redis, which keeps its keys while redis-cache restarts."""

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def scan_iter(self, match=None, count=None):
        return iter(self.scan(0, match=match)[1])

    def pipeline(self):
        values = self.values

        class _Pipeline:
            def __init__(self):
                self.ops = []

            def setex(self, key, ttl, value):
                self.ops.append(lambda: values.__setitem__(key, value))

            def delete(self, key):
                self.ops.append(lambda: values.pop(key, None))

            def execute(self):
                return [op() for op in self.ops]

        return _Pipeline()


_MID_SESSION = _utc(2026, 7, 1, 18, 0)  # 14:00 ET on a Wednesday
_AFTER_CLOSE = _utc(2026, 7, 1, 21, 0)  # 17:00 ET, past the 16:30 settlement


def _session_with_broker(session_factory, monkeypatch):
    """A cache Redis and a broker Redis; the AAPL history ends the day before the session."""
    from app.services import redis_pool

    broker = _BrokerRedis()
    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: broker)
    frame = _bars(pd.Timestamp("2026-07-01"), 260)
    _store_bars(session_factory, "AAPL", frame.iloc[:-2])
    return _DictRedis(), frame


def _write_at(monkeypatch, session_factory, cache, moment, write, frame):
    import app.services.price_cache_service as module

    monkeypatch.setattr(module, "get_eastern_now", lambda: moment.astimezone(module.EASTERN))
    write(_service(session_factory, _FrozenCalendar(moment), cache), frame)


def _reader_at(monkeypatch, session_factory, cache, moment):
    import app.services.price_cache_service as module

    monkeypatch.setattr(module, "get_eastern_now", lambda: moment.astimezone(module.EASTERN))
    monkeypatch.setattr(module, "get_bulk_redis_client", lambda: None)
    return _service(session_factory, _FrozenCalendar(moment), cache)


def _provider_requests(monkeypatch) -> list[str]:
    import app.services.bulk_data_fetcher as bulk_module

    fetched: list[str] = []

    class _FakeFetcher:
        def fetch_prices_in_batches(self, symbols, **kwargs):
            fetched.extend(symbols)
            return {symbol: {"has_error": True, "error": "stub"} for symbol in symbols}

    monkeypatch.setattr(bulk_module, "BulkDataFetcher", _FakeFetcher)
    return fetched


@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_a_cache_restart_after_a_mid_session_fetch_still_reads_the_bar_as_partial(
    session_factory, monkeypatch, write
):
    cache, frame = _session_with_broker(session_factory, monkeypatch)
    _write_at(monkeypatch, session_factory, cache, _MID_SESSION, write, frame)
    assert "price:AAPL:fetch_meta" in cache.values
    cache.values.clear()  # redis-cache persists nothing

    reader = _reader_at(monkeypatch, session_factory, cache, _AFTER_CLOSE)
    fetched = _provider_requests(monkeypatch)

    assert reader.get_cached_only_fresh("AAPL", period="2y") is None
    assert reader.get_many_cached_only_fresh(["AAPL"], period="2y")["AAPL"] is None
    assert reader.get_stale_intraday_symbols() == ["AAPL"]
    reader.get_many(["AAPL"], period="2y")
    assert fetched == ["AAPL"]


@pytest.mark.parametrize("writer_cache", [_DictRedis, lambda: None], ids=["cache_up", "no_cache_client"])
@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_a_fetch_after_the_close_clears_the_partial_bar_marker(
    session_factory, monkeypatch, write, writer_cache
):
    # Otherwise every cache restart would mark each symbol ever fetched mid-session stale.
    _, frame = _session_with_broker(session_factory, monkeypatch)
    cache = writer_cache()
    _write_at(monkeypatch, session_factory, cache, _MID_SESSION, write, frame)
    _write_at(monkeypatch, session_factory, cache, _AFTER_CLOSE, write, frame)

    reader = _reader_at(
        monkeypatch, session_factory, _DictRedis(), _AFTER_CLOSE + timedelta(minutes=30)
    )

    assert reader.get_cached_only_fresh("AAPL", period="2y") is not None
    assert reader.get_stale_intraday_symbols() == []


def test_an_evicted_fetch_meta_still_marks_the_cached_frame_partial(session_factory, monkeypatch):
    # volatile-lru can evict the small fetch_meta key and keep the frame it describes.
    cache, frame = _session_with_broker(session_factory, monkeypatch)
    _write_at(monkeypatch, session_factory, cache, _MID_SESSION, _PRICE_WRITERS["batch"], frame)
    del cache.values["price:AAPL:fetch_meta"]
    assert "price:AAPL:recent" in cache.values

    reader = _reader_at(monkeypatch, session_factory, cache, _AFTER_CLOSE)
    fetched = _provider_requests(monkeypatch)

    assert reader.get_many_cached_only_fresh(["AAPL"], period="2y")["AAPL"] is None
    reader.get_many(["AAPL"], period="2y")
    assert fetched == ["AAPL"]


@pytest.mark.parametrize(
    "reader_cache",
    [lambda: None, lambda: _CountingRedis(fail_pipeline=True)],
    ids=["no_cache_client", "cache_pipeline_down"],
)
def test_a_cache_redis_that_is_down_still_reads_the_bar_as_partial(
    session_factory, monkeypatch, reader_cache
):
    cache, frame = _session_with_broker(session_factory, monkeypatch)
    _write_at(monkeypatch, session_factory, cache, _MID_SESSION, _PRICE_WRITERS["batch"], frame)

    reader = _reader_at(monkeypatch, session_factory, reader_cache(), _AFTER_CLOSE)
    fetched = _provider_requests(monkeypatch)

    assert reader.get_cached_only_fresh("AAPL", period="2y") is None
    reader.get_many(["AAPL"], period="2y")
    assert fetched == ["AAPL"]


@pytest.mark.parametrize("reader_cache", [lambda: None, _DictRedis], ids=["no_cache_client", "cache_back"])
@pytest.mark.parametrize("write", _PRICE_WRITERS.values(), ids=_PRICE_WRITERS.keys())
def test_a_mid_session_write_without_a_cache_client_still_marks_the_bar_partial(
    session_factory, monkeypatch, write, reader_cache
):
    # redis-cache down at the writer's init, broker up: the rows still reach PostgreSQL.
    _, frame = _session_with_broker(session_factory, monkeypatch)
    _write_at(monkeypatch, session_factory, None, _MID_SESSION, write, frame)

    reader = _reader_at(monkeypatch, session_factory, reader_cache(), _AFTER_CLOSE)
    fetched = _provider_requests(monkeypatch)

    assert reader.get_cached_only_fresh("AAPL", period="2y") is None
    assert reader.get_many_cached_only_fresh(["AAPL"], period="2y")["AAPL"] is None
    assert reader.get_stale_intraday_symbols() == ["AAPL"]
    reader.get_many(["AAPL"], period="2y")
    assert fetched == ["AAPL"]


def test_a_refresh_whose_history_reread_fails_still_marks_the_bar_partial(
    session_factory, monkeypatch
):
    # The 7d top-up is committed; only the cache rebuild from PostgreSQL fails.
    from sqlalchemy.exc import OperationalError

    cache, frame = _session_with_broker(session_factory, monkeypatch)

    def refresh_with_failed_reread(service, frame):
        def fail(*args, **kwargs):
            raise OperationalError("SELECT", {}, Exception("statement timeout"))

        service._get_many_from_database = fail
        service.store_refreshed_batch({"AAPL": frame}, period="7d")

    _write_at(monkeypatch, session_factory, cache, _MID_SESSION, refresh_with_failed_reread, frame)
    assert "price:AAPL:fetch_meta" not in cache.values

    reader = _reader_at(monkeypatch, session_factory, cache, _AFTER_CLOSE)

    assert reader.get_cached_only_fresh("AAPL", period="2y") is None
    assert reader.get_stale_intraday_symbols() == ["AAPL"]


def test_a_cache_restart_after_a_completed_warmup_keeps_same_day_breadth_ready(
    session_factory, monkeypatch
):
    # The record says the session's prices reached PostgreSQL, not what the cache holds.
    from types import SimpleNamespace

    from app.services import redis_pool
    from app.services.daily_breadth_runner import _validate_same_day_cache_only_breadth

    cache, broker = _DictRedis(), _BrokerRedis()
    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: broker)
    service = _service(session_factory, _FrozenCalendar(_AFTER_CLOSE), cache)
    service.save_warmup_metadata("completed", 10, 10, market="US")
    cache.values.clear()  # redis-cache persists nothing
    coverage = SimpleNamespace(
        cache_miss_stocks=0, error_stocks=0, total_stocks_scanned=10, skipped_stocks=0
    )

    assert _validate_same_day_cache_only_breadth(service, coverage, market="US") is None

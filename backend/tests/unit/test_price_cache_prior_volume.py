"""PriceCacheService.get_volume_before serves repeat reads from Redis."""
from __future__ import annotations

import hashlib
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockPrice
from app.services.price_cache_service import PriceCacheService

TODAY = date.today()
START = TODAY - timedelta(days=1825)  # a 5y read's first day
BOUND = TODAY - timedelta(days=725)


def _day(offset: int) -> date:
    return BOUND + timedelta(days=offset)


class _Redis:
    """Dict-backed Redis with pipelines and the prior-volume compare-and-set."""

    def __init__(self):
        self.values: dict[str, bytes] = {}

    def get(self, key):
        return self.values.get(key)

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def set(self, key, value):
        self.setex(key, None, value)

    def setex(self, key, ttl, value):
        self.values[key] = value.encode() if isinstance(value, str) else value

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)

    def pipeline(self, transaction=True):
        return _Pipeline(self)

    def register_script(self, script):
        if script != PriceCacheService._LUA_SET_PRIOR_VOLUME_IF_UNCHANGED:
            return lambda keys, args: 0

        def compare_and_set(keys, args):
            ttl, pairs = args[0], args[1:]
            for key, expected, value in zip(keys, pairs[::2], pairs[1::2]):
                current = self.values.get(key)
                if (current is None and expected == "") or (
                    current is not None and hashlib.sha1(current).hexdigest() == expected
                ):
                    self.setex(key, ttl, value)

        return compare_and_set


class _Pipeline:
    def __init__(self, redis):
        self._redis = redis
        self._ops = []

    def get(self, key):
        self._ops.append(("get", key, None))
        return self

    def setex(self, key, ttl, value):
        self._ops.append(("set", key, value))
        return self

    def set(self, key, value):
        return self.setex(key, None, value)

    def delete(self, key):
        self._ops.append(("delete", key, None))
        return self

    def execute(self, raise_on_error=True):
        results = []
        for op, key, value in self._ops:
            if op == "set":
                self._redis.setex(key, None, value)
                results.append(True)
            elif op == "delete":
                self._redis.delete(key)
                results.append(1)
            else:
                results.append(self._redis.get(key))
        return results


@pytest.fixture(autouse=True)
def broker(monkeypatch):
    """The persistent coordination Redis; redis-cache restarts never reach it."""
    from app.services import redis_pool

    broker = _Redis()
    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: broker)
    return broker


@pytest.fixture
def database():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    statements = []
    event.listen(
        engine,
        "before_cursor_execute",
        lambda conn, cursor, statement, *args: statements.append(statement),
    )
    return sessionmaker(bind=engine, autocommit=False, autoflush=False), engine, statements


def _store(factory, symbol, bars):
    """``bars``: (day, volume) pairs, or (day, volume, close) to store a non-finite price."""
    db = factory()
    for day, volume, *close in bars:
        close = close[0] if close else 10.0
        db.add(StockPrice(
            symbol=symbol, date=day, open=10.0, high=10.0, low=10.0, close=close,
            adj_close=10.0, volume=volume,
        ))
    db.commit()
    db.close()


def _volume(days, values, dtype):
    return pd.Series(
        np.array(values, dtype=dtype),
        index=pd.DatetimeIndex(days, name="Date"),
        name="Volume",
    )


def _reads(statements, read):
    """Run ``read``; return its result and the stock_prices queries it made."""
    before = len(statements)
    result = read()
    return result, sum("stock_prices" in s for s in statements[before:])


def test_a_repeat_read_comes_from_redis_and_matches_the_database(database):
    factory, _, statements = database
    _store(factory, "AAPL", [
        (START - timedelta(days=1), 1),     # before the 5y window
        (_day(-3), 10),
        (_day(-2), 20, float("nan")),       # a 5y read drops non-finite prices
        (_day(-1), 30),
        (_day(0), None),                    # on the bound, so not returned
    ])
    _store(factory, "NULLS", [(_day(-2), 10), (_day(-1), None)])
    _store(factory, "LATE", [(_day(-1), 5), (_day(40), 7)])
    bounds = {"AAPL": BOUND, "NULLS": BOUND, "LATE": _day(41), "NONE": BOUND}
    expected = {
        "AAPL": _volume([_day(-3), _day(-1)], [10, 30], "int64"),
        "NULLS": _volume([_day(-2), _day(-1)], [10.0, np.nan], "float64"),
        "LATE": _volume([_day(-1), _day(40)], [5, 7], "int64"),
    }
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)

    for expected_queries in (1, 0):
        result, queries = _reads(statements, lambda: service.get_volume_before(bounds))
        assert queries == expected_queries
        assert result.keys() == expected.keys()
        for symbol, series in expected.items():
            pd.testing.assert_series_equal(result[symbol], series)


def test_each_symbol_is_cut_at_its_own_bound(database):
    factory, _, statements = database
    _store(factory, "AAPL", [(_day(-2), 10), (_day(-1), 20), (_day(1), 40)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    service.get_volume_before({"AAPL": _day(-1)})

    # Later bounds within the cached read come from Redis.
    result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": _day(2)}))

    assert queries == 0
    pd.testing.assert_series_equal(
        result["AAPL"], _volume([_day(-2), _day(-1), _day(1)], [10, 20, 40], "int64")
    )
    result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": _day(-1)}))
    assert queries == 0
    pd.testing.assert_series_equal(result["AAPL"], _volume([_day(-2)], [10], "int64"))


def test_a_bound_past_the_cached_read_goes_back_to_the_database(database):
    factory, _, statements = database
    _store(factory, "AAPL", [(_day(-1), 10), (_day(30), 20)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    service.get_volume_before({"AAPL": BOUND})

    result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": _day(31)}))

    assert queries == 1
    pd.testing.assert_series_equal(
        result["AAPL"], _volume([_day(-1), _day(30)], [10, 20], "int64")
    )


def _frame(days, volume):
    return pd.DataFrame(
        {"Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10.0, "Adj Close": 10.0, "Volume": volume},
        index=pd.DatetimeIndex(days),
    )


def _backfill_with_store_batch(service, factory):
    service.store_batch_in_cache({"AAPL": _frame([_day(-5)], 99)}, also_store_db=True)


def _backfill_with_store(service, factory):
    service.store_in_cache("AAPL", _frame([_day(-5)], 99))


def _backfill_then(invalidate):
    def write(service, factory):
        _store(factory, "AAPL", [(_day(-5), 99)])
        invalidate(service)

    return write


@pytest.mark.parametrize(
    "write",
    [
        _backfill_with_store_batch,
        _backfill_with_store,
        _backfill_then(lambda service: service.invalidate_cache("AAPL")),
        _backfill_then(lambda service: service.invalidate_symbols(["AAPL"])),
    ],
    ids=[
        "store_batch_in_cache",
        "store_in_cache",
        "invalidate_cache",
        "invalidate_symbols",
    ],
)
def test_a_write_to_the_rows_retires_the_cached_read(database, write):
    factory, _, statements = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    service.get_volume_before({"AAPL": BOUND})

    write(service, factory)

    # The next read goes back to the database, and its write-back serves the one after.
    for expected_queries in (1, 0):
        result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": BOUND}))
        assert queries == expected_queries
        pd.testing.assert_series_equal(
            result["AAPL"], _volume([_day(-5), _day(-1)], [99, 10], "int64")
        )


@pytest.mark.parametrize(
    "write",
    [
        _backfill_with_store_batch,
        _backfill_with_store,
        _backfill_then(lambda service: service.invalidate_symbols(["AAPL"])),
    ],
    ids=["store_batch_in_cache", "store_in_cache", "invalidate_symbols"],
)
def test_a_writer_without_the_cache_still_retires_the_cached_read(database, write):
    factory, _, _ = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    reader = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    reader.get_volume_before({"AAPL": BOUND})

    write(PriceCacheService(redis_client=None, session_factory=factory), factory)

    pd.testing.assert_series_equal(
        reader.get_volume_before({"AAPL": BOUND})["AAPL"],
        _volume([_day(-5), _day(-1)], [99, 10], "int64"),
    )


@pytest.mark.parametrize(
    "invalidate",
    [lambda service: service.invalidate_cache("aapl"), lambda service: service.invalidate_symbols([" aapl "])],
    ids=["invalidate_cache", "invalidate_symbols"],
)
def test_invalidating_another_spelling_retires_the_canonical_entry(database, invalidate):
    factory, _, _ = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    service.get_volume_before({"AAPL": BOUND})
    _store(factory, "AAPL", [(_day(-5), 99)])

    invalidate(service)

    pd.testing.assert_series_equal(
        service.get_volume_before({"AAPL": BOUND})["AAPL"],
        _volume([_day(-5), _day(-1)], [99, 10], "int64"),
    )


@pytest.mark.parametrize("snapshot_fails", [True, False], ids=["snapshot_failed", "snapshot_taken"])
def test_a_bundle_import_retires_the_cached_read(database, tmp_path, snapshot_fails):
    from app.services.daily_price_bundle_service import DailyPriceBundleService

    factory, _, _ = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    service.get_volume_before({"AAPL": BOUND})

    class _SnapshotFails:
        def snapshot_symbol_keys(self, *args, **kwargs):
            raise RuntimeError("redis temporarily unreachable")

        def __getattr__(self, name):
            return getattr(service, name)

    bundles = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(json.dumps({
        "schema_version": bundles.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
        "market": "US",
        "generated_at": f"{_day(0).isoformat()}T22:00:00Z",
        "as_of_date": _day(-1).isoformat(),
        "bar_period": bundles.DAILY_PRICE_BAR_PERIOD,
        "source_revision": "daily_prices_us:test",
        "symbol_count": 1,
        "rows": [{
            "symbol": "AAPL",
            "prices": [
                {"date": day.isoformat(), "open": 10.0, "high": 10.0, "low": 10.0,
                 "close": 10.0, "adj_close": 10.0, "volume": volume}
                for day, volume in ((_day(-5), 99), (_day(-1), 10))
            ],
        }],
    }), encoding="utf-8")

    with factory() as db:
        bundles.import_daily_price_bundle(
            db, input_path=bundle_path, price_cache=_SnapshotFails() if snapshot_fails else service
        )

    pd.testing.assert_series_equal(
        service.get_volume_before({"AAPL": BOUND})["AAPL"],
        _volume([_day(-5), _day(-1)], [99, 10], "int64"),
    )


def _retire_during_the_database_read(engine, service, symbol):
    """A writer retires ``symbol`` after the read-through saw Redis, before it writes back."""
    fired = []

    def retire(conn, cursor, statement, *args):
        if "stock_prices" in statement and not fired:
            fired.append(True)
            service.invalidate_symbols([symbol])

    event.listen(engine, "before_cursor_execute", retire)
    return fired


def test_a_retire_during_a_read_through_wins(database):
    factory, engine, statements = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    redis = _Redis()
    service = PriceCacheService(redis_client=redis, session_factory=factory)
    fired = _retire_during_the_database_read(engine, service, "AAPL")

    service.get_volume_before({"AAPL": BOUND})

    assert fired
    _, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": BOUND}))
    assert queries == 1


def _write_after_the_database_read(factory, cache, lose_retire):
    """A session factory whose first database read sees AAPL's old rows. Right after
    it, a writer backfills a bar and retires the entry, then ``lose_retire`` drops
    whatever the retire left in redis-cache, all before the reader writes back."""
    writes = []

    def session():
        db = factory()
        close = db.close

        def close_then_write():
            close()
            if not writes:
                writes.append(True)
                _store(factory, "AAPL", [(_day(-5), 99)])
                PriceCacheService(redis_client=cache, session_factory=factory).retire_prior_volume(
                    ["AAPL"]
                )
                lose_retire(cache)

        db.close = close_then_write
        return db

    return session, writes


@pytest.mark.parametrize(
    "lose_retire",
    [
        lambda cache: cache.values.clear(),
        lambda cache: cache.values.pop("price:AAPL:prior_volume", None),
    ],
    ids=["cache_restart", "retire_evicted"],
)
def test_a_late_write_back_is_not_served_after_its_retire_is_lost(database, lose_retire):
    factory, _, _ = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    cache = _Redis()
    session, writes = _write_after_the_database_read(factory, cache, lose_retire)
    reader = PriceCacheService(redis_client=cache, session_factory=session)

    # This read started before the write, so it may return the old rows once.
    reader.get_volume_before({"AAPL": BOUND})

    assert writes
    pd.testing.assert_series_equal(
        reader.get_volume_before({"AAPL": BOUND})["AAPL"],
        _volume([_day(-5), _day(-1)], [99, 10], "int64"),
    )


def test_a_cache_restart_refills_from_the_database(database):
    factory, _, statements = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    cache = _Redis()
    service = PriceCacheService(redis_client=cache, session_factory=factory)
    service.get_volume_before({"AAPL": BOUND})

    cache.values.clear()

    for expected_queries in (1, 0):
        result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": BOUND}))
        assert queries == expected_queries
        pd.testing.assert_series_equal(result["AAPL"], _volume([_day(-1)], [10], "int64"))


def test_without_the_coordination_redis_every_read_goes_to_the_database(database, monkeypatch):
    # Retires live there, so a cached entry cannot be checked against them.
    from app.services import redis_pool

    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: None)
    factory, _, statements = database
    _store(factory, "AAPL", [(_day(-1), 10)])
    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)

    for _ in range(2):
        result, queries = _reads(statements, lambda: service.get_volume_before({"AAPL": BOUND}))
        assert queries == 1
        pd.testing.assert_series_equal(result["AAPL"], _volume([_day(-1)], [10], "int64"))


def test_a_large_read_uses_bounded_redis_calls(database):
    factory, _, statements = database
    symbols = [f"S{index:04d}" for index in range(1201)]
    _store(factory, "S0000", [(_day(-1), 10)])
    _store(factory, "S1200", [(_day(-2), 20)])

    class _Bounded(_Redis):
        def pipeline(self, transaction=True):
            pipeline = _Pipeline(self)
            execute = pipeline.execute

            def bounded_execute(raise_on_error=True):
                assert len(pipeline._ops) <= 500
                return execute(raise_on_error)

            pipeline.execute = bounded_execute
            return pipeline

        def register_script(self, script):
            compare_and_set = super().register_script(script)

            def bounded(keys, args):
                assert len(keys) <= 200
                return compare_and_set(keys, args)

            return bounded

    service = PriceCacheService(redis_client=_Bounded(), session_factory=factory)
    bounds = dict.fromkeys(symbols, BOUND)
    expected = {
        "S0000": _volume([_day(-1)], [10], "int64"),
        "S1200": _volume([_day(-2)], [20], "int64"),
    }

    for expected_queries in (5, 0):  # 250 symbols per database query
        result, queries = _reads(statements, lambda: service.get_volume_before(bounds))
        assert queries == expected_queries
        assert result.keys() == expected.keys()
        for symbol, series in expected.items():
            pd.testing.assert_series_equal(result[symbol], series)

    service.invalidate_symbols(symbols)
    _, queries = _reads(statements, lambda: service.get_volume_before(bounds))
    assert queries == 5


def test_a_redis_read_failure_falls_back_to_the_database(database):
    factory, _, _ = database
    _store(factory, "AAPL", [(_day(-1), 10)])

    class _Down(_Redis):
        def pipeline(self, transaction=True):
            raise ConnectionError("redis down")

    service = PriceCacheService(redis_client=_Down(), session_factory=factory)

    result = service.get_volume_before({"AAPL": BOUND})

    pd.testing.assert_series_equal(result["AAPL"], _volume([_day(-1)], [10], "int64"))


def test_a_warm_scan_attaches_the_prior_volume_a_cold_one_does(database):
    from app.scanners.base_screener import StockData
    from app.scanners.data_preparation import DataPreparationLayer

    factory, _, statements = database
    window_start = pd.Timestamp(TODAY - timedelta(days=730))
    stored = pd.bdate_range(window_start - pd.Timedelta(days=90), window_start + pd.Timedelta(days=150))
    volumes = [None if index % 17 == 5 else index for index in range(len(stored))]
    first_bars = {
        "MATURE": stored[stored >= window_start][0],
        "EARLY": stored[stored < window_start][-5],  # a provider frame a week early
        "TZ": stored[stored >= window_start][0].tz_localize("America/New_York"),
        "LATE": stored[stored >= window_start][60],  # stored gap bars before its first bar
        "YOUNG": stored[stored >= window_start][80],  # listed on its first bar
    }
    for symbol, first_bar in first_bars.items():
        since = first_bar.tz_localize(None) if symbol == "YOUNG" else stored[0]
        _store(factory, symbol, [
            (day.date(), volume) for day, volume in zip(stored, volumes) if day >= since
        ])

    def scan(service):
        layer = DataPreparationLayer.__new__(DataPreparationLayer)
        layer.price_cache = service
        items = [
            StockData(
                symbol=symbol,
                price_data=pd.DataFrame(
                    {"Volume": 1.0}, index=pd.date_range(first_bar, periods=30, freq="B")
                ),
                benchmark_data=pd.DataFrame(),
            )
            for symbol, first_bar in first_bars.items()
        ]
        assert layer._attach_prior_volume(items, "2y") is None
        return {item.symbol: item.prior_volume for item in items}

    def expected(symbol):
        first_bar = first_bars[symbol].tz_localize(None)
        bars = [(day, v) for day, v in zip(stored, volumes) if day < first_bar]
        if symbol == "YOUNG" or not bars:
            return None
        series = _volume(
            [day for day, _ in bars], [np.nan if v is None else v for _, v in bars], "float64"
        )
        return series.tz_localize(first_bars[symbol].tz) if first_bars[symbol].tz else series

    service = PriceCacheService(redis_client=_Redis(), session_factory=factory)
    cold, cold_queries = _reads(statements, lambda: scan(service))
    warm, warm_queries = _reads(statements, lambda: scan(service))
    uncached = scan(PriceCacheService(redis_client=None, session_factory=factory))

    assert (cold_queries, warm_queries) == (2, 0)
    for symbol in first_bars:
        for result in (cold, warm, uncached):
            if expected(symbol) is None:
                assert result[symbol] is None
            else:
                pd.testing.assert_series_equal(result[symbol], expected(symbol))


def test_prior_volume_compare_and_set_against_real_redis(database):
    # Runs the Lua on a real Redis. CI has none, so it skips there.
    import redis as redis_lib

    client = redis_lib.Redis(port=6379, db=15, socket_connect_timeout=1, socket_timeout=1)
    try:
        client.ping()
    except (redis_lib.exceptions.ConnectionError, redis_lib.exceptions.TimeoutError):
        pytest.skip("no local Redis")
    factory, engine, statements = database
    _store(factory, "W4APRIOR", [(_day(-1), 10)])
    service = PriceCacheService(redis_client=client, session_factory=factory)
    key = service._redis_prior_volume_key("W4APRIOR")
    client.delete(key)
    try:
        service.get_volume_before({"W4APRIOR": BOUND})
        _, queries = _reads(statements, lambda: service.get_volume_before({"W4APRIOR": BOUND}))
        assert queries == 0

        service.invalidate_symbols(["W4APRIOR"])
        fired = _retire_during_the_database_read(engine, service, "W4APRIOR")
        service.get_volume_before({"W4APRIOR": BOUND})
        assert fired
        _, queries = _reads(statements, lambda: service.get_volume_before({"W4APRIOR": BOUND}))
        assert queries == 1
    finally:
        client.delete(key)

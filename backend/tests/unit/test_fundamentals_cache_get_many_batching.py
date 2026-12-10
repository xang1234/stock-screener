"""FundamentalsCacheService.get_many reads a batch with a fixed number of queries."""
from __future__ import annotations

from datetime import date, datetime, timezone
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.services.cache.redis_codec import decode_dict, encode_dict
from app.services.fundamentals_cache_service import FundamentalsCacheService
from app.services.fx_service import FXQuote

RATES = {"USD": 1.0, "HKD": 0.128}


class _Redis:
    """Redis whose reads all miss; records direct and pipelined writes."""

    def __init__(self):
        self.direct_writes = []
        self.pipelined_writes = []
        self.pipeline_executes = 0

    def get(self, key):
        return None

    def setex(self, key, ttl, value):
        self.direct_writes.append(key)

    def pipeline(self):
        return _Pipeline(self)


class _Pipeline:
    def __init__(self, redis):
        self._redis = redis
        self._writes = []
        self._gets = 0

    def get(self, key):
        self._gets += 1
        return self

    def setex(self, key, ttl, value):
        self._writes.append((key, ttl, value))
        return self

    def execute(self, raise_on_error=True):
        self._redis.pipeline_executes += 1
        self._redis.pipelined_writes.extend(self._writes)
        return [None] * self._gets + [True] * len(self._writes)


def _fx():
    fx = MagicMock()
    fx.get_usd_rate.side_effect = lambda currency: FXQuote(
        from_currency=currency,
        to_currency="USD",
        rate=RATES[currency],
        as_of_date=date(2026, 12, 1),
        source="test",
    )
    return fx


def _symbols(count):
    # The last symbol has no universe row, the second-to-last trades in HKD.
    return [f"S{index:03d}" for index in range(count)]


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
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = factory()
    now = datetime.now(timezone.utc)
    for index, symbol in enumerate(_symbols(50)):
        db.add(StockFundamental(
            symbol=symbol,
            market_cap=1_000_000,
            shares_outstanding=1_000,
            avg_volume=500,
            sector="Technology",
            updated_at=now,
        ))
        if index < 49:
            db.add(StockUniverse(
                symbol=symbol,
                market="US",
                exchange="XNAS",
                currency="HKD" if index == 48 else "USD",
                is_active=True,
                status="active",
            ))
    db.commit()
    db.close()
    statements.clear()
    return factory, statements


@pytest.mark.parametrize("redis_client", [_Redis(), None], ids=["redis", "no-redis"])
@pytest.mark.parametrize("count", [10, 50])
def test_a_database_backed_batch_reads_with_a_fixed_number_of_queries(
    database, redis_client, count
):
    factory, statements = database
    service = FundamentalsCacheService(
        redis_client=redis_client, session_factory=factory, fx_service=_fx()
    )
    symbols = _symbols(50)[-count:]

    result = service.get_many(symbols, market_by_symbol=dict.fromkeys(symbols, "US"))

    assert all(result[symbol] is not None for symbol in symbols)
    # One query for the fundamentals rows, one for their universe rows.
    assert len(statements) == 2


def test_database_hits_resolve_currency_from_each_universe_row(database):
    factory, _ = database
    service = FundamentalsCacheService(
        redis_client=_Redis(), session_factory=factory, fx_service=_fx()
    )
    symbols = _symbols(50)

    result = service.get_many(symbols, market_by_symbol=dict.fromkeys(symbols, "US"))

    assert result["S000"]["market_cap_usd"] == 1_000_000
    assert result["S000"]["adv_usd"] == 500_000
    assert result["S048"]["market_cap_usd"] == 128_000
    assert result["S048"]["fx_metadata"]["from_currency"] == "HKD"
    assert result["S049"]["market_cap_usd"] is None
    assert result["S049"]["fx_metadata"]["source"] == "missing_currency"
    assert result["S049"]["fx_metadata"]["market"] == "US"


def test_payloads_stating_market_and_currency_need_no_universe_query(database):
    factory, statements = database
    stale_shape = encode_dict({"currency": "USD", "market_cap": 1_000_000})  # no eps_rating

    class _StaleRedis(_Redis):
        def pipeline(self):
            pipeline = _Pipeline(self)
            pipeline.execute = lambda raise_on_error=True: (
                [stale_shape] * pipeline._gets if pipeline._gets else [True] * len(pipeline._writes)
            )
            return pipeline

    service = FundamentalsCacheService(
        redis_client=_StaleRedis(), session_factory=factory, fx_service=_fx()
    )
    symbols = _symbols(49)  # all have universe rows

    result = service.get_many(symbols, market_by_symbol=dict.fromkeys(symbols, "US"))

    assert all(result[symbol]["sector"] == "Technology" for symbol in symbols)
    assert len(statements) == 1  # the fundamentals rows only


def test_a_large_batch_warms_redis_in_bounded_pipelines():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    db = factory()
    symbols = [f"L{index:04d}" for index in range(1201)]
    now = datetime.now(timezone.utc)
    for symbol in symbols:
        db.add(StockFundamental(symbol=symbol, market_cap=1, shares_outstanding=1, avg_volume=1, updated_at=now))
        db.add(StockUniverse(symbol=symbol, market="US", exchange="XNAS", currency="USD", is_active=True, status="active"))
    db.commit()
    db.close()

    class _CountingRedis(_Redis):
        def pipeline(self):
            pipeline = _Pipeline(self)
            execute = pipeline.execute

            def bounded_execute(raise_on_error=True):
                assert len(pipeline._writes) <= 500
                return execute(raise_on_error)

            pipeline.execute = bounded_execute
            return pipeline

    redis = _CountingRedis()
    service = FundamentalsCacheService(redis_client=redis, session_factory=factory, fx_service=_fx())

    result = service.get_many(symbols, market_by_symbol=dict.fromkeys(symbols, "US"))

    assert all(result[symbol] is not None for symbol in symbols)
    assert {key for key, _, _ in redis.pipelined_writes} == {
        f"fundamentals:US:{symbol}" for symbol in symbols
    }


def test_database_hits_warm_redis_in_one_pipeline(database):
    factory, _ = database
    redis = _Redis()
    service = FundamentalsCacheService(
        redis_client=redis, session_factory=factory, fx_service=_fx()
    )
    symbols = _symbols(50)

    result = service.get_many(symbols, market_by_symbol=dict.fromkeys(symbols, "US"))

    assert redis.direct_writes == []
    # One pipeline reads the batch, one writes it back.
    assert redis.pipeline_executes == 2
    written = {key: (ttl, decode_dict(value)) for key, ttl, value in redis.pipelined_writes}
    assert written == {
        f"fundamentals:US:{symbol}": (FundamentalsCacheService.CACHE_TTL_SECONDS, result[symbol])
        for symbol in symbols
    }

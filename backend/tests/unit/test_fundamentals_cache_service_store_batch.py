"""Write ordering and batched persistence for FundamentalsCacheService."""
from __future__ import annotations

from datetime import date
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import MagicMock

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.domain.providers.data_plan import DATASET_FUNDAMENTALS, provider_data_plan_registry
from app.models.stock import StockFundamental
from app.models.stock_universe import StockUniverse
from app.services.data_source_service import DataSourceService
from app.services.fundamentals_cache_service import FundamentalsCacheService
from app.services.fx_service import FXQuote
from app.services.provider_adapters.fundamentals_plan_executor import resolve_fundamentals_plan_for_symbol

# A dict cannot bind to a Float column, so the database rejects this row.
MALFORMED = {"pe_ratio": {"not": "a number"}}


class _FakeRedis:
    def __init__(self, events=None):
        self.data = {}
        self.events = events

    def setex(self, key, _ttl, value):
        self.data[key] = value

    def incr(self, _key):
        pass

    def expire(self, _key, _ttl):
        pass

    def pipeline(self):
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, redis):
        self._redis = redis
        self._ops = []

    def setex(self, *args):
        self._ops.append(args)

    def execute(self):
        if self._redis.events is not None:
            self._redis.events.append("redis_exec")
        for args in self._ops:
            self._redis.setex(*args)
        return [True] * len(self._ops)


def _service():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    fx = MagicMock()
    fx.get_usd_rate.return_value = FXQuote(
        from_currency="USD", to_currency="USD", rate=1.0, as_of_date=date(2026, 12, 4), source="identity"
    )
    redis = _FakeRedis()
    service = FundamentalsCacheService(redis_client=redis, session_factory=factory, fx_service=fx)
    return service, factory, redis, engine


def _stored_symbols(factory):
    db = factory()
    try:
        return sorted(symbol for (symbol,) in db.query(StockFundamental.symbol))
    finally:
        db.close()


def _cached_symbols(service, redis, symbols):
    return sorted(s for s in symbols if service._redis_data_key(s, "US") in redis.data)


def test_store_does_not_cache_a_payload_the_database_rejected():
    service, factory, redis, _ = _service()

    assert service.store("AAPL", dict(MALFORMED), market="US") is False

    assert _stored_symbols(factory) == []
    assert redis.data == {}


def test_on_demand_fetch_does_not_cache_a_payload_the_database_rejected(monkeypatch):
    import app.wiring.bootstrap as bootstrap

    monkeypatch.setattr(
        bootstrap,
        "get_data_source_service",
        lambda: SimpleNamespace(
            get_fundamentals=lambda symbol, market=None: {**MALFORMED, "data_source": "yfinance"}
        ),
    )
    service, factory, redis, _ = _service()

    service.get_fundamentals("AAPL", force_refresh=True, market="US")

    assert _stored_symbols(factory) == []
    assert redis.data == {}


def _fetch_on_demand(monkeypatch, service, factory, symbol, market, answering):
    """Fetch and save with only the ``answering`` providers returning data.

    Returns the fetched payload and the ``data_source`` saved with the row,
    which is removed again.
    """
    import app.wiring.bootstrap as bootstrap

    def replies(provider, payload):
        return MagicMock(side_effect=lambda *_args, **_kwargs: dict(payload) if provider in answering else {})

    source = DataSourceService(
        finviz_service=MagicMock(get_fundamentals=replies("finviz", {"market_cap": 1_000})),
        yfinance_service=MagicMock(get_fundamentals=replies("yfinance", {"dividend_yield": 2.0})),
        cn_market_data_service=MagicMock(
            core_fundamentals=replies("akshare", {"market_cap": 1_000}),
            statement_fundamentals=replies("baostock", {"revenue_current": 10_000}),
        ),
        krx_fundamentals_service=MagicMock(core_fundamentals=replies("krx", {"market_cap": 1_000})),
        opendart_fundamentals_service=MagicMock(
            get_statement_fundamentals=replies("opendart", {"revenue_current": 10_000})
        ),
        eps_rating_service=MagicMock(),
        rate_limiter=MagicMock(),
    )
    monkeypatch.setattr(bootstrap, "get_data_source_service", lambda: source)
    fetched = service.get_fundamentals(symbol, force_refresh=True, market=market)
    db = factory()
    try:
        saved = db.query(StockFundamental.data_source).filter_by(symbol=symbol).scalar()
        db.query(StockFundamental).delete()
        db.commit()
        return fetched, saved
    finally:
        db.close()


def test_every_on_demand_source_label_fits_its_column(monkeypatch):
    # PostgreSQL rejects the whole row over a label that is too long; SQLite
    # stores it, so compare with the declared length.
    limit = StockFundamental.__table__.c.data_source.type.length
    listings = [("TEST", market) for market in provider_data_plan_registry.supported_markets(DATASET_FUNDAMENTALS)]
    listings.append(("920118.BJ", "CN"))  # Beijing has its own plan.

    service, factory, _, _ = _service()
    saved = {}
    for symbol, market in listings:
        providers = resolve_fundamentals_plan_for_symbol(symbol, market).providers
        for size in range(1, len(providers) + 1):
            for answering in combinations(providers, size):
                _, saved[symbol, market, answering] = _fetch_on_demand(
                    monkeypatch, service, factory, symbol, market, answering
                )

    assert None not in saved.values()
    assert {case: label for case, label in saved.items() if len(label) > limit} == {}


def test_on_demand_save_names_a_single_provider_and_calls_a_merge_hybrid(monkeypatch):
    service, factory, _, _ = _service()

    def fetch(*answering):
        fetched, saved = _fetch_on_demand(monkeypatch, service, factory, "600519.SS", "CN", answering)
        return fetched["data_source"], saved

    assert fetch("yfinance") == ("yfinance", "yfinance")
    assert fetch("akshare", "baostock", "yfinance") == ("akshare+yfinance+cn_statement", "hybrid")


def test_store_batch_commits_once_per_chunk_and_caches_after_commit():
    service, factory, redis, engine = _service()
    symbols = ["AAPL", "MSFT", "NVDA"]
    db = factory()
    db.add_all(
        StockUniverse(symbol=s, name=s, market="US", currency="USD", sector=None) for s in symbols
    )
    db.commit()
    db.close()
    commits, selects, events = [], [], []
    redis.events = events

    def record_select(_conn, _cursor, statement, *_rest):
        if statement.lstrip().upper().startswith("SELECT"):
            selects.append(statement)

    def record_commit(_conn):
        commits.append(1)
        events.append("commit")

    event.listen(engine, "commit", record_commit)
    event.listen(engine, "before_cursor_execute", record_select)

    persisted = service.store_batch(
        {s: {"pe_ratio": 20.0, "sector": "Technology"} for s in symbols},
        market_by_symbol={s: "US" for s in symbols},
        skip_ownership=True,
        batch_size=2,
    )

    # Two chunks: one commit each, and one query apiece for existing
    # fundamentals and universe rows, not one per symbol.
    assert (len(commits), len(selects)) == (2, 4)
    assert events == ["commit", "redis_exec", "commit", "redis_exec"]
    assert persisted == symbols
    assert _stored_symbols(factory) == symbols
    assert _cached_symbols(service, redis, symbols) == symbols
    db = factory()
    try:
        assert {u.sector for u in db.query(StockUniverse)} == {"Technology"}
    finally:
        db.close()


def test_store_batch_caches_the_rest_when_one_payload_cannot_be_encoded():
    service, factory, redis, _ = _service()
    items = {
        "AAPL": {"pe_ratio": 20.0},
        # Not a column, so the database ignores it, but Redis cannot encode a set.
        "ODD": {"pe_ratio": 25.0, "tags": {"growth"}},
        "MSFT": {"pe_ratio": 30.0},
    }

    persisted = service.store_batch(items, market_by_symbol={s: "US" for s in items}, skip_ownership=True)

    assert persisted == ["AAPL", "ODD", "MSFT"]
    assert _cached_symbols(service, redis, list(items)) == ["AAPL", "MSFT"]


def test_store_batch_isolates_a_row_the_database_rejects():
    service, factory, redis, _ = _service()
    items = {
        "AAPL": {"pe_ratio": 20.0},
        "BAD": dict(MALFORMED),
        "MSFT": {"pe_ratio": 30.0},
    }

    persisted = service.store_batch(items, market_by_symbol={s: "US" for s in items}, skip_ownership=True)

    assert persisted == ["AAPL", "MSFT"]
    assert _stored_symbols(factory) == ["AAPL", "MSFT"]
    assert _cached_symbols(service, redis, list(items)) == ["AAPL", "MSFT"]


def test_store_batch_retries_per_symbol_when_preload_select_fails():
    service, factory, redis, engine = _service()
    items = {
        "AAPL": {"pe_ratio": 20.0},
        "MSFT": {"pe_ratio": 30.0},
    }
    failed_once = False

    def fail_first_select(_conn, _cursor, statement, *_rest):
        nonlocal failed_once
        if not failed_once and statement.lstrip().upper().startswith("SELECT"):
            failed_once = True
            raise RuntimeError("transient read error")

    event.listen(engine, "before_cursor_execute", fail_first_select)
    try:
        persisted = service.store_batch(
            items, market_by_symbol={s: "US" for s in items}, skip_ownership=True
        )
    finally:
        event.remove(engine, "before_cursor_execute", fail_first_select)

    assert failed_once is True
    assert persisted == ["AAPL", "MSFT"]
    assert _stored_symbols(factory) == ["AAPL", "MSFT"]
    assert _cached_symbols(service, redis, list(items)) == ["AAPL", "MSFT"]


def test_store_batch_updates_ownership_when_enabled_and_isolates_prepare_error(monkeypatch):
    import app.services.fundamentals_cache_service as module

    service, factory, redis, _ = _service()
    ownership_calls = []
    monkeypatch.setattr(
        module.InstitutionalOwnershipService,
        "bulk_update",
        lambda _self, rows, **_kw: ownership_calls.append([r["symbol"] for r in rows]) or len(rows),
    )
    original_prepare = service._prepare_for_storage

    def fail_bad_prepare(symbol, *args, **kwargs):
        if symbol == "BADPREP":
            raise ValueError("bad prepare payload")
        return original_prepare(symbol, *args, **kwargs)

    monkeypatch.setattr(service, "_prepare_for_storage", fail_bad_prepare)

    items = {
        "AAPL": {"pe_ratio": 20.0, "institutional_ownership": 60.0},
        "BADPREP": {"pe_ratio": 10.0},
        "MSFT": {"pe_ratio": 30.0, "institutional_ownership": 70.0},
    }
    persisted = service.store_batch(
        items, market_by_symbol={s: "US" for s in items}, skip_ownership=False
    )

    assert persisted == ["AAPL", "MSFT"]
    assert ownership_calls == [["AAPL", "MSFT"]]
    assert _stored_symbols(factory) == ["AAPL", "MSFT"]
    assert _cached_symbols(service, redis, list(items)) == ["AAPL", "MSFT"]

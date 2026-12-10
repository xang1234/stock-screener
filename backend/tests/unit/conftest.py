import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
# Register every ORM module tests may touch so Base.metadata.create_all
# builds a complete in-memory schema. Adding a new model-touching test
# that uses ``universe_session`` below generally requires another import
# here if the model isn't already loaded transitively.
import app.models.stock  # noqa: F401
import app.models.stock_universe  # noqa: F401

from app.scanners.base_screener import StockData
from app.scanners.data_preparation import DataPreparationLayer


@pytest.fixture(autouse=True)
def stub_celery_task_dispatch(monkeypatch, request):
    """Prevent unit tests from opening real Celery broker connections."""
    if request.node.get_closest_marker("allow_real_celery_dispatch"):
        yield
        return

    from celery.app.task import Task

    def apply_async_stub(self, args=None, kwargs=None, task_id=None, **_options):
        resolved_task_id = task_id or f"unit-test-{self.name or 'celery-task'}-{uuid4().hex}"
        return SimpleNamespace(
            id=resolved_task_id,
            task_id=resolved_task_id,
            state="PENDING",
            status="PENDING",
        )

    apply_async_stub._stockscreener_unit_stub = True
    monkeypatch.setattr(Task, "apply_async", apply_async_stub)
    yield


@pytest.fixture
def canonical_market_rs_runtime(runtime_services_context):
    """Give the process-scoped orchestrator a Market RS reader that rates every symbol."""
    from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
    from app.domain.scanning.ports import MarketRsResolution

    class _CanonicalReader:
        def get(self, *, market, symbols, as_of_date, formula_version=None, run_id=None):
            return MarketRsResolution.canonical(
                market=market,
                as_of_date=as_of_date,
                formula_version=BALANCED_RS_FORMULA_VERSION,
                run_id=1,
                universe_size=5000,
                ratings_by_symbol={
                    symbol: {
                        "rs_rating": 85,
                        "rs_rating_1m": 80,
                        "rs_rating_3m": 82,
                        "rs_rating_12m": 90,
                    }
                    for symbol in symbols
                },
            )

    runtime_services_context.scan_orchestrator()._market_rs_reader = _CanonicalReader()
    return runtime_services_context


@pytest.fixture
def universe_session():
    """In-memory SQLite session with the full ORM metadata loaded.

    Shared across Asia-universe tests (seeder, membership routing,
    resolver integration) that all need a fresh StockUniverse +
    StockUniverseIndexMembership schema per test. Function-scoped so
    each test starts clean.
    """
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    sess = sessionmaker(bind=engine)()
    try:
        yield sess
    finally:
        sess.close()
        engine.dispose()


def _make_price_df(days: int, start_price: float, end_price: float) -> pd.DataFrame:
    dates = pd.date_range(end=pd.Timestamp.today(), periods=days, freq="B")
    close = np.linspace(start_price, end_price, days)
    open_ = close * 0.995
    high = close * 1.01
    low = close * 0.99
    volume = np.linspace(1_500_000, 2_000_000, days).astype(int)

    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


def _make_stub_stock_data(symbol: str) -> StockData:
    price_data = _make_price_df(days=300, start_price=100.0, end_price=200.0)
    benchmark_data = _make_price_df(days=300, start_price=100.0, end_price=130.0)

    fundamentals = {
        "market_cap": 50_000_000_000,
        "avg_volume": 1_800_000,
        "institutional_ownership": 65.0,
        "debt_to_equity": 0.2,
        "sector": "Technology",
        "industry": "Software",
        "eps_growth_qq": 35.0,
        "sales_growth_qq": 20.0,
        "eps_growth_yy": 25.0,
        "sales_growth_yy": 18.0,
        "recent_quarter_date": "2025-12-31",
        "previous_quarter_date": "2025-09-30",
        "first_trade_date": (datetime.now() - timedelta(days=365)).timestamp(),
        "ipo_date": (datetime.now() - timedelta(days=365)).date(),
    }

    quarterly_growth = {
        "eps_growth_qq": fundamentals["eps_growth_qq"],
        "sales_growth_qq": fundamentals["sales_growth_qq"],
        "eps_growth_yy": fundamentals["eps_growth_yy"],
        "sales_growth_yy": fundamentals["sales_growth_yy"],
        "recent_quarter_date": fundamentals["recent_quarter_date"],
        "previous_quarter_date": fundamentals["previous_quarter_date"],
    }

    return StockData(
        symbol=symbol,
        price_data=price_data,
        benchmark_data=benchmark_data,
        fundamentals=fundamentals,
        quarterly_growth=quarterly_growth,
        earnings_history=None,
        fetch_errors={},
    )


@pytest.fixture(autouse=True)
def _stub_external_data(monkeypatch):
    """
    Stub external data sources for unit tests to avoid network/Redis access.
    """

    def _prepare_data_stub(self, symbol, requirements, *, allow_partial=True):
        return _make_stub_stock_data(symbol)

    def _prepare_data_bulk_stub(
        self,
        symbols,
        requirements,
        *,
        allow_partial=True,
        batch_only_prices=False,
        batch_only_fundamentals=False,
    ):
        return {symbol: _make_stub_stock_data(symbol) for symbol in symbols}

    monkeypatch.setattr(DataPreparationLayer, "prepare_data", _prepare_data_stub, raising=True)
    monkeypatch.setattr(DataPreparationLayer, "prepare_data_bulk", _prepare_data_bulk_stub, raising=True)

    # Avoid Redis connection attempts in unit tests
    from app.services import redis_pool

    monkeypatch.setattr(redis_pool, "get_redis_pool", lambda: None, raising=True)
    monkeypatch.setattr(redis_pool, "get_redis_client", lambda: None, raising=True)
    monkeypatch.setattr(redis_pool, "get_bulk_redis_pool", lambda: None, raising=True)
    monkeypatch.setattr(redis_pool, "get_bulk_redis_client", lambda: None, raising=True)
    monkeypatch.setattr(redis_pool, "get_coordination_redis_client", lambda: None, raising=True)
    redis_pool._pool = None
    redis_pool._bulk_pool = None
    redis_pool._coordination_pool = None

    yield


@pytest.fixture(autouse=True)
def _no_calendar_outage_carries_over():
    """The calendar outage set is process-global; one test's outage must not mute the next."""
    from app.services.cache import price_cache_freshness

    price_cache_freshness._CALENDAR_OUTAGES.clear()
    yield
    price_cache_freshness._CALENDAR_OUTAGES.clear()

from __future__ import annotations

from unittest.mock import MagicMock

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


def test_constructor_preserves_injected_finviz_limiter(
    monkeypatch,
):
    import app.services.hybrid_fundamentals_service as module

    injected_limiter = object()
    finviz_service = MagicMock()
    finviz_service._rate_limiter = injected_limiter
    fake_price_cache = MagicMock()

    service = module.HybridFundamentalsService(
        price_cache=fake_price_cache,
        finviz_service=finviz_service,
    )

    assert service.price_cache is fake_price_cache
    assert service._finviz_rate_limiter is injected_limiter
    assert service.bulk_fetcher._rate_limiter is injected_limiter


def test_store_all_caches_uses_injected_session_factory(monkeypatch):
    import app.services.hybrid_fundamentals_service as module

    ownership_service = MagicMock()
    ownership_service.bulk_update.return_value = 2
    ownership_ctor = MagicMock(return_value=ownership_service)
    monkeypatch.setattr(module, "InstitutionalOwnershipService", ownership_ctor)
    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()

    service = module.HybridFundamentalsService(
        price_cache=MagicMock(),
        finviz_service=finviz_service,
    )
    fundamentals_cache = MagicMock()
    fundamentals_cache.store_batch.return_value = ["AAPL"]
    fake_db = MagicMock()
    session_factory = MagicMock(return_value=fake_db)

    stats = service.store_all_caches(
        {
            "AAPL": {"symbol": "AAPL", "market_cap": 1_000},
            "BAD": {"has_error": True},
        },
        fundamentals_cache,
        session_factory=session_factory,
    )

    fundamentals_cache.store_batch.assert_called_once_with(
        {"AAPL": {"symbol": "AAPL", "market_cap": 1_000}},
        data_source="hybrid",
        market_by_symbol={},
        skip_ownership=True,
    )
    session_factory.assert_called_once_with()
    ownership_ctor.assert_called_once_with(fake_db)
    ownership_service.bulk_update.assert_called_once()
    fake_db.close.assert_called_once_with()
    assert stats["fundamentals_stored"] == 1
    assert stats["ownership_updated"] == 2
    assert stats["failed"] == 1


def test_store_all_caches_counts_false_store_as_failed(monkeypatch):
    import app.services.hybrid_fundamentals_service as module

    ownership_service = MagicMock()
    ownership_service.bulk_update.return_value = 0
    monkeypatch.setattr(module, "InstitutionalOwnershipService", MagicMock(return_value=ownership_service))
    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()

    service = module.HybridFundamentalsService(
        price_cache=MagicMock(),
        finviz_service=finviz_service,
    )
    fundamentals_cache = MagicMock()
    fundamentals_cache.store_batch.return_value = []
    fake_db = MagicMock()

    stats = service.store_all_caches(
        {
            "0700.HK": {"symbol": "0700.HK", "market_cap": 1_000},
        },
        fundamentals_cache,
        session_factory=lambda: fake_db,
        market_by_symbol={"0700.HK": "HK"},
    )

    fundamentals_cache.store_batch.assert_called_once_with(
        {"0700.HK": {"symbol": "0700.HK", "market_cap": 1_000}},
        data_source="hybrid",
        market_by_symbol={"0700.HK": "HK"},
        skip_ownership=True,
    )
    assert stats["fundamentals_stored"] == 0
    assert stats["persisted_symbols"] == 0
    assert stats["failed_persistence_symbols"] == 1
    assert stats["failed"] == 1


def test_store_all_caches_bulk_updates_only_persisted_symbols(monkeypatch):
    import app.services.hybrid_fundamentals_service as module

    ownership_service = MagicMock()
    ownership_service.bulk_update.return_value = 1
    ownership_ctor = MagicMock(return_value=ownership_service)
    monkeypatch.setattr(module, "InstitutionalOwnershipService", ownership_ctor)
    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()

    service = module.HybridFundamentalsService(
        price_cache=MagicMock(),
        finviz_service=finviz_service,
    )
    fundamentals_cache = MagicMock()
    fundamentals_cache.store_batch.return_value = ["AAPL"]
    fake_db = MagicMock()

    stats = service.store_all_caches(
        {
            "AAPL": {"symbol": "AAPL", "market_cap": 1_000},
            "MSFT": {"symbol": "MSFT", "market_cap": 2_000},
        },
        fundamentals_cache,
        session_factory=lambda: fake_db,
    )

    ownership_service.bulk_update.assert_called_once_with(
        [{"symbol": "AAPL", "market_cap": 1_000}],
        data_source="hybrid",
    )
    assert stats["ownership_updated"] == 1
    assert stats["persisted_symbols"] == 1
    assert stats["failed_persistence_symbols"] == 1


def test_store_all_caches_records_ownership_once_per_symbol(monkeypatch):
    import app.services.hybrid_fundamentals_service as module
    from app.database import Base
    from app.services.fundamentals_cache_service import FundamentalsCacheService

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    commits = []
    event.listen(engine, "commit", lambda _conn: commits.append(1))
    ownership_writes = []
    monkeypatch.setattr(
        module.InstitutionalOwnershipService,
        "update_ownership",
        lambda _self, symbol, **_kwargs: ownership_writes.append(symbol) or False,
    )
    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()
    service = module.HybridFundamentalsService(price_cache=MagicMock(), finviz_service=finviz_service)
    cache = FundamentalsCacheService(redis_client=MagicMock(), session_factory=factory, fx_service=MagicMock())
    symbols = ["AAPL", "MSFT", "NVDA"]

    stats = service.store_all_caches(
        {s: {"institutional_ownership": 50.0} for s in symbols},
        cache,
        session_factory=factory,
        market_by_symbol={s: "US" for s in symbols},
    )

    assert stats["persisted_symbols"] == 3
    assert sorted(ownership_writes) == symbols
    # One chunk commit; the ownership spy writes no rows, so its commit is a no-op.
    assert len(commits) == 1


def test_circuit_open_preserves_stored_fundamentals_and_skips_later_phases():
    from datetime import date
    import app.services.hybrid_fundamentals_service as module
    from app.database import Base
    from app.models.stock import StockFundamental
    from app.services.fundamentals_cache_service import FundamentalsCacheService
    from app.services.fx_service import FXQuote

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    fx = MagicMock()
    fx.get_usd_rate.return_value = FXQuote(
        from_currency="USD", to_currency="USD", rate=1.0, as_of_date=date(2026, 12, 4), source="identity"
    )
    cache = FundamentalsCacheService(redis_client=MagicMock(), session_factory=factory, fx_service=fx)
    assert cache.store("AAPL", {"pe_ratio": 25.0, "sector": "Technology"}, market="US") is True

    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()
    price_cache = MagicMock()
    service = module.HybridFundamentalsService(price_cache=price_cache, finviz_service=finviz_service)
    service.bulk_fetcher = MagicMock()
    service.bulk_fetcher.fetch_batch_fundamentals.return_value = {
        "AAPL": {
            "has_error": True,
            "error": "Circuit open for yfinance:us",
            "error_kind": "circuit_open",
        }
    }

    batch_results = service.fetch_fundamentals_batch(
        ["AAPL"],
        include_technicals=True,
        include_finviz=True,
        market_by_symbol={"AAPL": "US"},
    )
    stats = service.store_all_caches(
        batch_results,
        cache,
        session_factory=factory,
        market_by_symbol={"AAPL": "US"},
    )

    assert batch_results["AAPL"]["has_error"] is True
    assert batch_results["AAPL"]["error_kind"] == "circuit_open"
    price_cache.get_many_cached_only.assert_not_called()
    finviz_service.get_finviz_only_fields.assert_not_called()
    assert stats["persisted_symbols"] == 0
    assert stats["failed"] == 1
    assert stats["provider_error_counts"] == {"circuit_open": 1}

    db = factory()
    try:
        stored = db.query(StockFundamental).filter_by(symbol="AAPL").one()
        assert stored.pe_ratio == 25.0
        assert stored.sector == "Technology"
    finally:
        db.close()


def test_single_symbol_fetch_propagates_circuit_open_and_skips_later_phases():
    import app.services.hybrid_fundamentals_service as module

    finviz_service = MagicMock()
    finviz_service._rate_limiter = MagicMock()
    price_cache = MagicMock()
    service = module.HybridFundamentalsService(price_cache=price_cache, finviz_service=finviz_service)
    service.bulk_fetcher = MagicMock()
    service.bulk_fetcher.fetch_batch_fundamentals.return_value = {
        "AAPL": {
            "has_error": True,
            "error": "Circuit open for yfinance:us",
            "error_kind": "circuit_open",
        }
    }

    result = service.fetch_fundamentals("AAPL", include_technicals=True, include_finviz=True)

    assert result["has_error"] is True
    assert result["error_kind"] == "circuit_open"
    price_cache.get_historical_data.assert_not_called()
    finviz_service.get_finviz_only_fields.assert_not_called()

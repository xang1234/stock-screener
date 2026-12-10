"""The fundamentals batch endpoint seeds the client cache as fresh, so it
must return only what a single-symbol lookup would serve without a fetch."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

from app.api.v1 import stocks as stocks_module
from app.schemas.stock import FundamentalsBatchRequest
from app.services import fundamentals_cache_service as cache_service_module
from app.services.fundamentals_cache_service import FundamentalsCacheService

COMPLETE = {key: 1 for key in FundamentalsCacheService.REQUIRED_SCAN_KEYS}


def _service(monkeypatch, *, redis_client, cached=None, db_rows=None):
    svc = FundamentalsCacheService(redis_client=MagicMock(), session_factory=MagicMock())
    svc._redis_client = redis_client
    if cached is not None:
        monkeypatch.setattr(svc, "get_many", lambda symbols: dict(cached))
    if db_rows is not None:
        monkeypatch.setattr(svc, "_get_many_from_database", lambda symbols: dict(db_rows))
    monkeypatch.setattr(svc, "_ensure_field_availability_metadata", lambda *a, **k: False)
    monkeypatch.setattr(stocks_module, "get_fundamentals_cache", lambda: svc)
    return svc


def _batch(symbols):
    return stocks_module.get_stock_fundamentals_batch(FundamentalsBatchRequest(symbols=symbols))


def test_batch_leaves_out_payloads_that_need_on_demand_enrichment(monkeypatch):
    monkeypatch.setattr(
        cache_service_module.settings, "provider_snapshot_on_demand_fallback_enabled", True
    )
    _service(
        monkeypatch,
        redis_client=MagicMock(),
        cached={"AAPL": dict(COMPLETE), "MSFT": {**COMPLETE, "eps_growth_qq": None}},
    )

    result = _batch(["AAPL", "MSFT"])

    assert list(result["data"]) == ["AAPL"]
    assert result["missing"] == ["MSFT"]


def test_batch_without_redis_leaves_out_stale_database_rows(monkeypatch):
    now = datetime.now(UTC).replace(tzinfo=None)
    _service(
        monkeypatch,
        redis_client=None,
        db_rows={
            "AAPL": (dict(COMPLETE), now - timedelta(days=1)),
            "MSFT": (dict(COMPLETE), now - timedelta(days=8)),
        },
    )

    result = _batch(["AAPL", "MSFT"])

    assert list(result["data"]) == ["AAPL"]
    assert result["missing"] == ["MSFT"]

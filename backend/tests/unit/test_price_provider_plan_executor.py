from __future__ import annotations

from contextlib import nullcontext
from datetime import date

import pandas as pd
import pytest

from app.domain.providers.data_plan import (
    DATASET_PRICES,
    PROVIDER_YFINANCE,
    ProviderDataPlan,
    ProviderPlanStep,
)
from app.services.bulk_data_fetcher import BulkDataFetcher
from app.services.provider_adapters.price_plan_executor import PriceProviderPlanExecutor


def _price_df(day: date, close: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [close],
            "High": [close],
            "Low": [close],
            "Close": [close],
            "Adj Close": [close],
            "Volume": [1000],
        },
        index=pd.to_datetime([day]),
    )


def _report(progress_callback, symbols) -> None:
    if progress_callback is not None:
        progress_callback(len(symbols))


class _FakeFetcher:
    def __init__(self) -> None:
        self.yfinance_calls = []
        self.krx_calls = []
        self.cn_calls = []

    @staticmethod
    def _build_error_result(symbol: str, error: str) -> dict:
        return {
            "symbol": symbol,
            "price_data": None,
            "info": None,
            "fundamentals": None,
            "has_error": True,
            "error": error,
        }

    def _fetch_yfinance_prices_in_batches(
        self,
        symbols,
        *,
        period,
        start_batch_size=None,
        market=None,
        progress_callback=None,
    ):
        _report(progress_callback, symbols)
        self.yfinance_calls.append(
            {
                "symbols": list(symbols),
                "period": period,
                "start_batch_size": start_batch_size,
                "market": market,
            }
        )
        return {
            symbol: {
                "symbol": symbol,
                "price_data": _price_df(date(2026, 5, 29), 100.0),
                "info": None,
                "fundamentals": None,
                "has_error": False,
                "error": None,
            }
            for symbol in symbols
        }

    def _fetch_kr_price_batch(self, symbols, *, period, progress_callback=None):
        _report(progress_callback, symbols)
        self.krx_calls.append({"symbols": list(symbols), "period": period})
        return {
            symbol: self._build_error_result(symbol, "KRX returned empty price data")
            for symbol in symbols
        }

    def _fetch_cn_price_batch(self, symbols, *, period, progress_callback=None):
        _report(progress_callback, symbols)
        self.cn_calls.append({"symbols": list(symbols), "period": period})
        return {
            symbol: self._build_error_result(
                symbol,
                "CN providers returned empty price data",
            )
            for symbol in symbols
        }


def test_executor_routes_yfinance_step_and_attaches_plan_metadata() -> None:
    fetcher = _FakeFetcher()
    plan = ProviderDataPlan(
        market="KR",
        dataset=DATASET_PRICES,
        steps=(ProviderPlanStep(PROVIDER_YFINANCE, batch_size=37),),
        version="test-plan",
    )
    executor = PriceProviderPlanExecutor(
        fetcher,
        plan_resolver=lambda market, mic=None: plan,
    )

    results = executor.fetch(["005930.KS"], period="7d", market="KR")

    assert fetcher.krx_calls == []
    assert fetcher.yfinance_calls == [
        {
            "symbols": ["005930.KS"],
            "period": "7d",
            "start_batch_size": 37,
            "market": "KR",
        }
    ]
    assert results["005930.KS"]["provider_data_plan"] == plan.provenance_metadata()


def test_executor_uses_security_master_mic_override_for_cn_bjse_fallback() -> None:
    fetcher = _FakeFetcher()
    executor = PriceProviderPlanExecutor(fetcher)

    results = executor.fetch(["920118.BJ"], period="7d", market="CN")

    assert fetcher.cn_calls == [{"symbols": ["920118.BJ"], "period": "7d"}]
    assert fetcher.yfinance_calls == []
    assert results["920118.BJ"]["provider_data_plan"]["mic"] == "XBSE"
    assert results["920118.BJ"]["provider_data_plan"]["providers"] == [
        "akshare",
        "baostock",
    ]


def test_executor_falls_back_to_yfinance_for_cn_sse_index_symbol() -> None:
    fetcher = _FakeFetcher()
    executor = PriceProviderPlanExecutor(fetcher)

    results = executor.fetch(["000001.SS"], period="7d", market="CN")

    assert fetcher.cn_calls == [{"symbols": ["000001.SS"], "period": "7d"}]
    assert fetcher.yfinance_calls == [
        {
            "symbols": ["000001.SS"],
            "period": "7d",
            "start_batch_size": 25,
            "market": "CN",
        }
    ]
    assert results["000001.SS"]["has_error"] is False
    assert results["000001.SS"]["provider"] == "yfinance"
    assert results["000001.SS"]["fallback_from"] == "akshare_baostock"


@pytest.mark.parametrize(
    "symbol, market",
    [
        ("920118.BJ", "CN"),  # native only
        ("000001.SS", "CN"),  # native, then Yahoo fallback
        ("005930.KS", "KR"),  # KRX, then Yahoo fallback
    ],
)
def test_native_price_fetch_reports_each_symbol_once(symbol, market) -> None:
    reported = []

    PriceProviderPlanExecutor(_FakeFetcher()).fetch(
        [symbol], period="7d", market=market, progress_callback=reported.append,
    )

    assert sum(reported) == 1


@pytest.mark.parametrize(
    "market, symbols, service_getter",
    [
        ("CN", [f"6000{i:02d}.SS" for i in range(30)], "_get_cn_price_service"),
        ("KR", [f"0059{i:02d}.KS" for i in range(30)], "_get_krx_price_service"),
    ],
)
def test_native_price_batch_reports_progress_before_it_ends(
    monkeypatch, market, symbols, service_getter,
) -> None:
    fetcher = BulkDataFetcher()
    reported = []
    reported_at_each_fetch = []

    class FakeNativeService:
        baostock_session = staticmethod(nullcontext)

        @staticmethod
        def daily_ohlcv_dataframe(symbol, *, period):
            reported_at_each_fetch.append(sum(reported))
            return _price_df(date(2026, 5, 29), 10.0)

    monkeypatch.setattr(fetcher, service_getter, lambda: FakeNativeService())

    results = fetcher.fetch_prices_in_batches(
        symbols, period="7d", market=market, progress_callback=reported.append,
    )

    assert not any(payload["has_error"] for payload in results.values())
    assert sum(reported) == len(symbols)
    assert reported_at_each_fetch[-1] > 0  # progress moved before the batch finished


def test_executor_repairs_in_latest_session_from_yahoo_quotes(monkeypatch) -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import app.services.yahoo_quote_price_repair as repair_module
    from app.services.market_calendar_service import MarketCalendarService

    expected_session = date(2026, 6, 1)
    close_ts = int(datetime(2026, 6, 1, 15, 30, tzinfo=ZoneInfo("Asia/Kolkata")).timestamp())
    quoted_batches: list[list[str]] = []

    monkeypatch.setattr(
        MarketCalendarService,
        "last_completed_trading_day",
        lambda self, market="US": expected_session,
    )
    monkeypatch.setattr(
        repair_module,
        "fetch_yahoo_quotes",
        lambda symbols: quoted_batches.append(list(symbols))
        or [
            {
                "symbol": symbol,
                "marketState": "CLOSED",
                "regularMarketTime": close_ts,
                "regularMarketOpen": 104.0,
                "regularMarketDayHigh": 106.0,
                "regularMarketDayLow": 103.0,
                "regularMarketPrice": 105.0,
                "regularMarketVolume": 1000,
            }
            for symbol in symbols
        ],
    )

    results = PriceProviderPlanExecutor(_FakeFetcher()).fetch(
        ["RELIANCE.NS"], period="7d", market="IN"
    )

    assert quoted_batches == [["RELIANCE.NS"]]
    assert results["RELIANCE.NS"]["provider_data_plan"]["providers"] == [
        "yfinance",
        "yahoo_quote",
    ]
    assert results["RELIANCE.NS"]["repaired_by"] == "yahoo_quote"
    assert results["RELIANCE.NS"]["price_data"].loc["2026-06-01", "Close"] == 105.0

"""Tests for partial-history scan-row metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.scanners.base_screener import StockData
from app.scanners.partial_history_metrics import (
    _calculate_price_change_1d,
    partial_history_metrics,
)
from app.scanners.scan_orchestrator import _build_precomputed_scan_context


@pytest.mark.parametrize(
    "values",
    [
        [pd.NA, 101.0],
        [100.0, pd.NA],
    ],
)
def test_price_change_handles_pandas_nullable_scalars(values):
    close = pd.Series(values, dtype="Float64")

    assert _calculate_price_change_1d(close) is None


def _ohlcv(close: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1_000_000,
        },
        index=close.index,
    )


@pytest.mark.parametrize("precomputed", [False, True])
def test_rs_sparkline_pairs_stock_and_benchmark_by_trading_date(precomputed):
    dates = pd.bdate_range(end="2026-12-04", periods=60)
    benchmark = pd.Series(
        4000 + np.cumsum(np.random.default_rng(5).standard_normal(60) * 20), index=dates
    )
    stock = benchmark * 0.5
    next_session = dates[-1] + pd.offsets.BDay()
    stock = pd.concat([stock, pd.Series([stock.iloc[-1] * 1.03], index=[next_session])])
    stock_data = StockData(
        symbol="TEST", price_data=_ohlcv(stock), benchmark_data=_ohlcv(benchmark)
    )
    if precomputed:
        stock_data.precomputed_scan_context = _build_precomputed_scan_context(stock_data)

    metrics = partial_history_metrics(stock_data)

    assert metrics["rs_sparkline_data"] == [1.0] * 30

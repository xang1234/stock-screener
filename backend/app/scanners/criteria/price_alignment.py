"""Pair stock and benchmark closes for stock-versus-benchmark metrics."""

import pandas as pd


def align_closes(stock: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    """Return ``stock`` and ``benchmark`` columns on the trading dates both have.

    A series without a DatetimeIndex has no dates to match, so the two series
    pair their latest values position by position instead.
    """
    if isinstance(stock.index, pd.DatetimeIndex) and isinstance(benchmark.index, pd.DatetimeIndex):
        return pd.concat({"stock": stock, "benchmark": benchmark}, axis=1, join="inner")
    shared = min(len(stock), len(benchmark))
    return pd.DataFrame({
        "stock": stock.iloc[len(stock) - shared:].reset_index(drop=True),
        "benchmark": benchmark.iloc[len(benchmark) - shared:].reset_index(drop=True),
    })

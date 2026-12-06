"""Pair stock and benchmark closes for stock-versus-benchmark metrics."""

import pandas as pd


def _normalize_date_series(series: pd.Series) -> pd.Series:
    index = series.index
    if index.tz is not None:
        index = index.tz_localize(None)
    normalized = pd.Series(series.to_numpy(), index=index.normalize())
    if normalized.index.has_duplicates:
        normalized = normalized[~normalized.index.duplicated(keep="last")]
    return normalized


def align_closes(stock: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    """Return ``stock`` and ``benchmark`` columns on the trading dates both have.

    A series without a DatetimeIndex has no dates to match, so the two series
    pair their latest values position by position instead.
    """
    if isinstance(stock.index, pd.DatetimeIndex) and isinstance(benchmark.index, pd.DatetimeIndex):
        return pd.concat(
            {"stock": _normalize_date_series(stock), "benchmark": _normalize_date_series(benchmark)},
            axis=1,
            join="inner",
        )
    shared = min(len(stock), len(benchmark))
    return pd.DataFrame({
        "stock": stock.iloc[len(stock) - shared:].reset_index(drop=True),
        "benchmark": benchmark.iloc[len(benchmark) - shared:].reset_index(drop=True),
    })

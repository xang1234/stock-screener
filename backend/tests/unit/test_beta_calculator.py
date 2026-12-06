"""BetaCalculator pairs stock and benchmark returns by trading date."""

import numpy as np
import pandas as pd
import pytest

from app.scanners.criteria.beta_calculator import BetaCalculator


def _benchmark(days: int = 300) -> pd.Series:
    returns = np.random.default_rng(7).normal(0.0005, 0.01, days)
    dates = pd.bdate_range(end="2026-12-04", periods=days)
    return pd.Series(400 * np.cumprod(1 + returns), index=dates)


def _stock_with_beta(benchmark: pd.Series, beta: float) -> pd.Series:
    return 50 * (1 + benchmark.pct_change().fillna(0.0) * beta).cumprod()


def test_stock_session_the_benchmark_lacks_does_not_shift_returns():
    benchmark = _benchmark()
    stock = _stock_with_beta(benchmark, 1.5)
    next_session = stock.index[-1] + pd.offsets.BDay()
    stock = pd.concat([stock, pd.Series([stock.iloc[-1] * 1.02], index=[next_session])])

    assert BetaCalculator().calculate_beta(stock, benchmark) == pytest.approx(1.5, abs=0.01)


def test_halted_stock_session_does_not_shift_returns():
    benchmark = _benchmark()
    stock = _stock_with_beta(benchmark, 1.5).drop(benchmark.index[-20])

    assert BetaCalculator().calculate_beta(stock, benchmark) == pytest.approx(1.5, abs=0.02)


def test_undated_series_align_on_their_latest_values():
    benchmark = _benchmark()
    stock = _stock_with_beta(benchmark, 1.5)

    beta = BetaCalculator().calculate_beta(
        stock.iloc[10:].reset_index(drop=True), benchmark.reset_index(drop=True)
    )

    assert beta == pytest.approx(1.5, abs=0.01)


def test_zero_beta_and_zero_rs_still_produce_adjusted_rs():
    benchmark = _benchmark()
    flat_stock = pd.Series(50.0, index=benchmark.index)

    metrics = BetaCalculator().calculate_all_beta_metrics(
        flat_stock, benchmark, rs_rating=40, rs_rating_1m=0
    )

    assert metrics["beta"] == 0.0
    assert metrics["beta_adj_rs"] == 80.0
    assert metrics["beta_adj_rs_1m"] == 0.0


def test_mixed_timezone_indexes_still_align_by_trading_date():
    benchmark = _benchmark()
    stock = _stock_with_beta(benchmark, 1.5)
    stock.index = stock.index.tz_localize("America/New_York")

    assert BetaCalculator().calculate_beta(stock, benchmark) == pytest.approx(1.5, abs=0.01)


def test_duplicate_dates_keep_latest_close_without_failing():
    benchmark = _benchmark()
    stock = _stock_with_beta(benchmark, 1.5)
    stale_dup = pd.Series([stock.iloc[-1] * 2.0], index=[stock.index[-1]])
    stock_with_dup = pd.concat([stock.iloc[:-1], stale_dup, stock.iloc[-1:]])

    assert BetaCalculator().calculate_beta(stock_with_dup, benchmark) == pytest.approx(1.5, abs=0.01)

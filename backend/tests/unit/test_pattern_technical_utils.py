"""Tests for shared technical utilities used by pattern detectors."""

import numpy as np
import pandas as pd
import pytest

from app.analysis.patterns import technicals
from app.analysis.patterns.technicals import (
    at_new_high,
    average_true_range,
    bollinger_band_width_percent,
    detect_swings,
    has_incomplete_last_period,
    resample_ohlcv,
    rolling_at_new_high,
    rolling_linear_regression,
    rolling_percentile_rank,
    true_range_percent,
)


def _new_high_series(values) -> pd.Series:
    return pd.Series([float(v) for v in values], index=pd.bdate_range("2026-01-05", periods=len(values)))


def test_at_new_high_detects_trailing_max_at_last_point():
    assert at_new_high(_new_high_series([1.0, 2.0, 3.0]), window=252) is True
    assert at_new_high(_new_high_series([1.0, 3.0, 2.0]), window=252) is False


def test_at_new_high_is_false_on_empty_series():
    assert at_new_high(_new_high_series([]), window=252) is False


def test_rolling_at_new_high_flags_each_running_max():
    result = rolling_at_new_high(_new_high_series([1.0, 2.0, 1.5, 3.0]), window=252)
    assert result.tolist() == [True, True, False, True]


def _sample_ohlcv() -> pd.DataFrame:
    dates = pd.bdate_range("2026-01-05", periods=10)
    return pd.DataFrame(
        {
            "Open": [10, 11, 12, 11, 12, 13, 14, 15, 15, 16],
            "High": [11, 12, 13, 12, 13, 14, 15, 16, 16, 17],
            "Low": [9, 10, 11, 10, 11, 12, 13, 14, 14, 15],
            "Close": [10.5, 11.5, 12.5, 11.2, 12.8, 13.6, 14.4, 15.2, 15.1, 16.3],
            "Volume": [100, 120, 130, 110, 140, 150, 160, 170, 165, 180],
        },
        index=dates,
    )


def test_resample_ohlcv_weekly_aggregates_correctly():
    weekly = resample_ohlcv(_sample_ohlcv(), rule="W-FRI")

    assert len(weekly) == 2
    assert weekly.iloc[0]["Open"] == 10
    assert weekly.iloc[0]["High"] == 13
    assert weekly.iloc[0]["Low"] == 9
    assert weekly.iloc[0]["Close"] == pytest.approx(12.8)
    assert weekly.iloc[0]["Volume"] == 600


def _daily_bars_ending(end: str, periods: int, tz: str | None = None) -> pd.DataFrame:
    index = pd.bdate_range(end=end, periods=periods, tz=tz)
    return pd.DataFrame(
        {
            "Open": np.full(periods, 100.0),
            "High": np.full(periods, 101.0),
            "Low": np.full(periods, 99.0),
            "Close": np.full(periods, 100.0),
            "Volume": np.full(periods, 1_000.0),
        },
        index=index,
    )


# Friday 2026-03-20 is Japan's Vernal Equinox holiday; NYSE trades that day.
_JP_VERNAL_EQUINOX_THURSDAY = "2026-03-19"


@pytest.mark.parametrize("tz", [None, "Asia/Tokyo"])
def test_jp_holiday_week_ending_thursday_is_complete_on_the_jp_calendar(tz):
    frame = _daily_bars_ending(_JP_VERNAL_EQUINOX_THURSDAY, periods=14, tz=tz)

    assert has_incomplete_last_period(frame.index, rule="W-FRI", market="JP") is False
    assert has_incomplete_last_period(frame.index, rule="W-FRI", market="US") is True
    assert has_incomplete_last_period(frame.index, rule="W-FRI") is True

    jp_weekly = resample_ohlcv(frame, exclude_incomplete_last_period=True, market="JP")
    us_weekly = resample_ohlcv(frame, exclude_incomplete_last_period=True, market="US")
    assert len(jp_weekly) == 3
    assert jp_weekly.index[-1].date().isoformat() == "2026-03-20"
    assert jp_weekly.iloc[-1]["Volume"] == 4_000.0
    assert len(us_weekly) == 2


def test_scheduled_sessions_in_period_follows_the_market_calendar():
    thursday = _daily_bars_ending(_JP_VERNAL_EQUINOX_THURSDAY, periods=4).index
    wednesday = _daily_bars_ending("2026-03-18", periods=3).index

    assert technicals.scheduled_sessions_in_period(thursday, rule="W-FRI", market="JP") == 4
    assert technicals.scheduled_sessions_in_period(wednesday, rule="W-FRI", market="JP") == 4
    assert technicals.scheduled_sessions_in_period(thursday, rule="W-FRI", market="US") == 5
    assert technicals.scheduled_sessions_in_period(thursday, rule="W-FRI") == 5


def test_scheduled_sessions_in_period_is_none_without_a_schedule():
    # Shanghai is closed all week for the 2026 Spring Festival.
    spring_festival = pd.DatetimeIndex(["2026-02-18"])
    # Past every market's verified calendar coverage.
    unverified = pd.DatetimeIndex(["2035-06-05"])

    assert technicals.scheduled_sessions_in_period(pd.DatetimeIndex([]), market="JP") is None
    assert technicals.scheduled_sessions_in_period(spring_festival, market="CN") is None
    assert technicals.scheduled_sessions_in_period(unverified, market="JP") is None
    assert has_incomplete_last_period(unverified, rule="W-FRI", market="JP") is True


def test_unknown_market_or_exchange_raises_value_error():
    index = _daily_bars_ending(_JP_VERNAL_EQUINOX_THURSDAY, periods=4).index

    with pytest.raises(ValueError):
        has_incomplete_last_period(index, rule="W-FRI", market="ZZ")
    with pytest.raises(ValueError):
        technicals.scheduled_sessions_in_period(index, market="ZZ")
    with pytest.raises(ValueError):
        technicals.scheduled_sessions_in_period(index, exchange="NOT_AN_EXCHANGE")


def test_true_range_percent_returns_expected_series():
    tr_pct = true_range_percent(_sample_ohlcv())
    assert tr_pct.iloc[0] != tr_pct.iloc[0]  # NaN for first row (no prev close)
    assert tr_pct.iloc[-1] > 0


def test_average_true_range_sma_and_wilder():
    df = _sample_ohlcv()
    atr_sma = average_true_range(df, period=3, method="sma")
    atr_wilder = average_true_range(df, period=3, method="wilder")

    assert atr_sma.notna().sum() >= 7
    assert atr_wilder.notna().sum() >= 7


def test_bollinger_width_zero_on_flat_series():
    s = pd.Series([10.0] * 30, index=pd.bdate_range("2026-01-01", periods=30))
    width = bollinger_band_width_percent(s, window=20)
    assert width.dropna().eq(0.0).all()


def test_rolling_linear_regression_slope_for_linear_series():
    s = pd.Series(np.arange(30, dtype=float) * 2.0 + 5.0)
    reg = rolling_linear_regression(s, window=10)
    slope = reg["slope"].dropna()

    assert len(slope) == 21
    assert np.allclose(slope.values, 2.0)


def test_rolling_percentile_rank_for_strictly_increasing_series():
    s = pd.Series([1, 2, 3, 4, 5, 6], dtype=float)
    ranks = rolling_percentile_rank(s, window=3)
    assert np.allclose(ranks.dropna().values, np.array([100.0, 100.0, 100.0, 100.0]))


def test_detect_swings_identifies_local_extrema():
    highs = pd.Series([1, 3, 2, 4, 1], dtype=float)
    lows = pd.Series([1, 2, 1, 3, 0], dtype=float)

    swings = detect_swings(highs, lows, left=1, right=1)
    high_idx = swings.index[swings["swing_high"]].tolist()
    low_idx = swings.index[swings["swing_low"]].tolist()

    assert high_idx == [1, 3]
    assert low_idx == [2]


def _last_valid(series: pd.Series) -> float | None:
    valid = series.dropna()
    return None if valid.empty else float(valid.iloc[-1])


@pytest.mark.parametrize("window", [2, 20, 252])
@pytest.mark.parametrize("nan_tail", [0, 1, 25])
@pytest.mark.parametrize("gap_rate", [0.0, 0.01])
def test_last_window_helpers_match_the_full_rolling_series(window, nan_tail, gap_rate):
    rng = np.random.default_rng(window * 31 + nan_tail)
    values = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 500))
    values[rng.random(500) < gap_rate] = np.nan
    if nan_tail:
        values[-nan_tail:] = np.nan
    series = pd.Series(values)

    assert technicals.last_ols_slope(series, window=window) == _last_valid(
        technicals.rolling_slope(series, window=window)
    )
    assert technicals.last_percentile_rank(series, window=window) == _last_valid(
        rolling_percentile_rank(series, window=window)
    )


def test_last_window_helpers_are_none_without_a_full_window():
    series = pd.Series([1.0, 2.0, np.nan, 3.0])
    assert technicals.last_ols_slope(series, window=3) is None
    assert technicals.last_percentile_rank(series, window=3) is None


def test_last_ols_slope_skips_windows_an_infinity_poisons():
    values = np.arange(60, dtype=float)
    values[-3] = np.inf
    series = pd.Series(values)

    assert _last_valid(technicals.rolling_slope(series, window=20)) == 1.0
    assert technicals.last_ols_slope(series, window=20) == 1.0


def test_true_range_takes_high_minus_low_on_the_first_bar():
    frame = _sample_ohlcv()
    tr = technicals.true_range_from_ohlc(frame)
    assert tr.iloc[0] == frame["High"].iloc[0] - frame["Low"].iloc[0]
    assert tr.index.equals(frame.index)


def test_true_range_skips_missing_previous_close_for_nullable_columns():
    index = pd.bdate_range("2025-01-02", periods=3)
    frame = pd.DataFrame(
        {
            "High": pd.Series([11.0, 12.0, 13.0], index=index, dtype="Float64"),
            "Low": pd.Series([9.0, 10.0, 11.0], index=index, dtype="Float64"),
            "Close": pd.Series([10.0, 11.0, 12.0], index=index, dtype="Float64"),
        }
    )

    tr = technicals.true_range_from_ohlc(frame)
    assert tr.index.equals(index)
    np.testing.assert_allclose(tr.to_numpy(), [2.0, 2.0, 2.0])

    atr = technicals.average_true_range(frame, period=2, method="sma")
    assert pd.isna(atr.iloc[0])
    np.testing.assert_allclose(atr.iloc[1:].to_numpy(), [2.0, 2.0])

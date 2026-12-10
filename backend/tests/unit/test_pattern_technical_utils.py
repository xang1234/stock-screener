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


def _pandas_resample(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    """The pandas pipeline resample_ohlcv must reproduce exactly."""
    ordered = frame if frame.index.is_monotonic_increasing else frame.sort_index()
    o, h, l, c, v = ordered.columns[:5]
    return (
        ordered[[o, h, l, c, v]]
        .resample(rule)
        .agg({o: "first", h: "max", l: "min", c: "last", v: "sum"})
        .dropna(subset=[c])
    )


def _random_ohlcv(index: pd.DatetimeIndex, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 40.0 + np.cumsum(rng.normal(0.05, 1.1, len(index)))
    return pd.DataFrame(
        {
            "Open": close * rng.uniform(0.97, 1.03, len(index)),
            "High": close * rng.uniform(1.0, 1.04, len(index)),
            "Low": close * rng.uniform(0.96, 1.0, len(index)),
            "Close": close,
            # Fractional volumes make the per-week sum depend on summation order.
            "Volume": rng.uniform(1e5, 5e6, len(index)) / 3.0,
        },
        index=index,
    )


def _with_nans(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    rng = np.random.default_rng(11)
    for col in frame.columns:
        frame.loc[rng.random(len(frame)) < 0.08, col] = np.nan
    frame.iloc[10:15, frame.columns.get_loc("Close")] = np.nan  # a week with no close
    frame.iloc[40:45, frame.columns.get_loc("Close")] = np.nan  # and another one
    frame.iloc[20:25, frame.columns.get_loc("Open")] = np.nan
    frame.iloc[30:35, frame.columns.get_loc("Volume")] = np.nan
    frame.iloc[50, frame.columns.get_loc("Volume")] = np.inf
    frame.iloc[60, frame.columns.get_loc("High")] = np.inf
    return frame


def _resample_parity_cases() -> dict[str, tuple[pd.DataFrame, str]]:
    days = pd.bdate_range("2023-01-02", periods=380)
    base = _random_ohlcv(days)
    holidays = base.drop(days[[3, 17, 18, 60, 61, 62, 63, 64, 200, 251]])
    every_other_week = base[(days.isocalendar().week.to_numpy() % 2) == 0]
    weekend = _random_ohlcv(pd.date_range("2024-01-01", periods=120, freq="D"))
    unsorted = pd.concat([base.iloc[200:], base.iloc[:200], base.iloc[[5, 6, 150]] * 1.01])
    intraday = base.set_axis(days + pd.Timedelta(hours=16))
    lowercase = base.rename(columns=str.lower).rename_axis("Date").rename_axis("Price", axis=1)
    int_volume = base.assign(Volume=np.arange(len(base), dtype=np.int64) * 1_000)
    seconds = base.set_axis(days.as_unit("s"))
    pre_1970 = _random_ohlcv(pd.bdate_range("1968-06-03", periods=200))
    return {
        "normal": (base, "W-FRI"),
        "holiday_gapped": (holidays, "W-FRI"),
        "every_other_week": (every_other_week, "W-FRI"),
        "nan_and_inf": (_with_nans(base), "W-FRI"),
        "all_close_nan": (base.iloc[:12].assign(Close=np.nan), "W-FRI"),
        "single_row": (base.iloc[:1], "W-FRI"),
        "weekend_sessions": (weekend, "W-FRI"),
        "unsorted_with_duplicates": (unsorted, "W-FRI"),
        "intraday_timestamps": (intraday, "W-FRI"),
        "lowercase_named_axes": (lowercase, "W-FRI"),
        "int_volume": (int_volume, "W-FRI"),
        "int_volume_gapped": (int_volume.drop(days[60:70]), "W-FRI"),
        "second_unit": (seconds, "W-FRI"),
        "pre_1970": (pre_1970, "W-FRI"),
        "w_mon": (_with_nans(base), "W-MON"),
        "w_sun": (weekend, "W-SUN"),
        "tz_new_york": (base.tz_localize("America/New_York"), "W-FRI"),
        "tz_tokyo": (holidays.tz_localize("UTC").tz_convert("Asia/Tokyo"), "W-FRI"),
        "nullable": (base.astype("Float64"), "W-FRI"),
        "int_prices": (_sample_ohlcv(), "W-FRI"),
        "float32": (base.astype(np.float32), "W-FRI"),
        "empty": (base.iloc[:0], "W-FRI"),
        "month_end": (base, "ME"),
    }


@pytest.mark.parametrize("case", sorted(_resample_parity_cases()))
def test_resample_ohlcv_matches_pandas_resample_exactly(case):
    frame, rule = _resample_parity_cases()[case]

    weekly = resample_ohlcv(frame, rule=rule)
    expected = _pandas_resample(frame, rule)

    pd.testing.assert_frame_equal(weekly, expected, check_exact=True, check_freq=True)
    assert weekly.index.freq == expected.index.freq
    assert weekly.columns.name == expected.columns.name


def test_renaming_one_weekly_result_leaves_the_next_untouched():
    frame = _random_ohlcv(pd.bdate_range("2023-01-02", periods=120))
    first = resample_ohlcv(frame)
    first.index.name = "renamed"

    assert resample_ohlcv(frame).index.name is None


@pytest.mark.parametrize("market", ["US", "JP"])
def test_resample_ohlcv_excludes_incomplete_week_like_pandas(market):
    frame = _random_ohlcv(pd.bdate_range(end=_JP_VERNAL_EQUINOX_THURSDAY, periods=60))

    weekly = resample_ohlcv(frame, exclude_incomplete_last_period=True, market=market)
    expected = _pandas_resample(frame, "W-FRI")
    if has_incomplete_last_period(frame.index, rule="W-FRI", market=market):
        expected = expected.iloc[:-1]

    pd.testing.assert_frame_equal(weekly, expected, check_exact=True, check_freq=True)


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

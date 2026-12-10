"""Tests for central breakout-readiness feature computation."""

import numpy as np
import pandas as pd
import pytest

from app.analysis.patterns.readiness import (
    compute_breakout_readiness_features,
    compute_breakout_readiness_features_with_trace,
    readiness_features_to_payload_fields,
)
from app.analysis.patterns.rs_line import rs_line_leadership_snapshot
from app.analysis.patterns.technicals import (
    average_true_range,
    bollinger_bands,
    rolling_percentile_rank,
    rolling_slope,
)


def _price_frame(periods: int = 320) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-02", periods=periods)
    close = np.linspace(100.0, 220.0, periods)
    return pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Volume": np.linspace(1_000_000.0, 1_500_000.0, periods),
        },
        index=idx,
    )


def test_compute_breakout_readiness_features_matches_formula_spec():
    frame = _price_frame()
    benchmark = pd.Series(
        np.linspace(50.0, 90.0, len(frame)),
        index=frame.index,
    )
    pivot_price = 210.0

    computed = compute_breakout_readiness_features(
        frame,
        pivot_price=pivot_price,
        benchmark_close=benchmark,
    )

    close = frame["Close"]
    latest_close = float(close.iloc[-1])
    atr14 = average_true_range(frame, period=14, method="wilder")
    atr14_pct_series = 100.0 * (atr14 / close)

    bb = bollinger_bands(close, window=20, stddev=2.0)
    bb_width_pct_series = 100.0 * ((bb["upper"] - bb["lower"]) / bb["middle"])
    volume_vs_50d_series = frame["Volume"] / frame["Volume"].rolling(50, min_periods=50).mean()

    rs_series = close / benchmark
    rs_vs_spy_65d_series = ((rs_series / rs_series.shift(65)) - 1.0) * 100.0

    assert computed.distance_to_pivot_pct == pytest.approx(
        100.0 * ((latest_close - pivot_price) / pivot_price)
    )
    assert computed.atr14_pct == pytest.approx(100.0 * (float(atr14.iloc[-1]) / latest_close))
    assert computed.atr14_pct_trend == pytest.approx(
        float(rolling_slope(atr14_pct_series, window=20).iloc[-1])
    )
    assert computed.bb_width_pct == pytest.approx(float(bb_width_pct_series.iloc[-1]))
    assert computed.bb_width_pctile_252 == pytest.approx(
        float(rolling_percentile_rank(bb_width_pct_series, window=252).iloc[-1])
    )
    assert computed.volume_vs_50d == pytest.approx(float(volume_vs_50d_series.iloc[-1]))
    assert computed.rs == pytest.approx(float(rs_series.iloc[-1]))
    assert computed.rs_line_new_high is True
    # Price rises monotonically here, so it is also at a new high -> not a blue dot.
    assert computed.rs_line_blue_dot is False
    assert computed.rs_vs_spy_65d == pytest.approx(float(rs_vs_spy_65d_series.iloc[-1]))
    assert computed.rs_vs_spy_trend_20d == pytest.approx(
        float(rolling_slope(rs_series, window=20).iloc[-1])
    )

    # bb_squeeze: True when bb_width_pctile_252 is at or below the 20th percentile
    assert isinstance(computed.bb_squeeze, bool)

    # up_down_volume_ratio_10d: 10-bar up-volume / down-volume ratio
    assert computed.up_down_volume_ratio_10d is not None

    # quiet_days_10d: count of quiet days in last 10 bars
    assert isinstance(computed.quiet_days_10d, int)
    assert 0 <= computed.quiet_days_10d <= 10


def test_compute_breakout_readiness_blue_dot_when_rs_leads_price():
    periods = 300
    idx = pd.bdate_range("2025-01-02", periods=periods)
    # Price climbs, then pulls back over the final 15 bars (no new price high).
    close = np.concatenate(
        [np.linspace(100.0, 200.0, periods - 15), np.linspace(200.0, 190.0, 15)]
    )
    # Benchmark climbs, then falls harder over the final 15 bars, so the RS line
    # (close / benchmark) makes a new high at the last bar even though price did not.
    benchmark = np.concatenate(
        [np.linspace(50.0, 100.0, periods - 15), np.linspace(100.0, 70.0, 15)]
    )
    frame = pd.DataFrame(
        {
            "Open": close * 0.995,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.linspace(1_000_000.0, 1_500_000.0, periods),
        },
        index=idx,
    )

    computed = compute_breakout_readiness_features(
        frame,
        pivot_price=190.0,
        benchmark_close=pd.Series(benchmark, index=idx),
    )

    assert computed.rs_line_new_high is True
    assert computed.rs_line_blue_dot is True


def test_compute_breakout_readiness_features_without_benchmark_rs_fields_are_null():
    computed = compute_breakout_readiness_features(
        _price_frame(),
        pivot_price=200.0,
        benchmark_close=None,
    )

    assert computed.rs is None
    assert computed.rs_line_new_high is False
    assert computed.rs_line_blue_dot is False
    assert computed.rs_vs_spy_65d is None
    assert computed.rs_vs_spy_trend_20d is None


def test_compute_breakout_readiness_features_handles_short_history_with_null_windows():
    computed = compute_breakout_readiness_features(
        _price_frame(periods=25),
        pivot_price=100.0,
    )

    assert computed.atr14_pct is not None
    assert computed.atr14_pct_trend is None
    assert computed.bb_width_pct is not None
    assert computed.bb_width_pctile_252 is None
    assert computed.bb_squeeze is False  # requires bb_width_pctile_252 which is None
    assert computed.volume_vs_50d is None  # needs 50 bars
    assert computed.up_down_volume_ratio_10d is not None  # only needs 10 bars
    assert computed.quiet_days_10d == 0  # volume_sma is NaN (< 50 bars), so no quiet days detected


def test_readiness_features_to_payload_fields_exports_expected_keys():
    computed = compute_breakout_readiness_features(
        _price_frame(),
        pivot_price=200.0,
    )
    payload_fields = readiness_features_to_payload_fields(computed)

    assert set(payload_fields.keys()) == {
        "distance_to_pivot_pct",
        "atr14_pct",
        "atr14_pct_trend",
        "bb_width_pct",
        "bb_width_pctile_252",
        "bb_squeeze",
        "volume_vs_50d",
        "up_down_volume_ratio_10d",
        "quiet_days_10d",
        "rs",
        "rs_line_new_high",
        "rs_line_blue_dot",
        "rs_vs_spy_65d",
        "rs_vs_spy_trend_20d",
    }



def _last_valid(series: pd.Series) -> float | None:
    valid = series.dropna()
    return None if valid.empty else float(valid.iloc[-1])


def _reference_readiness(frame: pd.DataFrame, benchmark: pd.Series | None, pivot: float) -> dict:
    """The full-series pandas formulas readiness must reproduce bit for bit."""
    close = frame["Close"].astype(float)
    high = frame["High"].astype(float)
    low = frame["Low"].astype(float)
    volume = frame["Volume"].astype(float)
    latest_close = _last_valid(close)
    atr14 = average_true_range(frame, period=14, method="wilder")
    atr14_latest = _last_valid(atr14)
    atr14_pct_series = atr14 / close.abs().replace(0.0, np.nan) * 100.0
    bands = bollinger_bands(close, window=20, stddev=2.0)
    bb_width = (bands["upper"] - bands["lower"]) / bands["middle"].abs().replace(0.0, np.nan) * 100.0
    pctile = _last_valid(rolling_percentile_rank(bb_width, window=252))
    volume_sma = volume.rolling(window=50, min_periods=50).mean()
    prev_close = close.shift(1)
    up = volume.where(close > prev_close, 0.0).rolling(10, min_periods=10).sum()
    down = volume.where(close < prev_close, 0.0).rolling(10, min_periods=10).sum()
    true_range = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    true_range_pct = true_range / close.abs().replace(0.0, np.nan) * 100.0
    quiet = ((volume < volume_sma * 0.8) & (true_range_pct < atr14_pct_series.abs())).rolling(
        10, min_periods=10
    ).sum()
    quiet_last = _last_valid(quiet)
    expected = {
        "distance_to_pivot_pct": 100.0 * ((latest_close - pivot) / pivot) if latest_close is not None else None,
        "atr14_pct": 100.0 * (atr14_latest / latest_close) if atr14_latest is not None and latest_close else None,
        "atr14_pct_trend": _last_valid(rolling_slope(atr14_pct_series, window=20)),
        "bb_width_pct": _last_valid(bb_width),
        "bb_width_pctile_252": pctile,
        "bb_squeeze": bool(pctile is not None and pctile <= 20.0),
        "volume_vs_50d": _last_valid(volume / volume_sma.replace(0.0, np.nan)),
        "up_down_volume_ratio_10d": _last_valid(up / down.where(down > 0.0, 1e-9)),
        "quiet_days_10d": int(quiet_last) if quiet_last is not None else None,
        "rs": None,
        "rs_vs_spy_65d": None,
        "rs_vs_spy_trend_20d": None,
    }
    if benchmark is not None:
        rs = close / benchmark.astype(float).reindex(close.index).replace(0.0, np.nan)
        expected["rs"] = _last_valid(rs)
        expected["rs_vs_spy_65d"] = _last_valid((rs / rs.shift(65).replace(0.0, np.nan) - 1.0) * 100.0)
        expected["rs_vs_spy_trend_20d"] = _last_valid(rolling_slope(rs, window=20))
    return expected


def _random_walk_frame(periods: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, periods)))
    spread = np.abs(rng.normal(0.0, 0.015, periods)) * close
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + spread,
            "Low": close - spread,
            "Close": close,
            "Volume": rng.uniform(2e5, 3e6, periods),
        },
        index=pd.bdate_range("2024-06-03", periods=periods),
    )


@pytest.mark.parametrize(
    "case",
    [
        "finite",
        "trailing_nan_close",
        "scattered_nan",
        "high_below_low",
        "short_history",
        "no_benchmark",
        "nullable_float64",
    ],
)
def test_readiness_matches_full_series_reference_exactly(case):
    frame = _random_walk_frame(40 if case == "short_history" else 504, seed=len(case))
    if case == "trailing_nan_close":
        frame.iloc[-3:, frame.columns.get_loc("Close")] = np.nan
    if case == "scattered_nan":
        for column in ("Close", "Volume", "High"):
            frame.iloc[::37, frame.columns.get_loc(column)] = np.nan
    if case == "high_below_low":
        # Flat, dry closes whose inverted bars span 1.4x ATR: quiet by the
        # signed high - low, not quiet by |high - low|.
        atr = float(average_true_range(frame.iloc[:-10]).iloc[-1])
        tail = frame.index[-10:]
        close = float(frame["Close"].iloc[-11])
        frame.loc[tail, ["Open", "Close"]] = close
        frame.loc[tail, "High"] = close - 0.7 * atr
        frame.loc[tail, "Low"] = close + 0.7 * atr
        frame.loc[tail, "Volume"] = 1.0
    if case == "nullable_float64":
        frame = frame.astype({column: "Float64" for column in ("High", "Low", "Close", "Volume")})
        frame.iloc[100, frame.columns.get_loc("High")] = pd.NA
        frame.iloc[-5, frame.columns.get_loc("Volume")] = pd.NA
    benchmark = None if case == "no_benchmark" else _random_walk_frame(504, seed=99)["Close"]

    computed = compute_breakout_readiness_features(frame, pivot_price=55.0, benchmark_close=benchmark)

    expected = _reference_readiness(frame, benchmark, 55.0)
    assert {key: getattr(computed, key) for key in expected} == expected


def test_readiness_takes_rs_line_flags_from_the_scan_snapshot():
    frame = _random_walk_frame(504, seed=7)
    benchmark = _random_walk_frame(504, seed=8)["Close"]
    snapshot = rs_line_leadership_snapshot(frame["Close"], benchmark)

    reused = compute_breakout_readiness_features(
        frame, pivot_price=55.0, benchmark_close=benchmark, rs_line_leadership=snapshot
    )

    assert reused == compute_breakout_readiness_features(frame, pivot_price=55.0, benchmark_close=benchmark)


def test_readiness_trace_keeps_rs_trace_inputs():
    frame = _random_walk_frame(504, seed=11)
    benchmark = _random_walk_frame(504, seed=12)["Close"]
    rs = (frame["Close"] / benchmark).dropna()

    _, trace = compute_breakout_readiness_features_with_trace(
        frame,
        pivot_price=55.0,
        benchmark_close=benchmark,
        rs_line_leadership=rs_line_leadership_snapshot(frame["Close"], benchmark),
    )

    assert trace.rs_252_max == float(rs.tail(252).max())
    assert trace.rs_65d_ago == float(rs.iloc[-66])

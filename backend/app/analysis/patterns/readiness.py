"""Central breakout-readiness feature computation for Setup Engine.

This module computes readiness primitives once so scanner/report layers can
reuse a single deterministic implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.analysis.patterns.rs_line import (
    RsLineLeadershipSnapshot,
    rs_line_leadership_series,
)
from app.analysis.patterns.technicals import (
    atr_from_true_range,
    bollinger_bands,
    last_ols_slope,
    last_percentile_rank,
    true_range_from_ohlc,
)


@dataclass(frozen=True)
class BreakoutReadinessFeatures:
    """Computed readiness primitives consumed by setup_engine payload builders."""

    distance_to_pivot_pct: float | None
    atr14_pct: float | None
    atr14_pct_trend: float | None
    bb_width_pct: float | None
    bb_width_pctile_252: float | None
    volume_vs_50d: float | None
    rs: float | None
    rs_line_new_high: bool
    rs_vs_spy_65d: float | None
    rs_vs_spy_trend_20d: float | None
    # Defaulted so existing constructors that predate the blue-dot signal still
    # build (consistent with bb_squeeze below); production sets it by keyword.
    rs_line_blue_dot: bool = False
    bb_squeeze: bool = False
    quiet_days_10d: int | None = None
    up_down_volume_ratio_10d: float | None = None


@dataclass(frozen=True)
class BreakoutReadinessTraceInputs:
    """Raw intermediate values captured during readiness computation.

    Used by ``build_score_trace()`` to record formula inputs for each field.
    This is opt-in side-channel data — kept separate from
    ``BreakoutReadinessFeatures`` to avoid polluting the value object.
    """

    latest_close: float | None
    latest_atr14: float | None
    latest_bb_upper: float | None
    latest_bb_lower: float | None
    latest_bb_mid: float | None
    latest_volume: float | None
    volume_sma_50: float | None
    pivot_price: float | None
    bb_pctile_window: int
    latest_benchmark_close: float | None
    rs_current: float | None
    rs_252_max: float | None
    rs_65d_ago: float | None


def _resolve_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column in frame.columns:
        return frame[column]
    lower_map = {str(col).lower(): col for col in frame.columns}
    if column.lower() in lower_map:
        return frame[lower_map[column.lower()]]
    raise KeyError(f"Missing required column '{column}'")


def _last_valid(values: np.ndarray) -> float | None:
    valid = np.flatnonzero(~np.isnan(values))
    if valid.size == 0:
        return None
    return float(values[valid[-1]])


def _floats(series: pd.Series) -> np.ndarray:
    # Nullable (Float64/Int64) columns hold pd.NA, which needs an explicit NaN.
    return series.to_numpy(dtype=float, na_value=np.nan)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / np.where(denominator == 0.0, np.nan, denominator)


def _shift(values: np.ndarray, periods: int) -> np.ndarray:
    """``Series.shift(periods)`` for a float array."""
    shifted = np.full(len(values), np.nan)
    if periods < len(values):
        shifted[periods:] = values[: len(values) - periods]
    return shifted


def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    # pandas' running sum depends on the whole history, so it stays pandas.
    return pd.Series(values).rolling(window=window, min_periods=window).sum().to_numpy()


def _compute_readiness_core(
    price_frame: pd.DataFrame,
    *,
    pivot_price: float | None,
    benchmark_close: pd.Series | None = None,
    atr_period: int = 14,
    trend_lookback: int = 20,
    bb_window: int = 20,
    bb_pctile_window: int = 252,
    bb_squeeze_threshold_pctile: float = 20.0,
    volume_sma_window: int = 50,
    volume_ratio_window: int = 10,
    quiet_days_window: int = 10,
    quiet_volume_threshold: float = 0.8,
    rs_lookback: int = 252,
    rs_vs_spy_window: int = 65,
    rs_line_leadership: RsLineLeadershipSnapshot | None = None,
    collect_trace: bool = False,
) -> tuple[BreakoutReadinessFeatures, BreakoutReadinessTraceInputs]:
    """Compute readiness features and capture raw trace inputs.

    Returns both the canonical features and the raw intermediates needed
    by ``build_score_trace()`` for formula auditability. ``rs_252_max`` and
    ``rs_65d_ago`` are filled only when ``collect_trace`` is set.
    """

    if not isinstance(price_frame, pd.DataFrame):
        raise ValueError("price_frame must be a pandas DataFrame")

    close_series = _resolve_series(price_frame, "Close").astype(float)
    close = close_series.to_numpy()
    high = _floats(_resolve_series(price_frame, "High"))
    low = _floats(_resolve_series(price_frame, "Low"))
    volume = _floats(_resolve_series(price_frame, "Volume"))
    latest_close = _last_valid(close)

    distance_to_pivot_pct: float | None = None
    if (
        pivot_price is not None
        and latest_close is not None
        and float(pivot_price) != 0.0
    ):
        distance_to_pivot_pct = 100.0 * (
            (latest_close - float(pivot_price)) / float(pivot_price)
        )

    true_range = true_range_from_ohlc(price_frame)
    atr14 = _floats(atr_from_true_range(true_range, period=atr_period, method="wilder"))
    atr14_latest = _last_valid(atr14)

    atr14_pct: float | None = None
    if atr14_latest is not None and latest_close is not None and latest_close != 0.0:
        atr14_pct = 100.0 * (atr14_latest / latest_close)

    close_abs = np.abs(close)
    atr14_pct_series = _safe_divide(atr14, close_abs) * 100.0
    atr14_pct_trend = last_ols_slope(pd.Series(atr14_pct_series), window=trend_lookback)

    bands = bollinger_bands(close_series, window=bb_window, stddev=2.0)
    bb_upper = bands["upper"].to_numpy()
    bb_lower = bands["lower"].to_numpy()
    bb_mid = bands["middle"].to_numpy()
    bb_width_pct_series = _safe_divide(bb_upper - bb_lower, np.abs(bb_mid)) * 100.0
    bb_width_pct = _last_valid(bb_width_pct_series)
    bb_width_pctile_252 = last_percentile_rank(
        pd.Series(bb_width_pct_series), window=bb_pctile_window
    )
    bb_squeeze = bool(
        bb_width_pctile_252 is not None
        and bb_width_pctile_252 <= float(bb_squeeze_threshold_pctile)
    )

    volume_sma = (
        pd.Series(volume)
        .rolling(window=volume_sma_window, min_periods=volume_sma_window)
        .mean()
        .to_numpy()
    )
    volume_vs_50d = _last_valid(_safe_divide(volume, volume_sma))
    prev_close = _shift(close, 1)
    up_volume_10d = _rolling_sum(np.where(close > prev_close, volume, 0.0), volume_ratio_window)
    down_volume_10d = _rolling_sum(np.where(close < prev_close, volume, 0.0), volume_ratio_window)
    down_volume_10d_safe = np.where(down_volume_10d > 0.0, down_volume_10d, 1e-9)
    up_down_volume_ratio_10d = _last_valid(up_volume_10d / down_volume_10d_safe)

    # Readiness measures the range as |high - low|, which the shared True
    # Range (signed high - low) understates only on bars with high < low.
    true_range_pct = (
        _safe_divide(np.fmax(_floats(true_range), np.abs(high - low)), close_abs) * 100.0
    )
    # The window counts booleans, so only the last one matters.
    quiet_days_10d: int | None = None
    if len(close) >= quiet_days_window:
        tail = slice(len(close) - quiet_days_window, None)
        quiet_day_mask = (
            volume[tail] < volume_sma[tail] * float(quiet_volume_threshold)
        ) & (true_range_pct[tail] < np.abs(atr14_pct_series[tail]))
        quiet_days_10d = int(quiet_day_mask.sum())

    # Capture raw trace intermediates for volume.
    latest_volume = _last_valid(volume)
    volume_sma_50_val = _last_valid(volume_sma)

    # Capture raw BB intermediates.
    latest_bb_upper = _last_valid(bb_upper)
    latest_bb_lower = _last_valid(bb_lower)
    latest_bb_mid = _last_valid(bb_mid)

    rs: float | None = None
    rs_line_new_high = False
    rs_line_blue_dot = False
    rs_vs_spy_65d: float | None = None
    rs_vs_spy_trend_20d: float | None = None

    # Trace intermediates for RS fields.
    latest_benchmark_close: float | None = None
    rs_current: float | None = None
    rs_252_max: float | None = None
    rs_65d_ago: float | None = None

    if benchmark_close is not None:
        aligned_benchmark_series = benchmark_close.astype(float).reindex(close_series.index)
        aligned_benchmark = aligned_benchmark_series.to_numpy()
        rs_series = _safe_divide(close, aligned_benchmark)

        rs = _last_valid(rs_series)
        rs_current = rs
        latest_benchmark_close = _last_valid(aligned_benchmark)

        rs_shifted = _shift(rs_series, rs_vs_spy_window)
        rs_vs_spy_65d = _last_valid((_safe_divide(rs_series, rs_shifted) - 1.0) * 100.0)
        rs_vs_spy_trend_20d = last_ols_slope(pd.Series(rs_series), window=trend_lookback)

        if rs_line_leadership is None:
            rs_line_leadership = rs_line_leadership_series(
                close_series,
                aligned_benchmark_series,
                lookback=rs_lookback,
            ).to_snapshot(recent_days=1)
        rs_line_new_high = rs_line_leadership.rs_line_new_high
        rs_line_blue_dot = rs_line_leadership.rs_line_new_high_before_price

        if collect_trace:
            rs_valid = rs_series[~np.isnan(rs_series)]
            if rs_valid.size:
                rs_252_max = float(rs_valid[-rs_lookback:].max())
            rs_65d_ago = _last_valid(rs_shifted)

    features = BreakoutReadinessFeatures(
        distance_to_pivot_pct=distance_to_pivot_pct,
        atr14_pct=atr14_pct,
        atr14_pct_trend=atr14_pct_trend,
        bb_width_pct=bb_width_pct,
        bb_width_pctile_252=bb_width_pctile_252,
        volume_vs_50d=volume_vs_50d,
        rs=rs,
        rs_line_new_high=rs_line_new_high,
        rs_line_blue_dot=rs_line_blue_dot,
        rs_vs_spy_65d=rs_vs_spy_65d,
        rs_vs_spy_trend_20d=rs_vs_spy_trend_20d,
        bb_squeeze=bb_squeeze,
        quiet_days_10d=quiet_days_10d,
        up_down_volume_ratio_10d=up_down_volume_ratio_10d,
    )

    trace_inputs = BreakoutReadinessTraceInputs(
        latest_close=latest_close,
        latest_atr14=atr14_latest,
        latest_bb_upper=latest_bb_upper,
        latest_bb_lower=latest_bb_lower,
        latest_bb_mid=latest_bb_mid,
        latest_volume=latest_volume,
        volume_sma_50=volume_sma_50_val,
        pivot_price=float(pivot_price) if pivot_price is not None else None,
        bb_pctile_window=bb_pctile_window,
        latest_benchmark_close=latest_benchmark_close,
        rs_current=rs_current,
        rs_252_max=rs_252_max,
        rs_65d_ago=rs_65d_ago,
    )

    return features, trace_inputs


def compute_breakout_readiness_features(
    price_frame: pd.DataFrame,
    *,
    pivot_price: float | None,
    benchmark_close: pd.Series | None = None,
    atr_period: int = 14,
    trend_lookback: int = 20,
    bb_window: int = 20,
    bb_pctile_window: int = 252,
    bb_squeeze_threshold_pctile: float = 20.0,
    volume_sma_window: int = 50,
    volume_ratio_window: int = 10,
    quiet_days_window: int = 10,
    quiet_volume_threshold: float = 0.8,
    rs_lookback: int = 252,
    rs_vs_spy_window: int = 65,
    rs_line_leadership: RsLineLeadershipSnapshot | None = None,
) -> BreakoutReadinessFeatures:
    """Compute canonical breakout-readiness fields from OHLCV and benchmark series.

    Formula spec (implemented exactly):
    - distance_to_pivot_pct = 100*(close - pivot)/pivot
    - atr14_pct = 100*ATR14/close
    - atr14_pct_trend = slope(atr14_pct, lookback=20)
    - bb_width_pct = 100*(bb_upper-bb_lower)/bb_mid
    - bb_width_pctile_252 = pct_rank(bb_width_pct[-1], bb_width_pct[-252:])
    - bb_squeeze = bb_width_pctile_252 <= squeeze_threshold
    - volume_vs_50d = vol / SMA(vol,50)
    - up_down_volume_ratio_10d = sum(up_volume,10) / max(sum(down_volume,10), epsilon)
    - quiet_days_10d = count(last 10 where volume dry-up && true range < ATR14%)
    - rs = close/spy_close

    ``rs_line_leadership`` is the scan's RS line snapshot for the same close,
    benchmark and ``rs_lookback``; it skips recomputing the RS line here.
    """
    features, _trace = _compute_readiness_core(
        price_frame,
        pivot_price=pivot_price,
        benchmark_close=benchmark_close,
        atr_period=atr_period,
        trend_lookback=trend_lookback,
        bb_window=bb_window,
        bb_pctile_window=bb_pctile_window,
        bb_squeeze_threshold_pctile=bb_squeeze_threshold_pctile,
        volume_sma_window=volume_sma_window,
        volume_ratio_window=volume_ratio_window,
        quiet_days_window=quiet_days_window,
        quiet_volume_threshold=quiet_volume_threshold,
        rs_lookback=rs_lookback,
        rs_vs_spy_window=rs_vs_spy_window,
        rs_line_leadership=rs_line_leadership,
    )
    return features


def compute_breakout_readiness_features_with_trace(
    price_frame: pd.DataFrame,
    *,
    pivot_price: float | None,
    benchmark_close: pd.Series | None = None,
    atr_period: int = 14,
    trend_lookback: int = 20,
    bb_window: int = 20,
    bb_pctile_window: int = 252,
    bb_squeeze_threshold_pctile: float = 20.0,
    volume_sma_window: int = 50,
    volume_ratio_window: int = 10,
    quiet_days_window: int = 10,
    quiet_volume_threshold: float = 0.8,
    rs_lookback: int = 252,
    rs_vs_spy_window: int = 65,
    rs_line_leadership: RsLineLeadershipSnapshot | None = None,
) -> tuple[BreakoutReadinessFeatures, BreakoutReadinessTraceInputs]:
    """Compute readiness features and return raw trace inputs for auditability.

    Same computation as ``compute_breakout_readiness_features()`` but also
    returns the ``BreakoutReadinessTraceInputs`` side-channel for
    ``build_score_trace()``.
    """
    return _compute_readiness_core(
        price_frame,
        pivot_price=pivot_price,
        benchmark_close=benchmark_close,
        atr_period=atr_period,
        trend_lookback=trend_lookback,
        bb_window=bb_window,
        bb_pctile_window=bb_pctile_window,
        bb_squeeze_threshold_pctile=bb_squeeze_threshold_pctile,
        volume_sma_window=volume_sma_window,
        volume_ratio_window=volume_ratio_window,
        quiet_days_window=quiet_days_window,
        quiet_volume_threshold=quiet_volume_threshold,
        rs_lookback=rs_lookback,
        rs_vs_spy_window=rs_vs_spy_window,
        rs_line_leadership=rs_line_leadership,
        collect_trace=True,
    )


def readiness_features_to_payload_fields(
    features: BreakoutReadinessFeatures,
) -> dict[str, float | int | bool | None]:
    """Convert typed readiness features into setup_engine top-level fields."""
    return {
        "distance_to_pivot_pct": features.distance_to_pivot_pct,
        "atr14_pct": features.atr14_pct,
        "atr14_pct_trend": features.atr14_pct_trend,
        "bb_width_pct": features.bb_width_pct,
        "bb_width_pctile_252": features.bb_width_pctile_252,
        "volume_vs_50d": features.volume_vs_50d,
        "rs": features.rs,
        "rs_line_new_high": features.rs_line_new_high,
        "rs_line_blue_dot": features.rs_line_blue_dot,
        "rs_vs_spy_65d": features.rs_vs_spy_65d,
        "rs_vs_spy_trend_20d": features.rs_vs_spy_trend_20d,
        "bb_squeeze": features.bb_squeeze,
        "quiet_days_10d": features.quiet_days_10d,
        "up_down_volume_ratio_10d": features.up_down_volume_ratio_10d,
    }

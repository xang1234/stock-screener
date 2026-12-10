"""Shared technical utilities for Setup Engine pattern math.

All helpers are pure, deterministic, and assume chronological input
(oldest row first, newest row last).
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from app.services.market_calendar_service import (
    CalendarCoverageExpired,
    MarketCalendarService,
)


def _require_datetime_index(df: pd.DataFrame) -> None:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex")


def _resolve_column(df: pd.DataFrame, preferred: str, fallback: str) -> str:
    if preferred in df.columns:
        return preferred
    if fallback in df.columns:
        return fallback
    raise KeyError(f"Missing required column '{preferred}'/'{fallback}'")


def resample_ohlcv(
    df: pd.DataFrame,
    *,
    rule: str = "W-FRI",
    exclude_incomplete_last_period: bool = False,
    exchange: str = "NYSE",
    market: str | None = None,
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
) -> pd.DataFrame:
    """Resample OHLCV bars using first/max/min/last/sum aggregation."""
    _require_datetime_index(df)
    ordered = df if df.index.is_monotonic_increasing else df.sort_index()

    o = _resolve_column(ordered, open_col, open_col.lower())
    h = _resolve_column(ordered, high_col, high_col.lower())
    l = _resolve_column(ordered, low_col, low_col.lower())
    c = _resolve_column(ordered, close_col, close_col.lower())
    v = _resolve_column(ordered, volume_col, volume_col.lower())

    out = _resample_weekly_numpy(ordered, (o, h, l, c, v), rule)
    if out is None:
        out = (
            ordered[[o, h, l, c, v]]
            .resample(rule)
            .agg({
                o: "first",
                h: "max",
                l: "min",
                c: "last",
                v: "sum",
            })
            .dropna(subset=[c])
        )
    if exclude_incomplete_last_period and has_incomplete_last_period(
        ordered.index,
        rule=rule,
        exchange=exchange,
        market=market,
    ):
        out = out.iloc[:-1]
    return out


_WEEK_ANCHORS = {
    f"W-{day}": weekday
    for weekday, day in enumerate(("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"))
}


def _resample_weekly_numpy(
    ordered: pd.DataFrame, columns: tuple[str, str, str, str, str], rule: str
) -> pd.DataFrame | None:
    """``resample(rule).agg(first/max/min/last/sum).dropna(subset=[close])`` in NumPy.

    Only for anchored weekly rules on a sorted, tz-naive, NaT-free index with
    float64 prices and float64/int64 volume; None sends anything else to pandas.
    """
    anchor = _WEEK_ANCHORS.get(rule)
    index = ordered.index
    if anchor is None or len(index) == 0 or index.tz is not None or index.hasnans:
        return None
    if not ordered.columns.is_unique:
        return None
    series = [ordered[col] for col in columns]
    if any(s.dtype != np.float64 for s in series[:4]) or series[4].dtype not in (
        np.float64,
        np.int64,
    ):
        return None
    o, h, l, c, v = (s.to_numpy() for s in series)

    # Each bar belongs to the week ending on the first anchor day on or after
    # its date (pandas' closed="right", label="right"); 1970-01-01 is a Thursday.
    days = index.to_numpy().astype("datetime64[D]").astype(np.int64)
    label_days = days + (anchor - (days + 3)) % 7
    starts = np.flatnonzero(np.r_[True, label_days[1:] != label_days[:-1]])

    positions = np.arange(len(days))

    def first(values: np.ndarray) -> np.ndarray:
        valid = np.minimum.reduceat(np.where(np.isnan(values), len(values), positions), starts)
        return np.append(values, np.nan)[valid]

    def last(values: np.ndarray) -> np.ndarray:
        valid = np.maximum.reduceat(np.where(np.isnan(values), -1, positions), starts)
        return np.append(values, np.nan)[valid]

    close = last(c)
    keep = ~np.isnan(close)
    week_numbers = (label_days[starts] - label_days[0]) // 7
    labels = _weekly_labels(
        int(label_days[0]), int(week_numbers[-1]) + 1, rule, index.unit, index.name
    )
    if keep.all() and len(labels) == len(starts):
        labels = labels.copy()  # the cached index stays unshared
    else:
        # dropna(subset=[close]) takes the kept rows of the full weekly range;
        # take() derives the same freq from them as that path does.
        labels = labels.take(week_numbers[keep])
    volume = (
        np.add.reduceat(v, starts) if v.dtype == np.int64 else _kahan_sum_reduceat(v, starts)
    )
    out = pd.DataFrame(
        {
            columns[0]: first(o)[keep],
            columns[1]: np.fmax.reduceat(h, starts)[keep],
            columns[2]: np.fmin.reduceat(l, starts)[keep],
            columns[3]: close[keep],
            columns[4]: volume[keep],
        },
        index=labels,
    )
    out.columns.name = ordered.columns.name
    return out


@lru_cache(maxsize=512)
def _weekly_labels(
    first_day: int, periods: int, rule: str, unit: str, name
) -> pd.DatetimeIndex:
    """Every ``rule`` label from ``first_day`` on, as resample builds them.

    A weekly date_range steps one week at a time in Python (~1ms for two
    years), and nearly every symbol in a scan shares one range.
    """
    return pd.date_range(
        pd.Timestamp(first_day, unit="D"), periods=periods, freq=rule, unit=unit, name=name
    )


def _kahan_sum_reduceat(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """NaN-skipping per-bucket sum with the Kahan compensation pandas' groupby sum uses."""
    sizes = np.diff(np.append(starts, len(values)))
    total = np.zeros(len(starts))
    compensation = np.zeros(len(starts))
    for offset in range(int(sizes.max())):
        buckets = np.flatnonzero(sizes > offset)
        value = values[starts[buckets] + offset]
        present = ~np.isnan(value)
        buckets, value = buckets[present], value[present]
        y = value - compensation[buckets]
        t = total[buckets] + y
        with np.errstate(invalid="ignore"):
            error = (t - total[buckets]) - y
        # An infinite value leaves NaN compensation; pandas resets it to 0.
        compensation[buckets] = np.where(np.isnan(error), 0.0, error)
        total[buckets] = t
    return total


def has_incomplete_last_period(
    index: pd.DatetimeIndex,
    *,
    rule: str,
    exchange: str = "NYSE",
    market: str | None = None,
) -> bool:
    """Return True when latest bar is before the last scheduled session in period.

    Weekly sessions come from ``market``'s calendar when given, else ``exchange``'s.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    if len(index) == 0:
        return False

    last_day = _to_naive_wall_time(index).max().normalize()

    # Calendar-aware path for weekly bars prevents false "incomplete" flags on
    # holiday-shortened weeks where Friday has no trading session.
    if str(rule).startswith("W-"):
        sessions = _sessions_in_period(last_day, rule, exchange, market)
        if sessions:
            return last_day < sessions[-1]

    # Without a schedule, the period's last calendar day is the one to reach.
    return last_day < last_day.to_period(rule).end_time.normalize()


def scheduled_sessions_in_period(
    index: pd.DatetimeIndex,
    *,
    rule: str = "W-FRI",
    exchange: str = "NYSE",
    market: str | None = None,
) -> int | None:
    """Scheduled sessions in the period holding the latest bar; None when unknown.

    Sessions come from ``market``'s calendar when given, else ``exchange``'s.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    if len(index) == 0:
        return None
    last_day = _to_naive_wall_time(index).max().normalize()
    return len(_sessions_in_period(last_day, rule, exchange, market)) or None


def _sessions_in_period(
    day: pd.Timestamp,
    rule: str,
    exchange: str,
    market: str | None,
) -> tuple[pd.Timestamp, ...]:
    period = day.to_period(rule)
    normalized_market = (market or "").strip().upper() or None
    return _scheduled_sessions(
        str(exchange).strip().upper(),
        normalized_market,
        period.start_time.date(),
        period.end_time.date(),
    )


@lru_cache(maxsize=256)
def _scheduled_sessions(
    exchange: str,
    market: str | None,
    start: date,
    end: date,
) -> tuple[pd.Timestamp, ...]:
    """Scheduled sessions in ``[start, end]``; empty when the calendar has none.

    Every symbol in a scan asks about the same week, and building a schedule
    costs ~5ms, so the answer is memoized per (calendar, period).
    """
    if market:
        try:
            days = _market_calendar().trading_days(market, start, end)
        except CalendarCoverageExpired:
            # A period past the market's verified calendar (e.g. the week
            # spanning New Year before next year's manifest ships) is unknown.
            return ()
        return tuple(pd.Timestamp(day) for day in days)
    schedule = _get_exchange_calendar(exchange).schedule(
        start_date=start.isoformat(),
        end_date=end.isoformat(),
    )
    return tuple(_to_naive_wall_time(pd.DatetimeIndex(schedule.index)).normalize())


@lru_cache(maxsize=1)
def _market_calendar() -> MarketCalendarService:
    return MarketCalendarService(use_shared_cache=False)


@lru_cache(maxsize=4)
def _get_exchange_calendar(exchange: str):
    exchange_name = str(exchange).upper()
    try:
        return mcal.get_calendar(exchange_name)
    except Exception as exc:
        raise ValueError(f"Unsupported exchange calendar: {exchange}") from exc


def _to_naive_wall_time(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Drop the timezone but keep each bar's local date (its session day)."""
    if index.tz is None:
        return index
    return index.tz_localize(None)


def true_range(
    high: pd.Series,
    low: pd.Series,
    previous_close: pd.Series,
) -> pd.Series:
    """Compute True Range from high/low and previous close.

    ``fmax`` skips NaN like a row-wise ``max``, so the first bar (no previous
    close) takes ``high - low``. Converting aligned operands to float arrays
    ensures nullable ``Float64`` inputs map ``pd.NA`` to ``np.nan`` rather than
    propagating the missing mask.
    """
    if high.index.equals(low.index) and high.index.equals(previous_close.index):
        h = high.to_numpy(dtype=float, na_value=np.nan)
        l = low.to_numpy(dtype=float, na_value=np.nan)
        pc = previous_close.to_numpy(dtype=float, na_value=np.nan)
        out = np.fmax(np.fmax(h - l, np.abs(h - pc)), np.abs(l - pc))
        return pd.Series(out, index=high.index)
    high_low = high - low
    high_prev = (high - previous_close).abs()
    low_prev = (low - previous_close).abs()
    high_low, high_prev = high_low.align(high_prev)
    high_low, low_prev = high_low.align(low_prev)
    high_prev = high_prev.reindex(high_low.index)
    out = np.fmax(
        np.fmax(
            high_low.to_numpy(dtype=float, na_value=np.nan),
            high_prev.to_numpy(dtype=float, na_value=np.nan),
        ),
        low_prev.to_numpy(dtype=float, na_value=np.nan),
    )
    return pd.Series(out, index=high_low.index)


def true_range_from_ohlc(
    df: pd.DataFrame,
    *,
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
) -> pd.Series:
    """Compute True Range from an OHLC dataframe."""
    h = _resolve_column(df, high_col, high_col.lower())
    l = _resolve_column(df, low_col, low_col.lower())
    c = _resolve_column(df, close_col, close_col.lower())

    prev_close = df[c].shift(1)
    return true_range(df[h], df[l], prev_close)


def true_range_percent(
    df: pd.DataFrame,
    *,
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
) -> pd.Series:
    """Compute true range as percentage of previous close."""
    tr = true_range_from_ohlc(
        df,
        high_col=high_col,
        low_col=low_col,
        close_col=close_col,
    )
    c = _resolve_column(df, close_col, close_col.lower())
    prev_close = df[c].shift(1).replace(0, np.nan)
    return (tr / prev_close.abs()) * 100.0


def average_true_range(
    df: pd.DataFrame,
    *,
    period: int = 14,
    method: Literal["wilder", "sma"] = "wilder",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
) -> pd.Series:
    """Compute ATR using Wilder EMA or simple moving average."""
    if period < 1:
        raise ValueError("period must be >= 1")

    tr = true_range_from_ohlc(
        df,
        high_col=high_col,
        low_col=low_col,
        close_col=close_col,
    )
    return atr_from_true_range(tr, period=period, method=method)


def atr_from_true_range(
    tr: pd.Series,
    *,
    period: int = 14,
    method: Literal["wilder", "sma"] = "wilder",
) -> pd.Series:
    """Smooth a True Range series into ATR (Wilder EMA or simple moving average)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    if method == "wilder":
        return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    if method == "sma":
        return tr.rolling(window=period, min_periods=period).mean()
    raise ValueError("method must be 'wilder' or 'sma'")


def bollinger_bands(
    close: pd.Series,
    *,
    window: int = 20,
    stddev: float = 2.0,
) -> pd.DataFrame:
    """Return Bollinger bands (middle/upper/lower)."""
    if window < 2:
        raise ValueError("window must be >= 2")
    if stddev <= 0:
        raise ValueError("stddev must be > 0")

    middle = close.rolling(window=window, min_periods=window).mean()
    sigma = close.rolling(window=window, min_periods=window).std(ddof=0)
    upper = middle + stddev * sigma
    lower = middle - stddev * sigma

    return pd.DataFrame(
        {
            "middle": middle,
            "upper": upper,
            "lower": lower,
        },
        index=close.index,
    )


def bollinger_band_width_percent(
    close: pd.Series,
    *,
    window: int = 20,
    stddev: float = 2.0,
) -> pd.Series:
    """Compute Bollinger band width as percent of middle band."""
    bands = bollinger_bands(close, window=window, stddev=stddev)
    middle = bands["middle"].replace(0, np.nan)
    return ((bands["upper"] - bands["lower"]) / middle.abs()) * 100.0


def rolling_linear_regression(
    series: pd.Series,
    *,
    window: int,
) -> pd.DataFrame:
    """Vectorized rolling OLS regression over equally spaced x=[0..window-1]."""
    if window < 2:
        raise ValueError("window must be >= 2")

    values = series.to_numpy(dtype=float)
    n = len(values)
    slopes = np.full(n, np.nan)
    intercepts = np.full(n, np.nan)
    r2_values = np.full(n, np.nan)
    if n < window:
        return pd.DataFrame(
            {"slope": slopes, "intercept": intercepts, "r2": r2_values},
            index=series.index,
        )

    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    nan_mask = np.isnan(windows).any(axis=1)
    valid_idx = np.where(~nan_mask)[0]

    if valid_idx.size > 0:
        w = windows[valid_idx]
        x, x_mean, y_mean, slopes_valid = _ols_slopes(w)
        intercepts_valid = y_mean[:, 0] - slopes_valid * x_mean

        y_hat = intercepts_valid[:, None] + slopes_valid[:, None] * x[None, :]
        ss_res = np.sum((w - y_hat) ** 2, axis=1)
        ss_tot = np.sum((w - y_mean) ** 2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            r2_valid = 1.0 - (ss_res / ss_tot)
            r2_valid = np.where(ss_tot == 0, np.nan, r2_valid)

        out_idx = valid_idx + window - 1
        slopes[out_idx] = slopes_valid
        intercepts[out_idx] = intercepts_valid
        r2_values[out_idx] = r2_valid

    return pd.DataFrame(
        {"slope": slopes, "intercept": intercepts, "r2": r2_values},
        index=series.index,
    )


def _ols_slopes(
    windows: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """OLS slope of each row of ``windows`` against x=[0..window-1].

    Returns (x, x_mean, row means, slopes) so callers can derive the intercept.
    """
    x = np.arange(windows.shape[1], dtype=float)
    x_mean = x.mean()
    x_centered = x - x_mean
    denom = np.sum(x_centered * x_centered)

    y_mean = windows.mean(axis=1, keepdims=True)
    y_centered = windows - y_mean
    return x, x_mean, y_mean, np.sum(y_centered * x_centered, axis=1) / denom


def _last_full_window_end(values: np.ndarray, window: int) -> int | None:
    """End (exclusive) of the newest run of ``window`` non-NaN values, or None."""
    end = len(values)
    for nan_at in np.flatnonzero(np.isnan(values))[::-1]:
        if end - nan_at - 1 >= window:
            break
        end = int(nan_at)
    return end if end >= window else None


def rolling_slope(series: pd.Series, *, window: int) -> pd.Series:
    """Convenience wrapper: rolling regression slope only."""
    return rolling_linear_regression(series, window=window)["slope"]


def last_ols_slope(series: pd.Series, *, window: int) -> float | None:
    """Last non-NaN value of ``rolling_slope(series, window)``, fitting one window."""
    if window < 2:
        raise ValueError("window must be >= 2")
    values = series.to_numpy(dtype=float)
    end = _last_full_window_end(values, window)
    if end is None:
        return None
    slope = _ols_slopes(values[end - window : end][None, :])[3][0]
    if np.isnan(slope):
        # Only infinite inputs make a NaN-free window's slope NaN; scan them all.
        valid = rolling_slope(series, window=window).dropna()
        return None if valid.empty else float(valid.iloc[-1])
    return float(slope)


def rolling_percentile_rank(series: pd.Series, *, window: int) -> pd.Series:
    """Percentile rank of the latest value within each rolling window (0..100)."""
    if window < 1:
        raise ValueError("window must be >= 1")

    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) < window:
        return pd.Series(out, index=series.index, name=series.name)

    windows = np.lib.stride_tricks.sliding_window_view(values, window)
    nan_mask = np.isnan(windows).any(axis=1)
    valid_idx = np.where(~nan_mask)[0]

    if valid_idx.size > 0:
        valid_windows = windows[valid_idx]
        latest = valid_windows[:, -1][:, None]
        rank_pct = (valid_windows <= latest).sum(axis=1) / float(window) * 100.0
        out[valid_idx + window - 1] = rank_pct

    return pd.Series(out, index=series.index, name=series.name)


def last_percentile_rank(series: pd.Series, *, window: int) -> float | None:
    """Last non-NaN value of ``rolling_percentile_rank(series, window)``."""
    if window < 1:
        raise ValueError("window must be >= 1")
    values = series.to_numpy(dtype=float)
    end = _last_full_window_end(values, window)
    if end is None:
        return None
    tail = values[end - window : end]
    return float((tail <= tail[-1]).sum() / float(window) * 100.0)


_NEW_HIGH_EPS = 1e-12


def at_new_high(series: pd.Series, *, window: int) -> bool:
    """True when the last valid value is at its trailing-``window`` maximum."""
    tail = series.dropna().tail(window)
    if tail.empty:
        return False
    return bool(tail.iloc[-1] >= tail.max() - _NEW_HIGH_EPS)


def rolling_at_new_high(series: pd.Series, *, window: int) -> pd.Series:
    """Per-element boolean: each value is at its trailing-``window`` running max."""
    roll_max = series.rolling(window=window, min_periods=1).max()
    return series >= (roll_max - _NEW_HIGH_EPS)


def detect_swings(
    highs: pd.Series,
    lows: pd.Series,
    *,
    left: int = 2,
    right: int = 2,
) -> pd.DataFrame:
    """Detect strict local swing highs/lows using centered windows."""
    if left < 1 or right < 1:
        raise ValueError("left and right must be >= 1")
    if len(highs) != len(lows):
        raise ValueError("highs and lows must have identical length")

    n = len(highs)
    swing_high = np.zeros(n, dtype=bool)
    swing_low = np.zeros(n, dtype=bool)

    window = left + right + 1
    if n >= window:
        high_windows = np.lib.stride_tricks.sliding_window_view(
            highs.to_numpy(dtype=float),
            window,
        )
        low_windows = np.lib.stride_tricks.sliding_window_view(
            lows.to_numpy(dtype=float),
            window,
        )

        center_high = high_windows[:, left]
        center_low = low_windows[:, left]

        left_high = high_windows[:, :left].max(axis=1)
        right_high = high_windows[:, left + 1 :].max(axis=1)
        left_low = low_windows[:, :left].min(axis=1)
        right_low = low_windows[:, left + 1 :].min(axis=1)

        is_high = (center_high > left_high) & (center_high > right_high)
        is_low = (center_low < left_low) & (center_low < right_low)

        idx = np.arange(left, n - right)
        swing_high[idx] = is_high
        swing_low[idx] = is_low

    return pd.DataFrame(
        {
            "swing_high": swing_high,
            "swing_low": swing_low,
        },
        index=highs.index,
    )

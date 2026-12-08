"""RS-line facts computed from cached closes."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.analysis.patterns.rs_line import blue_dot_series, compute_rs_line
from app.api.v1._price_history import window_cutoff


def _pct_change(value: float, base: float) -> float | None:
    if base <= 0:
        return None
    return round((float(value) / float(base) - 1) * 100, 2)


def _session_date_series(series: pd.Series) -> pd.Series:
    """Normalize positive close bars onto timezone-naive local session dates.

    Redis benchmark frames keep the exchange timezone while database price bars
    are timezone-naive. Stripping tz without converting to UTC preserves local
    session dates (including UTC+ markets such as HK and JP) so reindex aligns.
    """
    values = series.astype(float)
    values = values[values > 0]
    if values.empty:
        return values
    if isinstance(values.index, pd.DatetimeIndex):
        index = values.index.tz_localize(None) if values.index.tz is not None else values.index
    else:
        index = pd.DatetimeIndex([pd.Timestamp(ts).replace(tzinfo=None) for ts in values.index])
    normalized = values.copy()
    normalized.index = index.normalize()
    return normalized[~normalized.index.duplicated(keep="last")]


def summarize_rs_line(stock_close: pd.Series, benchmark_close: pd.Series, days: int) -> dict[str, Any] | None:
    """Compact RS-line facts for the last ``days``, or None when no session aligns.

    Same series as the /stocks/{symbol}/rs-line chart: the RS line is normalized
    and blue dots are detected over the whole cached history (a 252-session
    lookback needs more than the period), then both are trimmed to the period.
    Non-positive cached closes are excluded and indexes are normalized to local
    session dates so mixed Redis/DB cache frames align cleanly.
    """
    positive_close = _session_date_series(stock_close)
    positive_benchmark = _session_date_series(benchmark_close)
    if positive_close.empty or positive_benchmark.empty:
        return None
    rs_full = compute_rs_line(positive_close, positive_benchmark, normalize=True)
    blue_full = blue_dot_series(positive_close, positive_benchmark)
    cutoff = window_cutoff(rs_full.index, days)
    window = pd.DataFrame({"close": positive_close, "rs": rs_full})
    window = window[window.index >= cutoff].dropna()
    if window.empty:
        return None

    close, rs = window["close"], window["rs"]
    blue_dates = [ts.strftime("%Y-%m-%d") for ts in blue_full[(blue_full.index >= cutoff) & blue_full].index]
    return {
        "as_of_date": window.index[-1].strftime("%Y-%m-%d"),
        "start_date": window.index[0].strftime("%Y-%m-%d"),
        "bars": len(window),
        "price": {
            "latest_close": round(float(close.iloc[-1]), 2),
            "period_return_pct": _pct_change(close.iloc[-1], close.iloc[0]),
            "period_high": round(float(close.max()), 2),
            "period_low": round(float(close.min()), 2),
            "distance_from_period_high_pct": _pct_change(close.iloc[-1], close.max()),
        },
        "rs_line": {
            "latest": round(float(rs.iloc[-1]), 4),
            "period_change_pct": _pct_change(rs.iloc[-1], rs.iloc[0]),
            "period_high": round(float(rs.max()), 4),
            "period_low": round(float(rs.min()), 4),
            "at_period_high": bool(rs.iloc[-1] >= rs.max()),
            "distance_from_high_pct": _pct_change(rs.iloc[-1], rs.max()),
        },
        "blue_dots": {
            "count": len(blue_dates),
            "latest_date": blue_dates[-1] if blue_dates else None,
            "recent_dates": blue_dates[-10:],
        },
        "recent_points": [
            {"date": ts.strftime("%Y-%m-%d"), "close": round(float(c), 2), "rs_line": round(float(r), 4)}
            for ts, c, r in window.tail(10).itertuples()
        ],
    }

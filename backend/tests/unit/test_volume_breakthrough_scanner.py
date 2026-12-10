"""VolumeBreakthroughScanner measures its highs over the whole 5y volume history.

Scans hand it a 2y frame plus the older volume (StockData.prior_volume); it
must score exactly as it scores the full 5y frame.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.scanners.base_screener import StockData
from app.scanners.volume_breakthrough_scanner import VolumeBreakthroughScanner


def test_a_mature_stocks_since_ipo_high_covers_its_whole_history():
    # Five years of 1M-share days, a 10M spike early on, and 5M today. The
    # IPO was long before the history starts, so no bar is a stabilization
    # day and the early spike stays in the since-IPO window.
    bars = 1300
    volume = np.full(bars, 1_000_000.0)
    volume[50] = 10_000_000.0
    volume[-1] = 5_000_000.0
    close = np.full(bars, 50.0)
    data = StockData(
        symbol="OLD",
        market="US",
        price_data=pd.DataFrame(
            {"Open": close, "High": close, "Low": close, "Close": close, "Volume": volume},
            index=pd.bdate_range(end="2026-10-16", periods=bars),
        ),
        benchmark_data=pd.DataFrame(),
        fundamentals={"ipo_date": date(2000, 1, 3)},
    )

    result = VolumeBreakthroughScanner().scan_stock("OLD", data)

    assert result.details["since_ipo_high_volume"] == 10_000_000
    assert result.details["is_since_ipo_high"] is False
    assert result.details["is_one_year_high"] is True


# ── 2y scan frames plus prior_volume score as the full 5y history did ────

_END = "2026-12-09"
_TWO_YEARS_AGO = pd.Timestamp(_END) - pd.Timedelta(days=730)


def _history(bars: int, spikes=(), dtype="int64") -> pd.DataFrame:
    volume = np.full(bars, 1_000_000, dtype=dtype)
    for position, value in spikes:
        volume[position] = value
    close = np.full(bars, 50.0)
    return pd.DataFrame(
        {"Open": close, "High": close, "Low": close, "Close": close, "Volume": volume},
        index=pd.bdate_range(end=_END, periods=bars, name="Date"),
    )


def _bar_date(full: pd.DataFrame, position: int) -> date:
    return full.index[position].date()


def _suspended() -> pd.DataFrame:
    # Trading stopped for most of the last two years: 150 recent bars, 700 older ones.
    full = _history(1256, spikes=[(400, 7_000_000), (-3, 6_000_000)])
    return pd.concat([full.iloc[:700], full.iloc[-150:]])


def _nan_volumes() -> pd.DataFrame:
    full = _history(1256, spikes=[(-2, 8_000_000)], dtype="float64")
    full.iloc[[10, 400, 900], full.columns.get_loc("Volume")] = np.nan
    return full


_IPO_LONG_AGO = {"ipo_date": date(2000, 1, 3)}
_CASES = {
    # A peak in the older bars blocks the five-year high; the one-year high still breaks.
    "older_peak_blocks_five_year_high": lambda: (_history(1256, [(100, 9_000_000), (-1, 5_000_000)]), _IPO_LONG_AGO),
    "five_year_high_today": lambda: (_history(1256, [(100, 4_000_000), (-1, 9_000_000)]), _IPO_LONG_AGO),
    **{
        f"breakthrough_{days}_days_ago": (
            lambda days=days: (_history(1256, [(300, 4_000_000), (-1 - days, 9_000_000)]), _IPO_LONG_AGO)
        )
        for days in range(5)
    },
    # More than 1261 bars: the 1260-bar window starts inside the older bars and drops a peak.
    "five_year_window_cuts_into_older_bars": lambda: (_history(1300, [(30, 9_000_000), (-1, 5_000_000)]), _IPO_LONG_AGO),
    # No IPO date: since-IPO skips the first tenth of all bars, older ones included.
    "no_ipo_date_skips_the_first_tenth": lambda: (_history(1256, [(50, 9_000_000), (-1, 5_000_000)]), None),
    "ipo_inside_the_older_bars": lambda: (
        (full := _history(1256, [(200, 9_000_000), (-1, 5_000_000)])),
        {"ipo_date": _bar_date(full, 250)},
    ),
    "first_trade_date_epoch": lambda: (_history(1256, [(150, 9_000_000), (-1, 5_000_000)]), {"first_trade_date": 1_640_000_000}),
    "young_ipo_under_two_years": lambda: (
        (full := _history(400, [(-2, 9_000_000)])),
        {"ipo_date": _bar_date(full, 0)},
    ),
    "suspended_for_most_of_two_years": lambda: (_suspended(), None),
    "nan_volumes": lambda: (_nan_volumes(), None),
}


def _scan(price_data: pd.DataFrame, fundamentals, prior_volume=None):
    data = StockData(
        symbol="X",
        market="US",
        price_data=price_data,
        benchmark_data=pd.DataFrame(),
        fundamentals=fundamentals,
        prior_volume=prior_volume,
    )
    return VolumeBreakthroughScanner().scan_stock("X", data)


def _split_at_two_years(full: pd.DataFrame):
    recent = full[full.index >= _TWO_YEARS_AGO]
    older = full.loc[full.index < _TWO_YEARS_AGO, "Volume"]
    return recent, (older if len(older) else None)


@pytest.mark.parametrize("name", sorted(_CASES))
def test_two_year_frame_with_prior_volume_scores_like_the_full_history(name):
    full, fundamentals = _CASES[name]()
    recent, older = _split_at_two_years(full)

    whole = _scan(full, fundamentals)
    parts = _scan(recent, fundamentals, prior_volume=older)

    assert (older is None) == (name == "young_ipo_under_two_years")
    # repr compares floats bit for bit and treats NaN as equal to itself.
    assert repr((parts.score, parts.passes, parts.rating, parts.breakdown, parts.details)) == repr(
        (whole.score, whole.passes, whole.rating, whole.breakdown, whole.details)
    )


def test_an_older_peak_still_counts_toward_the_five_year_high():
    full, fundamentals = _CASES["older_peak_blocks_five_year_high"]()
    recent, older = _split_at_two_years(full)

    result = _scan(recent, fundamentals, prior_volume=older)

    assert result.details["five_year_high_volume"] == 9_000_000
    assert result.details["is_five_year_high"] is False
    assert result.details["is_one_year_high"] is True


def test_breakthrough_day_is_reported_from_the_two_year_frame():
    full, fundamentals = _CASES["breakthrough_3_days_ago"]()
    recent, older = _split_at_two_years(full)

    result = _scan(recent, fundamentals, prior_volume=older)

    assert result.details["days_ago"] == 3
    assert result.details["is_five_year_high"] is True


def test_an_empty_prior_volume_reads_like_none():
    full, fundamentals = _CASES["young_ipo_under_two_years"]()

    with_empty = _scan(full, fundamentals, prior_volume=pd.Series(dtype="float64"))
    without = _scan(full, fundamentals)

    assert repr((with_empty.score, with_empty.rating, with_empty.details)) == repr(
        (without.score, without.rating, without.details)
    )


def test_a_failed_older_volume_read_is_not_scored_as_a_five_year_high():
    full, fundamentals = _CASES["five_year_high_today"]()
    recent, _ = _split_at_two_years(full)
    data = StockData(
        symbol="X",
        market="US",
        price_data=recent,
        benchmark_data=pd.DataFrame(),
        fundamentals=fundamentals,
        fetch_errors={"prior_volume": "database unavailable"},
    )

    result = VolumeBreakthroughScanner().scan_stock("X", data)

    assert result.rating == "Insufficient Data"
    assert result.passes is False

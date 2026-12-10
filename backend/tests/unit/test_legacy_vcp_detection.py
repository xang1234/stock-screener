"""Legacy VCP detector on a synthetic base with known contractions.

Callers pass prices and volumes most recent first. The base below has four
pullbacks from equal 100 highs, 40% then 25%, 15% and 8%, so each depth is
the same whichever peak it is measured from.
"""

import numpy as np
import pandas as pd
import pytest

from app.analysis.patterns.legacy_vcp_detection import VCPDetector

_PEAK_DAYS = [10, 50, 80, 104, 120]


def _closes(tail_close: float) -> pd.Series:
    days = [0, 10, 30, 50, 65, 80, 92, 104, 112, 120, 150]
    closes = [80, 100, 60, 100, 75, 100, 85, 100, 92, 100, tail_close]
    return pd.Series(np.interp(np.arange(151), days, closes))


def _volumes(per_base: list[float]) -> pd.Series:
    volume = np.full(151, per_base[-1])
    for start, end, level in zip([0, *_PEAK_DAYS[1:-1]], _PEAK_DAYS[1:], per_base):
        volume[start:end] = level
    return pd.Series(volume)


def _detect(closes: pd.Series, volumes: pd.Series) -> dict:
    return VCPDetector().detect_vcp(
        closes.iloc[::-1].reset_index(drop=True),
        volumes.iloc[::-1].reset_index(drop=True),
    )


DRYING_UP = [2_000_000, 1_500_000, 1_100_000, 800_000]


def test_volume_drying_up_across_bases_is_contraction():
    result = _detect(_closes(98), _volumes(DRYING_UP))

    assert result["contracting_volume"]
    assert result["volume_score"] > 0


def test_volume_rising_across_bases_is_not_contraction():
    result = _detect(_closes(98), _volumes(DRYING_UP[::-1]))

    assert not result["contracting_volume"]
    assert result["volume_score"] == 0


def test_only_the_oldest_pullback_gets_the_wider_depth_allowance():
    result = _detect(_closes(98), _volumes(DRYING_UP))

    assert result["num_bases"] == 4
    assert result["bases_depth"] == pytest.approx([40, 25, 15, 8])
    assert result["contracting_depth"]
    assert result["vcp_detected"]


def test_price_just_below_pivot_is_ready_for_breakout():
    pivot_info = _detect(_closes(98), _volumes(DRYING_UP))["pivot_info"]

    assert pivot_info["pivot"] == 100
    assert pivot_info["ready_for_breakout"]


def test_price_far_above_pivot_is_not_ready_for_breakout():
    pivot_info = _detect(_closes(150), _volumes(DRYING_UP))["pivot_info"]

    assert pivot_info["pivot"] == 100
    assert not pivot_info["ready_for_breakout"]


def test_rising_peaks_include_newest_peak_in_pivot_and_recent_high():
    days = [0, 10, 30, 50, 65, 80, 92, 104, 112, 120, 150]
    pullback_below_new_high = pd.Series(
        np.interp(np.arange(151), days, [80, 100, 60, 100, 75, 100, 85, 100, 92, 120, 105])
    )
    result = _detect(pullback_below_new_high, _volumes(DRYING_UP))

    assert result["pivot_info"]["pivot"] == 120
    assert result["recent_high"] == 120
    assert not result["tight_near_highs"]
    assert not result["pivot_info"]["ready_for_breakout"]
    assert not result["vcp_detected"]

    near_new_high = pd.Series(
        np.interp(np.arange(151), days, [80, 100, 60, 102, 76, 104, 88, 106, 97, 120, 119])
    )
    ready_result = _detect(near_new_high, _volumes(DRYING_UP))

    assert ready_result["pivot_info"]["pivot"] == 120
    assert ready_result["pivot_info"]["ready_for_breakout"]


def test_readiness_band_measures_distance_against_pivot():
    assert _detect(_closes(97.0), _volumes(DRYING_UP))["pivot_info"]["ready_for_breakout"]
    assert not _detect(_closes(105.1), _volumes(DRYING_UP))["pivot_info"]["ready_for_breakout"]


def _reference_peaks(values: np.ndarray, order: int = 4) -> list[int]:
    return [
        i
        for i in range(order, len(values) - order)
        if values[i] > np.max(values[i - order:i]) and values[i] > np.max(values[i + 1:i + order + 1])
    ]


@pytest.mark.parametrize("length", [0, 8, 9, 150, 400])
@pytest.mark.parametrize("gap_rate", [0.0, 0.05])
def test_find_peaks_matches_the_neighbour_loop(length, gap_rate):
    rng = np.random.default_rng(length)
    values = 100.0 + np.cumsum(rng.normal(0.0, 1.0, length))
    values[rng.random(length) < gap_rate] = np.nan

    assert VCPDetector()._find_peaks(pd.Series(values)) == _reference_peaks(values)

"""NR7/Inside-Day trigger detector entrypoint.

Expected input orientation:
- Daily bars in chronological order.
- Trigger bars are evaluated on completed bars only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from app.analysis.patterns.config import SetupEngineParameters
from app.analysis.patterns.detectors.base import (
    PatternDetector,
    PatternDetectorInput,
    PatternDetectorResult,
)
from app.analysis.patterns.models import PatternCandidateModel
from app.analysis.patterns.normalization import normalize_detector_input_ohlcv

_NR7_LOOKBACK_BARS = 7
_VOLUME_LOOKBACK_BARS = 20
_MAX_TRIGGER_CANDIDATES = 5
_RECENT_TRIGGER_BARS = 20
_TRIGGER_RANGE_REFERENCE_PCT = 4.0
_VOLUME_NEUTRAL_RATIO = 1.05


@dataclass(frozen=True)
class _TriggerSignal:
    idx: int
    trigger_subtype: str
    trigger_is_nr7: bool
    trigger_is_inside_day: bool
    trigger_high: float
    trigger_low: float
    trigger_range_points: float
    trigger_range_pct: float
    range_min_7d_points: float
    range_rank_7d: int
    trigger_volume: float
    volume_mean_20d: float
    volume_ratio_20d: float
    ema21_trigger: float | None
    close_above_ema21: bool
    recency_bars: int
    score: float


class NR7InsideDayDetector(PatternDetector):
    """Compile-safe entrypoint for trigger-family detection."""

    name = "nr7_inside_day"

    def detect(
        self,
        detector_input: PatternDetectorInput,
        parameters: SetupEngineParameters,
    ) -> PatternDetectorResult:
        del parameters
        normalized = normalize_detector_input_ohlcv(
            features=detector_input.features,
            timeframe="daily",
            min_bars=_NR7_LOOKBACK_BARS,
            feature_key="daily_ohlcv",
            fallback_bar_count=detector_input.daily_bars,
        )
        if not normalized.prerequisites_ok:
            return PatternDetectorResult.insufficient_data(
                self.name, normalized=normalized
            )

        if normalized.frame is None:
            return PatternDetectorResult.insufficient_data(
                self.name,
                failed_checks=("missing_daily_ohlcv_for_nr7_inside_day",),
                warnings=normalized.warnings,
            )

        frame = normalized.frame
        signals = _top_trigger_signals(frame)
        if not signals:
            return PatternDetectorResult.no_detection(
                self.name,
                failed_checks=("nr7_inside_day_trigger_not_found",),
                warnings=normalized.warnings,
            )

        last_close = float(frame["Close"].iat[-1])
        candidates: list[PatternCandidateModel] = []
        for rank, signal in enumerate(signals, start=1):
            recency_component = max(
                0.0, 1.0 - (signal.recency_bars / _RECENT_TRIGGER_BARS)
            )
            confidence = min(0.78, max(0.05, 0.20 + signal.score * 0.55))
            quality_score = min(65.0, max(0.0, 20.0 + signal.score * 55.0))
            readiness_score = min(
                70.0,
                max(
                    0.0,
                    24.0
                    + (recency_component * 22.0)
                    + (8.0 if signal.trigger_subtype == "nr7_inside_day" else 4.0)
                    + (4.0 if signal.close_above_ema21 else 0.0),
                ),
            )

            candidates.append(
                PatternCandidateModel(
                    pattern=self.name,
                    timeframe="daily",
                    source_detector=self.name,
                    pivot_price=signal.trigger_high,
                    pivot_type=f"{signal.trigger_subtype}_trigger_high",
                    pivot_date=frame.index[signal.idx].date().isoformat(),
                    distance_to_pivot_pct=(
                        ((signal.trigger_high - last_close) / max(abs(last_close), 1e-9))
                        * 100.0
                    ),
                    confidence=confidence,
                    quality_score=quality_score,
                    readiness_score=readiness_score,
                    metrics={
                        "trigger_rank": rank,
                        "trigger_subtype": signal.trigger_subtype,
                        "trigger_is_nr7": signal.trigger_is_nr7,
                        "trigger_is_inside_day": signal.trigger_is_inside_day,
                        "trigger_high": round(signal.trigger_high, 4),
                        "trigger_low": round(signal.trigger_low, 4),
                        "trigger_range_points": round(
                            signal.trigger_range_points, 6
                        ),
                        "trigger_range_pct": round(signal.trigger_range_pct, 6),
                        "range_min_7d_points": round(
                            signal.range_min_7d_points, 6
                        ),
                        "range_rank_7d": signal.range_rank_7d,
                        "trigger_volume": round(signal.trigger_volume, 4),
                        "volume_mean_20d": round(signal.volume_mean_20d, 4),
                        "volume_ratio_20d": round(signal.volume_ratio_20d, 6),
                        "ema21_trigger": (
                            round(signal.ema21_trigger, 6)
                            if signal.ema21_trigger is not None
                            else None
                        ),
                        "close_above_ema21": signal.close_above_ema21,
                        "trigger_recency_bars": signal.recency_bars,
                        "trigger_score": round(signal.score, 6),
                    },
                    checks={
                        "trigger_detected": True,
                        "trigger_is_nr7": bool(signal.trigger_is_nr7),
                        "trigger_is_inside_day": bool(signal.trigger_is_inside_day),
                        "trigger_is_combined": bool(
                            signal.trigger_subtype == "nr7_inside_day"
                        ),
                        "range_is_7d_min": bool(signal.trigger_is_nr7),
                        "inside_day_structure_valid": bool(
                            signal.trigger_is_inside_day
                        ),
                        "volume_not_expanded": bool(
                            signal.volume_ratio_20d <= _VOLUME_NEUTRAL_RATIO
                        ),
                        "context_close_above_ema21": bool(
                            signal.close_above_ema21
                        ),
                    },
                    notes=(
                        "trigger_detector_lightweight_scoring",
                        f"subtype_{signal.trigger_subtype}",
                    ),
                )
            )

        return PatternDetectorResult.detected(
            self.name,
            tuple(candidates),
            passed_checks=(
                "nr7_inside_day_trigger_found",
                "trigger_subtypes_labeled",
            ),
            warnings=normalized.warnings,
        )


def _top_trigger_signals(frame: pd.DataFrame) -> list[_TriggerSignal]:
    """Best-ranked NR7/inside-day triggers, at most ``_MAX_TRIGGER_CANDIDATES``.

    Window statistics (7-bar range minimum and rank, prior-20-bar volume mean)
    are computed for all bars at once; scoring and ordering then run only over
    the bars that are triggers, and signal objects are built only for the
    selected ones. Results match the original per-bar loop exactly for the
    float64/integer columns the price pipeline produces; a float32 Volume
    column is averaged in float64 here (the loop summed it in float32).
    """
    bar_count = len(frame)
    if bar_count < _NR7_LOOKBACK_BARS:
        return []
    high = frame["High"].to_numpy(dtype=float)
    low = frame["Low"].to_numpy(dtype=float)
    close = frame["Close"].to_numpy(dtype=float)
    volume = frame["Volume"].to_numpy(dtype=float)
    ema21 = frame["Close"].ewm(span=21, adjust=False).mean().to_numpy(dtype=float)

    first = _NR7_LOOKBACK_BARS - 1
    with np.errstate(invalid="ignore"):
        ranges = high - low  # inf - inf -> NaN, silently, as pandas did
        # Missing (NaN compares False) and inverted ranges are never triggers.
        idx = np.flatnonzero(ranges[first:] >= 0.0) + first
    windows = sliding_window_view(ranges, _NR7_LOOKBACK_BARS)[idx - first]
    trigger_ranges = ranges[idx]
    # nanmin like pandas' min(); each window holds its own non-NaN trigger.
    range_min = np.nanmin(windows, axis=1) if idx.size else trigger_ranges
    with np.errstate(invalid="ignore"):
        is_nr7 = trigger_ranges <= range_min + 1e-9
        is_inside = (high[idx] < high[idx - 1]) & (low[idx] > low[idx - 1])
    hit = is_nr7 | is_inside
    if not hit.any():
        return []
    idx, windows, trigger_ranges, range_min = idx[hit], windows[hit], trigger_ranges[hit], range_min[hit]
    is_nr7, is_inside = is_nr7[hit], is_inside[hit]
    range_rank = (windows <= (trigger_ranges + 1e-9)[:, None]).sum(axis=1)
    volume_mean = _prior_volume_means(volume, idx)

    trigger_high = high[idx]
    trigger_close = close[idx]
    trigger_volume = volume[idx]
    trigger_ema21 = ema21[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        range_pct = (trigger_ranges / np.maximum(np.abs(trigger_high), 1e-9)) * 100.0
        ratio = np.where(
            (volume_mean <= 0.0) | np.isnan(volume_mean), 1.0, trigger_volume / volume_mean
        )
        above = ~np.isnan(trigger_ema21) & (trigger_close >= trigger_ema21)
    recency = (bar_count - 1) - idx
    is_combo = is_nr7 & is_inside
    score = _signal_scores(
        is_combo=is_combo,
        is_nr7=is_nr7,
        trigger_range_pct=range_pct,
        volume_ratio_20d=ratio,
        close_above_ema21=above,
        recency_bars=recency,
    )
    # Same order as sorting by (-score, recency, subtype != "nr7_inside_day", -idx).
    top = np.lexsort((-idx, ~is_combo, recency, -score))[:_MAX_TRIGGER_CANDIDATES]

    is_nr7_top = is_nr7[top].tolist()
    is_inside_top = is_inside[top].tolist()
    # .tolist() yields native Python bool/int/float, as the loop's float()/int() did.
    columns = zip(
        idx[top].tolist(),
        [
            _trigger_subtype(trigger_is_nr7=nr7, trigger_is_inside_day=inside)
            for nr7, inside in zip(is_nr7_top, is_inside_top)
        ],
        is_nr7_top,
        is_inside_top,
        trigger_high[top].tolist(),
        low[idx][top].tolist(),
        trigger_ranges[top].tolist(),
        range_pct[top].tolist(),
        range_min[top].tolist(),
        range_rank[top].tolist(),
        trigger_volume[top].tolist(),
        volume_mean[top].tolist(),
        ratio[top].tolist(),
        [None if math.isnan(value) else value for value in trigger_ema21[top].tolist()],
        above[top].tolist(),
        recency[top].tolist(),
        score[top].tolist(),
    )
    return [_TriggerSignal(*fields) for fields in columns]


def _prior_volume_means(volume: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean of up to 20 volumes before each index, NaN skipped, NaN if none.

    Mirrors ``Series.iloc[max(0, i - 20):i].mean()`` bit for bit on float64
    input: NaN filled with 0, summed per contiguous row (numpy's pairwise sum,
    as pandas uses), divided by the non-NaN count.
    """
    missing = np.isnan(volume)
    filled = np.where(missing, 0.0, volume)
    sums = np.empty(idx.size)
    counts = np.empty(idx.size)
    full = idx >= _VOLUME_LOOKBACK_BARS
    if full.any():
        starts = idx[full] - _VOLUME_LOOKBACK_BARS
        # Fancy indexing copies each window into a C-contiguous row.
        sums[full] = sliding_window_view(filled, _VOLUME_LOOKBACK_BARS)[starts].sum(axis=1)
        counts[full] = sliding_window_view(~missing, _VOLUME_LOOKBACK_BARS)[starts].sum(axis=1)
    for position in np.flatnonzero(~full):  # at most 14 early bars
        end = idx[position]
        sums[position] = filled[:end].sum()
        counts[position] = (~missing[:end]).sum()
    with np.errstate(invalid="ignore"):
        return sums / counts  # 0 / 0 -> NaN, as pandas returns for all-NaN


def _trigger_subtype(*, trigger_is_nr7: bool, trigger_is_inside_day: bool) -> str:
    if trigger_is_nr7 and trigger_is_inside_day:
        return "nr7_inside_day"
    if trigger_is_nr7:
        return "nr7"
    return "inside_day"


def _signal_scores(
    *,
    is_combo: np.ndarray,
    is_nr7: np.ndarray,
    trigger_range_pct: np.ndarray,
    volume_ratio_20d: np.ndarray,
    close_above_ema21: np.ndarray,
    recency_bars: np.ndarray,
) -> np.ndarray:
    """Trigger scores, term for term the scalar formula's float arithmetic.

    ``fmax(0, x)`` keeps max(0.0, x)'s 0.0 for NaN; np.maximum/np.minimum keep
    the NaN that max(ratio, 0.0) and min(x, 2.0) pass through.
    """
    subtype_bonus = np.where(is_combo, 0.18, np.where(is_nr7, 0.10, 0.08))
    range_tight_component = np.fmax(
        0.0, 1.0 - (trigger_range_pct / _TRIGGER_RANGE_REFERENCE_PCT)
    )
    volume_dry_component = np.fmax(
        0.0, 1.0 - np.minimum(np.maximum(volume_ratio_20d, 0.0), 2.0)
    )
    recency_component = np.fmax(0.0, 1.0 - (recency_bars / _RECENT_TRIGGER_BARS))

    return (
        0.20
        + subtype_bonus
        + (range_tight_component * 0.28)
        + (volume_dry_component * 0.12)
        + np.where(close_above_ema21, 0.08, 0.0)
        + (recency_component * 0.14)
    )

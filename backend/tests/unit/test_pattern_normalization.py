"""Tests for detector input DataFrame normalization guards."""

import numpy as np
import pandas as pd
import pytest

from app.analysis.patterns.detectors import default_pattern_detectors
from app.analysis.patterns.detectors.base import PatternDetectorInput
from app.analysis.patterns.normalization import (
    normalize_detector_input_ohlcv,
    normalize_ohlcv_frame,
)
from app.analysis.patterns.technicals import resample_ohlcv
from app.analysis.patterns.vcp_wrapper import VCPWrapperDetector
from app.analysis.patterns.config import DEFAULT_SETUP_ENGINE_PARAMETERS


def test_normalize_ohlcv_frame_sorts_and_drops_nan_rows():
    idx = pd.to_datetime(["2026-02-05", "2026-02-03", "2026-02-04"])
    frame = pd.DataFrame(
        {
            "open": [10, 11, 12],
            "high": [11, 12, 13],
            "low": [9, 10, 11],
            "close": [10.5, None, 12.5],
            "volume": [100, 120, 130],
        },
        index=idx,
    )

    result = normalize_ohlcv_frame(frame, timeframe="daily", min_bars=2)

    assert result.prerequisites_ok is True
    assert result.frame is not None
    assert list(result.frame.index) == sorted(result.frame.index.tolist())
    assert len(result.frame) == 2
    assert "ohlcv_sorted_chronologically" in result.warnings


def test_normalize_ohlcv_frame_counts_missing_values_as_dropna_does():
    # 0/0 in a nullable Float64 column is an unmasked NaN: pandas isna() and
    # dropna() treat it as present, so no row is dropped or reported.
    ones = pd.Series([0.0, 1.0], dtype="Float64")
    frame = pd.DataFrame(
        {
            "Open": (ones / ones).array,
            "High": [2.0, 2.0],
            "Low": [1.0, 1.0],
            "Close": [1.5, 1.5],
            "Volume": [100, 100],
        },
        index=pd.to_datetime(["2026-02-03", "2026-02-04"]),
    )

    result = normalize_ohlcv_frame(frame, timeframe="daily", min_bars=2)

    assert len(result.frame) == 2
    assert not any(w.startswith("nan_rows_dropped") for w in result.warnings)


def test_normalize_ohlcv_frame_missing_column_fails():
    frame = pd.DataFrame(
        {
            "Open": [10, 11],
            "High": [11, 12],
            "Low": [9, 10],
            "Close": [10.5, 11.5],
        },
        index=pd.bdate_range("2026-01-01", periods=2),
    )

    result = normalize_ohlcv_frame(frame, timeframe="daily", min_bars=2)

    assert result.prerequisites_ok is False
    assert "missing_column_volume" in result.failed_checks


def test_normalize_detector_input_fallback_uses_bar_counts():
    result = normalize_detector_input_ohlcv(
        features={},
        timeframe="weekly",
        min_bars=8,
        feature_key="weekly_ohlcv",
        fallback_bar_count=10,
    )
    assert result.prerequisites_ok is True
    assert result.frame is None
    assert "missing_ohlcv_frame_using_bar_count_fallback" in result.warnings


def test_detector_returns_explicit_non_detection_on_invalid_frame():
    bad_frame = pd.DataFrame(
        {
            "Open": [10, 11],
            "High": [11, 12],
            "Low": [9, 10],
            "Volume": [100, 120],
        },
        index=pd.bdate_range("2026-01-01", periods=2),
    )
    detector_input = PatternDetectorInput(
        symbol="AAPL",
        timeframe="daily",
        daily_bars=200,
        weekly_bars=40,
        features={"daily_ohlcv": bad_frame},
    )

    result = VCPWrapperDetector().detect(detector_input, DEFAULT_SETUP_ENGINE_PARAMETERS)

    assert "insufficient_data" in result.failed_checks
    assert "missing_column_close" in result.failed_checks


def _messy_daily_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=320, tz="America/New_York")
    rng = np.random.default_rng(7)
    close = 50.0 + np.cumsum(rng.normal(0.08, 0.9, len(dates)))
    frame = pd.DataFrame(
        {
            "open": close * 0.995,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.integers(200_000, 2_000_000, len(dates)),
        },
        index=dates,
    )
    frame.iloc[40, frame.columns.get_loc("close")] = np.nan
    return pd.concat([frame.iloc[200:], frame.iloc[:200], frame.iloc[[10]]])


def test_renormalizing_a_normalized_frame_reuses_it_with_its_warnings():
    first = normalize_ohlcv_frame(_messy_daily_frame(), timeframe="daily", min_bars=30)
    assert set(first.warnings) >= {
        "ohlcv_sorted_chronologically",
        "duplicate_timestamps_dropped",
        "nan_rows_dropped:1",
    }

    again = normalize_ohlcv_frame(first.frame, timeframe="daily", min_bars=30)

    assert again.frame is first.frame
    assert again.warnings == first.warnings
    assert again.checks == first.checks
    assert again.failed_checks == ()

    too_few = normalize_ohlcv_frame(
        first.frame, timeframe="daily", min_bars=len(first.frame) + 1
    )
    assert too_few.failed_checks == (f"daily_bars_lt_{len(first.frame) + 1}",)
    assert too_few.checks["min_bars"] is False


@pytest.mark.parametrize("detector", default_pattern_detectors(), ids=lambda d: d.name)
def test_detectors_treat_raw_and_prenormalized_frames_identically(detector):
    raw_daily = _messy_daily_frame()
    raw_weekly = resample_ohlcv(
        normalize_ohlcv_frame(raw_daily, timeframe="daily", min_bars=0).frame,
        rule="W-FRI",
    )

    def detect(daily: pd.DataFrame, weekly: pd.DataFrame) -> dict:
        result = detector.detect_safe(
            PatternDetectorInput(
                symbol="MESSY",
                timeframe="daily",
                daily_bars=len(daily),
                weekly_bars=len(weekly),
                features={"daily_ohlcv": daily, "weekly_ohlcv": weekly},
            ),
            DEFAULT_SETUP_ENGINE_PARAMETERS,
        )
        return {
            "candidates": [dict(c) for c in result.candidates],
            "passed": result.passed_checks,
            "failed": result.failed_checks,
            "warnings": result.warnings,
            "error": result.error_detail,
        }

    prenormalized_daily = normalize_ohlcv_frame(
        raw_daily, timeframe="daily", min_bars=0
    ).frame
    prenormalized_weekly = normalize_ohlcv_frame(
        raw_weekly, timeframe="weekly", min_bars=0
    ).frame

    assert detect(prenormalized_daily, prenormalized_weekly) == detect(
        raw_daily, raw_weekly
    )


def test_normalize_ohlcv_frame_revalidates_after_in_place_mutation():
    normalized = normalize_ohlcv_frame(
        _messy_daily_frame(), timeframe="daily", min_bars=30
    )
    assert normalized.prerequisites_ok
    frame = normalized.frame
    assert frame is not None

    # Inject a NaN into Close in place: must re-normalize and drop the bad row.
    frame.iloc[0, frame.columns.get_loc("Close")] = float("nan")
    after_nan = normalize_ohlcv_frame(frame, timeframe="daily", min_bars=30)
    assert after_nan.prerequisites_ok
    assert after_nan.frame is not None
    assert len(after_nan.frame) == len(frame) - 1
    assert "nan_rows_dropped:1" in after_nan.warnings

    # Retype a required column in place: must coerce it back to numbers.
    after_nan.frame["Open"] = after_nan.frame["Open"].astype(str)
    after_retype = normalize_ohlcv_frame(after_nan.frame, timeframe="daily", min_bars=30)
    assert after_retype.frame is not after_nan.frame
    assert after_retype.frame["Open"].dtype == np.float64

    # Drop a required column in place: must fail validation instead of returning stale ok.
    del after_nan.frame["Volume"]
    after_drop = normalize_ohlcv_frame(after_nan.frame, timeframe="daily", min_bars=30)
    assert not after_drop.prerequisites_ok
    assert "missing_column_volume" in after_drop.failed_checks
    assert after_drop.frame is None

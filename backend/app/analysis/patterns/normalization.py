"""DataFrame normalization and validation guards for detector inputs.

This module provides a single path for OHLCV preprocessing:
- chronological sorting
- required-column validation
- minimum-bar checks
- deterministic NaN handling

All functions are pure and return explicit check/warning/failure metadata.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd


REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
)


@dataclass(frozen=True)
class NormalizedOHLCV:
    """Normalized OHLCV frame plus prerequisite check metadata."""

    timeframe: Literal["daily", "weekly"]
    frame: pd.DataFrame | None
    checks: dict[str, bool]
    failed_checks: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def prerequisites_ok(self) -> bool:
        return len(self.failed_checks) == 0


# Frames produced by normalize_ohlcv_frame, keyed by id(), with their shape,
# column/index identity, required-column dtypes, and normalization warnings.
# Re-checking those cheap invariants guards against callers mutating a
# normalized frame in place.
_NORMALIZED_FRAMES: dict[
    int,
    tuple[
        weakref.ref[pd.DataFrame],
        tuple[str, ...],
        tuple[str, ...],
        int,
        tuple[Any, ...],
        int,
        tuple[Any, ...],
    ],
] = {}


def _remember_normalized(
    frame: pd.DataFrame, required: tuple[str, ...], warnings: tuple[str, ...]
) -> None:
    key = id(frame)

    def forget(ref: weakref.ref[pd.DataFrame]) -> None:
        entry = _NORMALIZED_FRAMES.get(key)
        if entry is not None and entry[0] is ref:
            _NORMALIZED_FRAMES.pop(key, None)

    _NORMALIZED_FRAMES[key] = (
        weakref.ref(frame, forget),
        required,
        warnings,
        len(frame),
        tuple(frame.columns),
        id(frame.index),
        tuple(frame[col].dtype for col in required),
    )


def _recall_warnings(
    frame: pd.DataFrame, required: tuple[str, ...]
) -> tuple[str, ...] | None:
    entry = _NORMALIZED_FRAMES.get(id(frame))
    if (
        entry is None
        or entry[0]() is not frame
        or entry[1] != required
        or len(frame) != entry[3]
        or tuple(frame.columns) != entry[4]
        or id(frame.index) != entry[5]
    ):
        return None
    # In-place edits can retype a required column or add NaN to it, so recheck
    # both; the other columns pass through normalization untouched.
    for col, dtype in zip(required, entry[6]):
        column = frame[col]
        if column.dtype != dtype or pd.isna(column.to_numpy()).any():
            return None
    return entry[2]


def normalize_ohlcv_frame(
    frame: pd.DataFrame,
    *,
    timeframe: Literal["daily", "weekly"],
    min_bars: int,
    required_columns: Sequence[str] = REQUIRED_OHLCV_COLUMNS,
) -> NormalizedOHLCV:
    """Normalize an OHLCV frame and return explicit prerequisite checks.

    A frame this function already produced is returned as-is with its original
    warnings; only the ``min_bars`` check is re-evaluated.
    """
    required = tuple(required_columns)
    if isinstance(frame, pd.DataFrame):
        recalled = _recall_warnings(frame, required)
        if recalled is not None:
            enough_bars = len(frame) >= min_bars
            return NormalizedOHLCV(
                timeframe=timeframe,
                frame=frame,
                checks={
                    "frame_present": True,
                    "datetime_index": True,
                    "required_columns": True,
                    "min_bars": enough_bars,
                    "nan_policy_applied": True,
                },
                failed_checks=() if enough_bars else (f"{timeframe}_bars_lt_{min_bars}",),
                warnings=recalled,
            )

    checks: dict[str, bool] = {
        "frame_present": True,
        "datetime_index": False,
        "required_columns": False,
        "min_bars": False,
        "nan_policy_applied": True,
    }
    failed: list[str] = []
    warnings: list[str] = []

    if not isinstance(frame, pd.DataFrame):
        return NormalizedOHLCV(
            timeframe=timeframe,
            frame=None,
            checks=checks,
            failed_checks=("invalid_ohlcv_frame_type",),
            warnings=(),
        )

    if frame.empty:
        return NormalizedOHLCV(
            timeframe=timeframe,
            frame=None,
            checks=checks,
            failed_checks=("empty_ohlcv_frame", f"{timeframe}_bars_lt_{min_bars}"),
            warnings=(),
        )

    df = frame.copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        return NormalizedOHLCV(
            timeframe=timeframe,
            frame=None,
            checks=checks,
            failed_checks=("invalid_datetime_index",),
            warnings=(),
        )

    checks["datetime_index"] = True

    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
        warnings.append("ohlcv_sorted_chronologically")

    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
        warnings.append("duplicate_timestamps_dropped")

    # Remove timezone to avoid hidden timezone assumptions across detectors.
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
        warnings.append("datetime_index_timezone_removed")

    lower_lookup = {str(col).lower(): str(col) for col in df.columns}
    missing_columns: list[str] = []
    rename_map: dict[str, str] = {}

    for canonical in required_columns:
        source = lower_lookup.get(canonical.lower())
        if source is None:
            missing_columns.append(canonical)
        elif source != canonical:
            rename_map[source] = canonical

    if missing_columns:
        checks["required_columns"] = False
        failed.extend(
            [f"missing_column_{col.lower()}" for col in missing_columns]
        )
        return NormalizedOHLCV(
            timeframe=timeframe,
            frame=None,
            checks=checks,
            failed_checks=tuple(failed),
            warnings=tuple(warnings),
        )

    if rename_map:
        df = df.rename(columns=rename_map)

    checks["required_columns"] = True

    for col in required:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    nan_mask = np.zeros(len(df), dtype=bool)
    for col in required:
        nan_mask |= pd.isna(df[col].to_numpy())
    nan_rows = int(nan_mask.sum())
    if nan_rows > 0:
        df = df.dropna(subset=list(required))
        warnings.append(f"nan_rows_dropped:{nan_rows}")

    checks["min_bars"] = len(df) >= min_bars
    if not checks["min_bars"]:
        failed.append(f"{timeframe}_bars_lt_{min_bars}")

    if len(df) == 0:
        normalized_frame = None
    else:
        normalized_frame = df
        _remember_normalized(df, required, tuple(warnings))

    return NormalizedOHLCV(
        timeframe=timeframe,
        frame=normalized_frame,
        checks=checks,
        failed_checks=tuple(failed),
        warnings=tuple(warnings),
    )


def prenormalize_ohlcv(
    frame: pd.DataFrame, *, timeframe: Literal["daily", "weekly"]
) -> pd.DataFrame:
    """Normalize a frame once for sharing across detectors.

    Returns the input unchanged when it cannot be normalized, so each detector
    still reports its own prerequisite failure.
    """
    normalized = normalize_ohlcv_frame(frame, timeframe=timeframe, min_bars=0)
    return frame if normalized.frame is None else normalized.frame


def normalize_detector_input_ohlcv(
    *,
    features: Mapping[str, Any],
    timeframe: Literal["daily", "weekly"],
    min_bars: int,
    feature_key: str,
    fallback_bar_count: int,
) -> NormalizedOHLCV:
    """Normalize detector input frame; fall back to bar counts when absent.

    This allows current stubs to stay compile-safe before scanner integration
    starts passing DataFrames through ``features``.
    """
    raw_frame = features.get(feature_key)
    if raw_frame is None:
        checks = {
            "frame_present": False,
            "datetime_index": False,
            "required_columns": False,
            "min_bars": fallback_bar_count >= min_bars,
            "nan_policy_applied": False,
        }
        failed = []
        if fallback_bar_count < min_bars:
            failed.append(f"{timeframe}_bars_lt_{min_bars}")
        warnings = ("missing_ohlcv_frame_using_bar_count_fallback",)
        return NormalizedOHLCV(
            timeframe=timeframe,
            frame=None,
            checks=checks,
            failed_checks=tuple(failed),
            warnings=warnings,
        )

    return normalize_ohlcv_frame(
        raw_frame,
        timeframe=timeframe,
        min_bars=min_bars,
    )

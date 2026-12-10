"""Pure per-symbol market-breadth price formulas."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType

import numpy as np
import pandas as pd

from .contributors import BREADTH_CONTRIBUTOR_SIGNALS
from .types import (
    BreadthFormulaPolicy,
    BreadthMarketPolicy,
    SymbolBreadthEvaluation,
    SymbolBreadthSignals,
    SymbolMetricEligibility,
)

_REQUIRED_PRICE_COLUMNS = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
# Yesterday's trend template reads a 252-session low and high ending yesterday.
BREADTH_FEATURE_WARMUP_SESSIONS = 252
DOWN_FROM_HIGH_RATIO = 0.80
NEAR_HIGH_RATIO = 0.85
TEMPLATE_ABOVE_LOW_RATIO = 1.30
TEMPLATE_NEAR_HIGH_RATIO = 0.75
# Same as the Minervini scanner: the 200-day is 1%+ above its value 20 sessions back.
TEMPLATE_SMA200_RISE_RATIO = 1.01
TEMPLATE_SMA200_LOOKBACK_SESSIONS = 20
_TEMPLATE_INPUTS = (
    "adjusted_close", "sma50", "sma150", "sma200", "sma200_month_ago", "low_252", "high_252"
)


def _normalized_session_index(values: object) -> pd.DatetimeIndex:
    # Returning an already normalized index as-is keeps pandas' cached
    # uniqueness checks, so validating the same frame again is nearly free.
    if isinstance(values, pd.DatetimeIndex) and values.tz is None and values.is_normalized:
        return values
    index = pd.DatetimeIndex(pd.to_datetime(values))
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def validate_price_frame(prices: pd.DataFrame) -> None:
    """Reject structural defects that make per-session features ambiguous."""
    missing = [column for column in _REQUIRED_PRICE_COLUMNS if column not in prices]
    if missing:
        raise ValueError(f"Missing required price columns: {', '.join(missing)}")
    try:
        normalized_index = _normalized_session_index(prices.index)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Price frame index must contain valid sessions") from exc
    if normalized_index.isna().any():
        raise ValueError("Price frame index must contain valid sessions")
    if normalized_index.has_duplicates:
        raise ValueError("Price frame index must contain unique sessions")


def prices_for_feature_window(
    prices_by_symbol: Mapping[str, pd.DataFrame],
    calculation_dates: tuple[date, ...],
) -> dict[str, pd.DataFrame]:
    """Retain requested sessions plus the exact 252-session warm-up."""
    if not calculation_dates:
        return {}
    first_date = min(calculation_dates)
    last_date = max(calculation_dates)
    first_session = pd.Timestamp(first_date)
    last_session = pd.Timestamp(last_date)
    result: dict[str, pd.DataFrame] = {}
    for symbol, history in prices_by_symbol.items():
        ordered = history if history.index.is_monotonic_increasing else history.sort_index()
        sessions = _normalized_session_index(ordered.index)
        in_scope = np.flatnonzero((sessions >= first_session) & (sessions <= last_session))
        if not len(in_scope):
            continue
        start = max(0, in_scope[0] - BREADTH_FEATURE_WARMUP_SESSIONS)
        result[symbol] = ordered.iloc[start : in_scope[-1] + 1]
    return result


def _numeric(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _float_array(values: object) -> np.ndarray:
    # Nullable (Float64) columns hold pd.NA, which needs an explicit NaN.
    if isinstance(values, pd.Series):
        return values.to_numpy(dtype=float, na_value=np.nan)
    return np.asarray(values, dtype=float)


def usable_target_sessions(history: pd.DataFrame) -> frozenset[date]:
    """Sessions whose adjusted close is a finite, positive price."""
    adjusted_close = _numeric(history["Adj Close"])
    usable = np.isfinite(adjusted_close) & (adjusted_close > 0)
    return frozenset(_normalized_session_index(history.index[usable]).date)


def is_usable_session(history: pd.DataFrame, session: date) -> bool:
    """``session in usable_target_sessions(history)`` for a validated frame."""
    position = _normalized_session_index(history.index).get_indexer([pd.Timestamp(session)])[0]
    if position < 0:
        return False
    adjusted_close = _numeric(history["Adj Close"].iloc[position : position + 1])[0]
    return bool(np.isfinite(adjusted_close) and adjusted_close > 0)


def _wilder_average(values: pd.Series, period: int) -> pd.Series:
    output = np.full(len(values), np.nan, dtype=float)
    if period <= 0 or len(values) < period:
        return pd.Series(output, index=values.index, dtype=float)

    # The recursion is sequential, so it stays a loop, but over plain Python
    # floats: per-element Series.iloc reads and writes cost ~60x more. The
    # arithmetic is the same IEEE double math, so results are bit-identical.
    raw = values.to_numpy(dtype=float, na_value=np.nan).tolist()
    previous = math.nan
    for position in range(period - 1, len(raw)):
        current = raw[position]
        if math.isnan(current):
            previous = math.nan
        elif math.isnan(previous):
            # Seeding stays a pandas mean so its summation, and therefore the
            # exact float result, is unchanged. It only runs at the start and
            # after a NaN gap.
            restart = values.iloc[position - period + 1 : position + 1]
            previous = float(restart.mean()) if not restart.isna().any() else math.nan
        else:
            previous = ((previous * (period - 1)) + current) / period
        output[position] = previous
    return pd.Series(output, index=values.index, dtype=float)


def _reaches(values: np.ndarray, limit: np.ndarray) -> np.ndarray:
    return (values >= limit) | np.isclose(values, limit, rtol=1e-12, atol=1e-12)


def trend_template(features: Mapping[str, object]) -> np.ndarray:
    """Minervini's trend template on price alone: 1.0 pass, 0.0 fail, NaN unknown.

    ``features`` maps each template input to aligned values (frame columns or
    arrays). The RS-rank criterion is left out: breadth sees one symbol at a
    time, with no cross-section to rank it against.
    """
    inputs = {name: _float_array(features[name]) for name in _TEMPLATE_INPUTS}
    close = inputs["adjusted_close"]
    # close > 50-day > 150-day > 200-day covers every moving-average ordering.
    passed = (
        (close > inputs["sma50"])
        & (inputs["sma50"] > inputs["sma150"])
        & (inputs["sma150"] > inputs["sma200"])
        & _reaches(inputs["sma200"], TEMPLATE_SMA200_RISE_RATIO * inputs["sma200_month_ago"])
        & _reaches(close, TEMPLATE_ABOVE_LOW_RATIO * inputs["low_252"])
        & _reaches(close, TEMPLATE_NEAR_HIGH_RATIO * inputs["high_252"])
    )
    known = np.logical_and.reduce([np.isfinite(values) for values in inputs.values()])
    return np.where(known, passed.astype(float), np.nan)


def prepare_feature_frame(
    prices: pd.DataFrame,
    *,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Prepare adjusted signals and raw local-market liquidity inputs."""

    validate_price_frame(prices)

    frame = prices.loc[:, _REQUIRED_PRICE_COLUMNS].copy()
    frame.index = _normalized_session_index(frame.index)
    frame = frame.sort_index()
    frame = frame.apply(pd.to_numeric, errors="coerce").astype(float)

    raw_close = frame["Close"].where(frame["Close"] > 0)
    adjusted_close = frame["Adj Close"].where(frame["Adj Close"] > 0)
    adjustment_factor = adjusted_close / raw_close

    result = pd.DataFrame(index=frame.index)
    result["raw_open"] = frame["Open"]
    result["raw_high"] = frame["High"]
    result["raw_low"] = frame["Low"]
    result["raw_close"] = raw_close
    result["adjusted_open"] = frame["Open"] * adjustment_factor
    result["adjusted_high"] = frame["High"] * adjustment_factor
    result["adjusted_low"] = frame["Low"] * adjustment_factor
    result["adjusted_close"] = adjusted_close
    result["volume"] = frame["Volume"].where(frame["Volume"] >= 0)
    result["raw_close_local"] = raw_close
    result["traded_value_local"] = result["raw_close_local"] * result["volume"]
    result["adtv20_local"] = (
        result["traded_value_local"].rolling(20, min_periods=20).mean()
    )

    result["prior_adjusted_close"] = adjusted_close.shift(1)
    result["prior_volume"] = result["volume"].shift(1)
    result["daily_return"] = adjusted_close / result["prior_adjusted_close"] - 1.0
    result["adjusted_close_20"] = adjusted_close.shift(20)
    result["raw_close_local_20"] = result["raw_close_local"].shift(20)
    result["month_return"] = adjusted_close / result["adjusted_close_20"] - 1.0

    result["low_34"] = adjusted_close.rolling(34, min_periods=34).min()
    result["high_34"] = adjusted_close.rolling(34, min_periods=34).max()
    result["low_65"] = adjusted_close.rolling(65, min_periods=65).min()
    result["high_65"] = adjusted_close.rolling(65, min_periods=65).max()
    result["sma20"] = adjusted_close.rolling(20, min_periods=20).mean()
    result["sma40"] = adjusted_close.rolling(40, min_periods=40).mean()
    result["sma50"] = adjusted_close.rolling(50, min_periods=50).mean()
    result["sma150"] = adjusted_close.rolling(150, min_periods=150).mean()
    result["sma200"] = adjusted_close.rolling(200, min_periods=200).mean()
    result["sma200_month_ago"] = result["sma200"].shift(TEMPLATE_SMA200_LOOKBACK_SESSIONS)
    # min_periods=1: a recent listing measures from its listing high and low.
    # A missing value inside the window makes them unknown, like previous_251_high.
    year = result[["adjusted_high", "adjusted_low"]]
    gap_free = year.isna().rolling(252, min_periods=1).sum() == 0
    result["high_252"] = (
        year["adjusted_high"].rolling(252, min_periods=1).max().where(gap_free["adjusted_high"])
    )
    result["low_252"] = (
        year["adjusted_low"].rolling(252, min_periods=1).min().where(gap_free["adjusted_low"])
    )
    result["trend_template"] = trend_template(result)
    result["prior_trend_template"] = result["trend_template"].shift(1)

    previous_close = adjusted_close.shift(1)
    true_range = pd.concat(
        (
            result["adjusted_high"] - result["adjusted_low"],
            (result["adjusted_high"] - previous_close).abs(),
            (result["adjusted_low"] - previous_close).abs(),
        ),
        axis=1,
    ).max(axis=1, skipna=True)
    invalid_ohlc = (
        result[["adjusted_high", "adjusted_low", "adjusted_close"]].isna().any(axis=1)
    )
    result["true_range"] = true_range.mask(invalid_ohlc)
    result["atr14"] = _wilder_average(result["true_range"], atr_period)

    result["previous_251_high"] = (
        result["adjusted_high"].shift(1).rolling(251, min_periods=251).max()
    )
    result["previous_251_low"] = (
        result["adjusted_low"].shift(1).rolling(251, min_periods=251).min()
    )
    return result


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    # pandas' running mean depends on every earlier value, so the single-date
    # path uses the same kernel on the same history as prepare_feature_frame.
    return pd.Series(values).rolling(window, min_periods=window).mean().to_numpy()


def _shifted(values: np.ndarray, position: int, periods: int) -> float:
    return values[position - periods] if position >= periods else np.nan


def _full_window(values: np.ndarray, end: int, window: int, reduce) -> float:
    """``rolling(window, min_periods=window)`` reduced at ``end``.

    pandas rolling reads ±inf as missing, so any non-finite value voids the window.
    """
    start = end - window + 1
    if start < 0:
        return np.nan
    part = values[start : end + 1]
    return float(reduce(part)) if np.isfinite(part).all() else np.nan


def _gap_free_year(values: np.ndarray, end: int, reduce) -> float:
    """high_252/low_252 at ``end``: up to 252 sessions, unknown across a gap.

    A NaN is a gap; ±inf is skipped, as pandas rolling reads it as missing.
    """
    part = values[max(0, end - 251) : end + 1]
    finite = part[np.isfinite(part)]
    return np.nan if np.isnan(part).any() or not finite.size else float(reduce(finite))


def feature_row_at(
    prices: pd.DataFrame,
    session: date,
    *,
    atr_period: int = 14,
) -> np.ndarray:
    """``prepare_feature_frame(prices)`` at one session, as a ``feature_rows`` row.

    Evaluates only that session (and the previous one for the template's prior
    value) with the same arithmetic and rolling kernels on the same history,
    so every value matches the full frame. A missing session is all NaN.
    """
    validate_price_frame(prices)
    row = np.full((1, len(_EVALUATED_COLUMNS)), np.nan)
    sessions = _normalized_session_index(prices.index)
    if not sessions.is_monotonic_increasing:
        order = np.argsort(sessions)
        prices, sessions = prices.iloc[order], sessions[order]
    t = int(sessions.get_indexer([pd.Timestamp(session)])[0])
    if t < 0:
        return row

    history = prices.iloc[: t + 1]  # later sessions never feed session t
    high, low, close, adjusted, volume_raw = (
        _numeric(history[name]) for name in ("High", "Low", "Close", "Adj Close", "Volume")
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_close = np.where(close > 0, close, np.nan)
        adjusted_close = np.where(adjusted > 0, adjusted, np.nan)
        adjustment_factor = adjusted_close / raw_close
        adjusted_high = high * adjustment_factor
        adjusted_low = low * adjustment_factor
        volume = np.where(volume_raw >= 0, volume_raw, np.nan)
        previous_close = np.concatenate(([np.nan], adjusted_close[:-1]))
        true_range = np.fmax(
            np.fmax(adjusted_high - adjusted_low, np.abs(adjusted_high - previous_close)),
            np.abs(adjusted_low - previous_close),
        )
    true_range[np.isnan(adjusted_high) | np.isnan(adjusted_low) | np.isnan(adjusted_close)] = np.nan

    sma = {window: _rolling_mean(adjusted_close, window) for window in (20, 40, 50, 150, 200)}
    template_positions = [position for position in (t - 1, t) if position >= 0]
    template = trend_template(
        {
            "adjusted_close": adjusted_close[template_positions],
            "sma50": sma[50][template_positions],
            "sma150": sma[150][template_positions],
            "sma200": sma[200][template_positions],
            "sma200_month_ago": [
                _shifted(sma[200], p, TEMPLATE_SMA200_LOOKBACK_SESSIONS) for p in template_positions
            ],
            "low_252": [_gap_free_year(adjusted_low, p, np.min) for p in template_positions],
            "high_252": [_gap_free_year(adjusted_high, p, np.max) for p in template_positions],
        }
    )

    close_t = adjusted_close[t]
    prior_close = _shifted(adjusted_close, t, 1)
    close_20 = _shifted(adjusted_close, t, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_return = close_t / prior_close - 1.0
        month_return = close_t / close_20 - 1.0
    values = {
        "adjusted_close": close_t,
        "prior_adjusted_close": prior_close,
        "daily_return": daily_return,
        "volume": volume[t],
        "prior_volume": _shifted(volume, t, 1),
        "adtv20_local": _rolling_mean(raw_close * volume, 20)[t],
        "adjusted_close_20": close_20,
        "raw_close_local_20": _shifted(raw_close, t, 20),
        "month_return": month_return,
        "low_34": _full_window(adjusted_close, t, 34, np.min),
        "high_34": _full_window(adjusted_close, t, 34, np.max),
        "low_65": _full_window(adjusted_close, t, 65, np.min),
        "high_65": _full_window(adjusted_close, t, 65, np.max),
        "sma20": sma[20][t],
        "sma40": sma[40][t],
        "sma50": sma[50][t],
        "sma200": sma[200][t],
        "atr14": _wilder_average(pd.Series(true_range), atr_period).iat[t],
        "adjusted_high": adjusted_high[t],
        "adjusted_low": adjusted_low[t],
        "previous_251_high": _full_window(adjusted_high, t - 1, 251, np.max),
        "previous_251_low": _full_window(adjusted_low, t - 1, 251, np.min),
        "high_252": _gap_free_year(adjusted_high, t, np.max),
        "trend_template": template[-1],
        "prior_trend_template": template[0] if t > 0 else np.nan,
    }
    row[0] = [values[name] for name in _EVALUATED_COLUMNS]
    return row


_EVALUATED_COLUMNS = (
    "adjusted_close",
    "prior_adjusted_close",
    "daily_return",
    "volume",
    "prior_volume",
    "adtv20_local",
    "adjusted_close_20",
    "raw_close_local_20",
    "month_return",
    "low_34",
    "high_34",
    "low_65",
    "high_65",
    "sma20",
    "sma40",
    "sma50",
    "sma200",
    "atr14",
    "adjusted_high",
    "adjusted_low",
    "previous_251_high",
    "previous_251_low",
    "high_252",
    "trend_template",
    "prior_trend_template",
)
_ELIGIBILITY_FIELDS = tuple(SymbolMetricEligibility.__dataclass_fields__)
_SIGNAL_FIELDS = tuple(
    name for name in SymbolBreadthSignals.__dataclass_fields__ if name != "eligibility"
)


def _at_least(values: np.ndarray, threshold: float) -> np.ndarray:
    return (values > threshold) | np.isclose(values, threshold, rtol=1e-12, atol=1e-12)


def _at_most(values: np.ndarray, threshold: float) -> np.ndarray:
    return (values < threshold) | np.isclose(values, threshold, rtol=1e-12, atol=1e-12)


@dataclass(frozen=True, slots=True)
class SymbolBreadthDates:
    """One symbol's breadth flags as arrays aligned with the requested dates."""

    eligibility: Mapping[str, np.ndarray]
    signals: Mapping[str, np.ndarray]
    daily_return: np.ndarray
    contributor_values: Mapping[str, np.ndarray]
    qualifying: np.ndarray

    def evaluation_at(self, position: int) -> SymbolBreadthEvaluation:
        signals = SymbolBreadthSignals(
            eligibility=SymbolMetricEligibility(
                **{name: bool(values[position]) for name, values in self.eligibility.items()}
            ),
            **{name: bool(values[position]) for name, values in self.signals.items()},
        )
        daily_return = float(self.daily_return[position])
        return SymbolBreadthEvaluation(
            signals=signals,
            daily_change_pct=(
                daily_return * 100.0 if math.isfinite(daily_return) else None
            ),
            qualifying_values=MappingProxyType(
                {
                    signal_key: float(values[position])
                    for signal_key, values in self.contributor_values.items()
                    if self.signals[
                        BREADTH_CONTRIBUTOR_SIGNALS[signal_key].signal_attribute
                    ][position]
                }
            ),
        )


def feature_rows(
    feature_frame: pd.DataFrame,
    calculation_dates: Sequence[date],
) -> np.ndarray:
    """``_EVALUATED_COLUMNS`` values per requested date; a date with no session is NaN."""
    if feature_frame.index.has_duplicates:
        raise ValueError("Feature frame index must contain unique sessions")
    positions = feature_frame.index.get_indexer(pd.DatetimeIndex(calculation_dates))
    if (positions >= 0).any():
        table = feature_frame.loc[:, _EVALUATED_COLUMNS].to_numpy(dtype=float, na_value=np.nan)
    else:
        table = np.empty((0, len(_EVALUATED_COLUMNS)))
    # Position -1 (no session that day) selects the appended all-NaN row.
    return np.vstack((table, np.full((1, len(_EVALUATED_COLUMNS)), np.nan)))[positions]


def evaluate_symbol_dates(
    feature_frame: pd.DataFrame,
    calculation_dates: Sequence[date],
    policy: BreadthFormulaPolicy,
    market_policy: BreadthMarketPolicy,
    *,
    stockbee_currency_matches: bool = True,
) -> SymbolBreadthDates:
    """Evaluate every requested date at once; a date with no session is ineligible."""
    return evaluate_feature_rows(
        feature_rows(feature_frame, calculation_dates),
        policy,
        market_policy,
        stockbee_currency_matches=stockbee_currency_matches,
    )


def evaluate_feature_rows(
    rows: np.ndarray,
    policy: BreadthFormulaPolicy,
    market_policy: BreadthMarketPolicy,
    *,
    stockbee_currency_matches: bool = True,
) -> SymbolBreadthDates:
    """Evaluate ``feature_rows`` output, one row per requested date."""
    column = dict(zip(_EVALUATED_COLUMNS, rows.T, strict=True))
    finite = {name: np.isfinite(values) for name, values in column.items()}
    close = column["adjusted_close"]

    def all_finite(*names: str) -> np.ndarray:
        return np.logical_and.reduce([finite[name] for name in names])

    with np.errstate(divide="ignore", invalid="ignore"):
        advance_decline = all_finite("adjusted_close", "prior_adjusted_close")
        liquid = (
            np.full(len(rows), stockbee_currency_matches)
            & finite["adtv20_local"]
            & (column["adtv20_local"] >= market_policy.min_adtv_local)
        )
        daily = advance_decline & liquid & all_finite("volume", "prior_volume")
        month = (
            liquid
            & all_finite("adjusted_close", "adjusted_close_20", "raw_close_local_20")
            & (
                column["raw_close_local_20"]
                >= market_policy.min_month_reference_price_local
            )
        )
        day_34 = liquid & all_finite("adjusted_close", "low_34", "high_34")
        quarter = liquid & all_finite("adjusted_close", "low_65", "high_65")
        off_high = all_finite("adjusted_close", "high_252") & (column["high_252"] > 0)
        atr_extension = all_finite("adjusted_close", "sma50", "atr14") & (
            column["atr14"] > 0
        )
        eligibility = {
            "advance_decline": advance_decline,
            "stockbee_liquidity": liquid,
            "stockbee_daily": daily,
            "stockbee_month": month,
            "stockbee_34day": day_34,
            "stockbee_quarter": quarter,
            "t2108": all_finite("adjusted_close", "sma40"),
            "high_low_52week": all_finite(
                "adjusted_high", "adjusted_low", "previous_251_high", "previous_251_low"
            ),
            "atr_extension": atr_extension,
            "sma200": all_finite("adjusted_close", "sma200"),
            "off_high": off_high,
            "sma20": all_finite("adjusted_close", "sma20"),
            "sma50": all_finite("adjusted_close", "sma50"),
            "template_entry": all_finite("trend_template", "prior_trend_template"),
        }

        volume_filter = (
            daily
            & (column["volume"] >= market_policy.min_daily_volume)
            & (column["volume"] > column["prior_volume"])
        )
        daily_return = np.where(finite["daily_return"], column["daily_return"], np.nan)
        month_return = np.where(finite["month_return"], column["month_return"], np.nan)
        ratio_to_high = np.where(off_high, close / column["high_252"], np.nan)
        gain_from_low_34 = np.where(day_34, close / column["low_34"] - 1.0, np.nan)
        loss_from_high_34 = np.where(day_34, close / column["high_34"] - 1.0, np.nan)
        gain_from_low_65 = np.where(quarter, close / column["low_65"] - 1.0, np.nan)
        loss_from_high_65 = np.where(quarter, close / column["high_65"] - 1.0, np.nan)
        gain_from_sma50_pct = (close / column["sma50"] - 1.0) * 100.0
        atr_pct = column["atr14"] / close * 100.0
        extends = atr_extension & (gain_from_sma50_pct > 0) & (atr_pct > 0)
        extension_ratio = np.where(extends, gain_from_sma50_pct / atr_pct, np.nan)

    up_4pct = volume_filter & _at_least(daily_return, 0.04)
    signals = {
        "advancing": advance_decline & (close > column["prior_adjusted_close"]),
        "declining": advance_decline & (close < column["prior_adjusted_close"]),
        "unchanged": advance_decline & (close == column["prior_adjusted_close"]),
        "up_4pct": up_4pct,
        "down_4pct": volume_filter & _at_most(daily_return, -0.04),
        "up_25pct_quarter": quarter & _at_least(gain_from_low_65, 0.25),
        "down_25pct_quarter": quarter & _at_most(loss_from_high_65, -0.25),
        "up_25pct_month": month & _at_least(month_return, 0.25),
        "down_25pct_month": month & _at_most(month_return, -0.25),
        "up_50pct_month": month & _at_least(month_return, 0.50),
        "down_50pct_month": month & _at_most(month_return, -0.50),
        "up_13pct_34days": day_34 & _at_least(gain_from_low_34, 0.13),
        "down_13pct_34days": day_34 & _at_most(loss_from_high_34, -0.13),
        "new_high_52week": eligibility["high_low_52week"]
        & (column["adjusted_high"] > column["previous_251_high"]),
        "new_low_52week": eligibility["high_low_52week"]
        & (column["adjusted_low"] < column["previous_251_low"]),
        "t2108_above": eligibility["t2108"] & (close > column["sma40"]),
        "atr_10x_extension": extends
        & _at_least(extension_ratio, policy.atr_extension_threshold),
        "above_sma200": eligibility["sma200"] & (close > column["sma200"]),
        "down_20pct_from_high": off_high & _at_most(ratio_to_high, DOWN_FROM_HIGH_RATIO),
        "up_4pct_near_high": up_4pct & off_high & _at_least(ratio_to_high, NEAR_HIGH_RATIO),
        "above_sma20": eligibility["sma20"] & (close > column["sma20"]),
        "above_sma50": eligibility["sma50"] & (close > column["sma50"]),
        "trend_template_entry": eligibility["template_entry"]
        & (column["trend_template"] == 1.0)
        & (column["prior_trend_template"] == 0.0),
    }
    candidate_values = {
        "up_4pct": daily_return * 100.0,
        "down_4pct": daily_return * 100.0,
        "up_25pct_quarter": gain_from_low_65 * 100.0,
        "down_25pct_quarter": loss_from_high_65 * 100.0,
        "up_25pct_month": month_return * 100.0,
        "down_25pct_month": month_return * 100.0,
        "up_50pct_month": month_return * 100.0,
        "down_50pct_month": month_return * 100.0,
        "up_13pct_34days": gain_from_low_34 * 100.0,
        "down_13pct_34days": loss_from_high_34 * 100.0,
        "atr_10x_extension": extension_ratio,
    }
    return SymbolBreadthDates(
        eligibility={name: eligibility[name] for name in _ELIGIBILITY_FIELDS},
        signals={name: signals[name] for name in _SIGNAL_FIELDS},
        daily_return=daily_return,
        contributor_values={
            signal_key: candidate_values[signal_key]
            for signal_key in BREADTH_CONTRIBUTOR_SIGNALS
        },
        qualifying=np.logical_or.reduce(
            [
                signals[definition.signal_attribute]
                for definition in BREADTH_CONTRIBUTOR_SIGNALS.values()
            ]
        ),
    )


def evaluate_symbol_at(
    feature_frame: pd.DataFrame,
    calculation_date: date,
    policy: BreadthFormulaPolicy,
    market_policy: BreadthMarketPolicy,
    *,
    stockbee_currency_matches: bool = True,
) -> SymbolBreadthEvaluation:
    return evaluate_symbol_dates(
        feature_frame,
        (calculation_date,),
        policy,
        market_policy,
        stockbee_currency_matches=stockbee_currency_matches,
    ).evaluation_at(0)


def signal_flags_at(
    feature_frame: pd.DataFrame,
    calculation_date: date,
    policy: BreadthFormulaPolicy,
    market_policy: BreadthMarketPolicy,
    *,
    stockbee_currency_matches: bool = True,
) -> SymbolBreadthSignals:
    """Compatibility wrapper for callers that only need canonical flags."""
    return evaluate_symbol_at(
        feature_frame,
        calculation_date,
        policy,
        market_policy,
        stockbee_currency_matches=stockbee_currency_matches,
    ).signals

"""The multi-date breadth evaluator matches the per-date scalar formulas exactly."""

from __future__ import annotations

from datetime import date, timedelta
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from app.services.breadth.contributors import BREADTH_CONTRIBUTOR_SIGNALS
from app.services.breadth.engine import (
    _ELIGIBILITY_ATTRIBUTES,
    _VALUE_ATTRIBUTES,
    BreadthEngine,
    BreadthEngineRequest,
)
from app.services.breadth.formulas import (
    DOWN_FROM_HIGH_RATIO,
    NEAR_HIGH_RATIO,
    evaluate_symbol_dates,
    feature_row_at,
    feature_rows,
    prepare_feature_frame,
)
from app.services.breadth.market_policy import get_breadth_market_policy
from app.services.breadth.types import (
    BreadthFormulaPolicy,
    BreadthUniverseMember,
    BreadthUniverseSnapshot,
    SymbolBreadthEvaluation,
    SymbolBreadthSignals,
    SymbolMetricEligibility,
)
from app.services.point_in_time_universe_service import (
    hash_point_in_time_universe_symbols,
)

POLICY = BreadthFormulaPolicy()


# Frozen copy of the per-date scalar evaluator the vectorized path replaced.
def _finite(*values):
    return all(pd.notna(value) and np.isfinite(float(value)) for value in values)


def _at_least(value, threshold):
    return value > threshold or bool(np.isclose(value, threshold, rtol=1e-12, atol=1e-12))


def _at_most(value, threshold):
    return value < threshold or bool(np.isclose(value, threshold, rtol=1e-12, atol=1e-12))


def _reference(features, calculation_date, policy, market_policy, *, currency_matches):
    target = pd.Timestamp(calculation_date)
    if target not in features.index:
        return SymbolBreadthEvaluation(
            signals=SymbolBreadthSignals(eligibility=SymbolMetricEligibility()),
            daily_change_pct=None,
            qualifying_values=MappingProxyType({}),
        )
    row = features.loc[target]
    advance_decline = _finite(row.adjusted_close, row.prior_adjusted_close)
    liquid = (
        currency_matches
        and _finite(row.adtv20_local)
        and float(row.adtv20_local) >= market_policy.min_adtv_local
    )
    daily = advance_decline and liquid and _finite(row.volume, row.prior_volume)
    month = (
        liquid
        and _finite(row.adjusted_close, row.adjusted_close_20, row.raw_close_local_20)
        and float(row.raw_close_local_20) >= market_policy.min_month_reference_price_local
    )
    day_34 = liquid and _finite(row.adjusted_close, row.low_34, row.high_34)
    quarter = liquid and _finite(row.adjusted_close, row.low_65, row.high_65)
    t2108 = _finite(row.adjusted_close, row.sma40)
    high_low = _finite(
        row.adjusted_high, row.adjusted_low, row.previous_251_high, row.previous_251_low
    )
    atr_extension = _finite(row.adjusted_close, row.sma50, row.atr14) and float(row.atr14) > 0
    sma20 = _finite(row.adjusted_close, row.sma20)
    sma50 = _finite(row.adjusted_close, row.sma50)
    sma200 = _finite(row.adjusted_close, row.sma200)
    off_high = _finite(row.adjusted_close, row.high_252) and float(row.high_252) > 0
    template_entry = _finite(row.trend_template, row.prior_trend_template)
    eligibility = SymbolMetricEligibility(
        advance_decline=advance_decline,
        stockbee_liquidity=liquid,
        stockbee_daily=daily,
        stockbee_month=month,
        stockbee_34day=day_34,
        stockbee_quarter=quarter,
        t2108=t2108,
        high_low_52week=high_low,
        atr_extension=atr_extension,
        sma200=sma200,
        off_high=off_high,
        sma20=sma20,
        sma50=sma50,
        template_entry=template_entry,
    )
    volume_filter = (
        daily
        and float(row.volume) >= market_policy.min_daily_volume
        and float(row.volume) > float(row.prior_volume)
    )
    daily_return = float(row.daily_return) if _finite(row.daily_return) else np.nan
    up_4pct = volume_filter and _at_least(daily_return, 0.04)
    ratio_to_high = float(row.adjusted_close) / float(row.high_252) if off_high else np.nan
    month_return = float(row.month_return) if _finite(row.month_return) else np.nan
    gain_34 = float(row.adjusted_close / row.low_34 - 1.0) if day_34 else np.nan
    loss_34 = float(row.adjusted_close / row.high_34 - 1.0) if day_34 else np.nan
    gain_65 = float(row.adjusted_close / row.low_65 - 1.0) if quarter else np.nan
    loss_65 = float(row.adjusted_close / row.high_65 - 1.0) if quarter else np.nan
    atr_10x = False
    extension_ratio = np.nan
    if atr_extension:
        gain_pct = (float(row.adjusted_close) / float(row.sma50) - 1.0) * 100.0
        atr_pct = float(row.atr14) / float(row.adjusted_close) * 100.0
        extension_ratio = gain_pct / atr_pct if gain_pct > 0 and atr_pct > 0 else np.nan
        atr_10x = (
            gain_pct > 0
            and atr_pct > 0
            and _at_least(extension_ratio, policy.atr_extension_threshold)
        )
    signals = SymbolBreadthSignals(
        eligibility=eligibility,
        advancing=advance_decline
        and float(row.adjusted_close) > float(row.prior_adjusted_close),
        declining=advance_decline
        and float(row.adjusted_close) < float(row.prior_adjusted_close),
        unchanged=advance_decline
        and float(row.adjusted_close) == float(row.prior_adjusted_close),
        up_4pct=up_4pct,
        down_4pct=volume_filter and _at_most(daily_return, -0.04),
        up_25pct_quarter=quarter and _at_least(gain_65, 0.25),
        down_25pct_quarter=quarter and _at_most(loss_65, -0.25),
        up_25pct_month=month and _at_least(month_return, 0.25),
        down_25pct_month=month and _at_most(month_return, -0.25),
        up_50pct_month=month and _at_least(month_return, 0.50),
        down_50pct_month=month and _at_most(month_return, -0.50),
        up_13pct_34days=day_34 and _at_least(gain_34, 0.13),
        down_13pct_34days=day_34 and _at_most(loss_34, -0.13),
        new_high_52week=high_low and float(row.adjusted_high) > float(row.previous_251_high),
        new_low_52week=high_low and float(row.adjusted_low) < float(row.previous_251_low),
        t2108_above=t2108 and float(row.adjusted_close) > float(row.sma40),
        atr_10x_extension=atr_10x,
        above_sma200=sma200 and float(row.adjusted_close) > float(row.sma200),
        down_20pct_from_high=off_high and _at_most(ratio_to_high, DOWN_FROM_HIGH_RATIO),
        up_4pct_near_high=up_4pct and off_high and _at_least(ratio_to_high, NEAR_HIGH_RATIO),
        above_sma20=sma20 and float(row.adjusted_close) > float(row.sma20),
        above_sma50=sma50 and float(row.adjusted_close) > float(row.sma50),
        trend_template_entry=template_entry
        and float(row.trend_template) == 1.0
        and float(row.prior_trend_template) == 0.0,
    )
    candidates = {
        "up_4pct": daily_return * 100.0,
        "down_4pct": daily_return * 100.0,
        "up_25pct_quarter": gain_65 * 100.0,
        "down_25pct_quarter": loss_65 * 100.0,
        "up_25pct_month": month_return * 100.0,
        "down_25pct_month": month_return * 100.0,
        "up_50pct_month": month_return * 100.0,
        "down_50pct_month": month_return * 100.0,
        "up_13pct_34days": gain_34 * 100.0,
        "down_13pct_34days": loss_34 * 100.0,
        "atr_10x_extension": float(extension_ratio),
    }
    return SymbolBreadthEvaluation(
        signals=signals,
        daily_change_pct=daily_return * 100.0 if _finite(daily_return) else None,
        qualifying_values=MappingProxyType(
            {
                key: candidates[key]
                for key, definition in BREADTH_CONTRIBUTOR_SIGNALS.items()
                if getattr(signals, definition.signal_attribute)
            }
        ),
    )


def _plain(evaluation):
    return (
        evaluation.signals,
        evaluation.daily_change_pct,
        dict(evaluation.qualifying_values),
    )


def _walk_prices(seed, periods, *, gaps=0.0, end=date(2026, 8, 21)):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end=end, periods=periods)
    returns = rng.choice([-0.06, -0.04, 0.0, 0.04, 0.06], len(index)) + rng.normal(
        0.0, 0.02, len(index)
    )
    close = 20.0 * np.exp(np.cumsum(returns))
    adjusted = close * rng.choice([1.0, 0.5], len(index))
    adjusted[rng.random(len(index)) < gaps] = np.nan
    volume = rng.integers(50_000, 400_000, len(index)).astype(float)
    volume[rng.random(len(index)) < 0.1] = volume[0]
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Adj Close": adjusted,
            "Volume": volume,
        },
        index=index,
    )


def _requested_dates(features):
    sessions = [value.date() for value in features.index]
    first, last = sessions[0], sessions[-1]
    # Weekends and dates outside the history are absent sessions.
    return tuple(
        sorted(
            {
                *sessions,
                first - timedelta(days=10),
                last + timedelta(days=1),
                last + timedelta(days=3),
            }
        )
    )


def _assert_matches_reference(features, dates, market_policy, *, currency_matches):
    evaluated = evaluate_symbol_dates(
        features,
        dates,
        POLICY,
        market_policy,
        stockbee_currency_matches=currency_matches,
    )
    for position, calculation_date in enumerate(dates):
        expected = _reference(
            features,
            calculation_date,
            POLICY,
            market_policy,
            currency_matches=currency_matches,
        )
        assert _plain(evaluated.evaluation_at(position)) == _plain(expected), (
            calculation_date
        )


@pytest.mark.parametrize("market", ["US", "HK", "JP", "KR"])
@pytest.mark.parametrize(
    ("seed", "periods", "gaps"),
    [(1, 320, 0.0), (2, 320, 0.03), (3, 60, 0.0), (4, 25, 0.1), (5, 2, 0.0)],
)
@pytest.mark.parametrize("currency_matches", [True, False])
def test_price_histories_match_the_scalar_formulas(
    market, seed, periods, gaps, currency_matches
):
    features = prepare_feature_frame(_walk_prices(seed, periods, gaps=gaps))

    _assert_matches_reference(
        features,
        _requested_dates(features),
        get_breadth_market_policy(market),
        currency_matches=currency_matches,
    )


_THRESHOLDS = {
    "daily_return": (0.04, -0.04),
    "month_return": (0.25, -0.25, 0.5, -0.5),
}
_EPSILONS = (-3e-12, -1.5e-12, -1e-12, -5e-13, 0.0, 5e-13, 1e-12, 1.5e-12, 3e-12)


def _tie_features(seed):
    """Feature rows sitting within a few 1e-12 of every inclusive threshold."""
    rng = np.random.default_rng(seed)
    rows = 400
    index = pd.bdate_range(end=date(2026, 8, 21), periods=rows)
    close = np.full(rows, 100.0)

    def near(thresholds):
        return rng.choice(thresholds, rows) + rng.choice(_EPSILONS, rows)

    def maybe_missing(values):
        values = values.astype(float)
        values[rng.random(rows) < 0.04] = np.nan
        values[rng.random(rows) < 0.02] = np.inf
        return values

    gain_target = rng.choice([0.13, 0.25], rows) + rng.choice(_EPSILONS, rows)
    loss_target = rng.choice([-0.13, -0.25], rows) + rng.choice(_EPSILONS, rows)
    ratio_target = rng.choice([DOWN_FROM_HIGH_RATIO, NEAR_HIGH_RATIO], rows) * (
        1.0 + rng.choice(_EPSILONS, rows)
    )
    atr_pct = rng.choice([1.0, 2.0, 0.5], rows)
    extension = 10.0 * (1.0 + rng.choice(_EPSILONS, rows))
    sma50 = close / (1.0 + extension * atr_pct / 100.0)
    frame = pd.DataFrame(
        {
            "adjusted_close": maybe_missing(close),
            "prior_adjusted_close": maybe_missing(rng.choice([99.0, 100.0, 101.0], rows)),
            "daily_return": maybe_missing(near(_THRESHOLDS["daily_return"])),
            "volume": maybe_missing(rng.choice([99_999.0, 100_000.0, 150_000.0], rows)),
            "prior_volume": maybe_missing(rng.choice([99_999.0, 100_000.0], rows)),
            "adtv20_local": maybe_missing(
                rng.choice([249_999.0, 250_000.0, 8_000_000.0, 1e9], rows)
            ),
            "adjusted_close_20": maybe_missing(np.full(rows, 90.0)),
            "raw_close_local_20": maybe_missing(rng.choice([0.2, 5.0, 4.99, 500.0], rows)),
            "month_return": maybe_missing(near(_THRESHOLDS["month_return"])),
            "low_34": maybe_missing(close / (1.0 + gain_target)),
            "high_34": maybe_missing(close / (1.0 + loss_target)),
            "low_65": maybe_missing(close / (1.0 + gain_target)),
            "high_65": maybe_missing(close / (1.0 + loss_target)),
            "sma20": maybe_missing(rng.choice([99.0, 100.0, 101.0], rows)),
            "sma40": maybe_missing(rng.choice([99.0, 100.0, 101.0], rows)),
            "sma50": maybe_missing(sma50),
            "sma200": maybe_missing(rng.choice([99.0, 100.0, 101.0], rows)),
            "atr14": maybe_missing(rng.choice([1.0, 0.0, -1.0], rows) * atr_pct),
            "adjusted_high": maybe_missing(rng.choice([104.0, 105.0], rows)),
            "adjusted_low": maybe_missing(rng.choice([89.0, 90.0], rows)),
            "previous_251_high": maybe_missing(np.full(rows, 104.0)),
            "previous_251_low": maybe_missing(np.full(rows, 90.0)),
            "high_252": maybe_missing(close / ratio_target * rng.choice([1.0, -1.0], rows)),
            "trend_template": rng.choice([0.0, 1.0, np.nan], rows),
            "prior_trend_template": rng.choice([0.0, 1.0, np.nan], rows),
        },
        index=index,
    )
    return frame


@pytest.mark.parametrize("market", ["US", "HK", "JP"])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_values_within_tolerance_of_thresholds_match_the_scalar_formulas(market, seed):
    features = _tie_features(seed)
    dates = _requested_dates(features)

    _assert_matches_reference(
        features,
        dates,
        get_breadth_market_policy(market),
        currency_matches=True,
    )
    evaluated = evaluate_symbol_dates(
        features, dates, POLICY, get_breadth_market_policy(market)
    )
    fired = {
        key
        for position in range(len(dates))
        for key in evaluated.evaluation_at(position).qualifying_values
    }
    assert {"up_4pct", "down_4pct", "atr_10x_extension"} <= fired


def test_dates_absent_from_the_history_are_ineligible():
    features = prepare_feature_frame(_walk_prices(7, 40))
    saturday = date(2026, 8, 22)

    evaluation = evaluate_symbol_dates(
        features, (saturday,), POLICY, get_breadth_market_policy("US")
    ).evaluation_at(0)

    assert evaluation.signals == SymbolBreadthSignals(
        eligibility=SymbolMetricEligibility()
    )
    assert evaluation.daily_change_pct is None
    assert dict(evaluation.qualifying_values) == {}


def _engine_case(market, seed):
    rng = np.random.default_rng(seed)
    policy = get_breadth_market_policy(market)
    symbols = [f"S{index:02d}" for index in range(12)]
    prices = {
        symbol: _walk_prices(
            seed * 100 + index,
            int(rng.choice([2, 30, 90, 320])),
            gaps=float(rng.choice([0.0, 0.05])),
        )
        for index, symbol in enumerate(symbols)
    }
    sessions = pd.bdate_range(end=date(2026, 8, 21), periods=30).date
    dates = tuple(sorted({*sessions[::2], date(2026, 8, 22)}))
    currencies = {
        symbol: policy.currency if rng.random() < 0.8 else "XXX" for symbol in symbols
    }
    universes = {}
    for calculation_date in dates:
        members = tuple(
            BreadthUniverseMember(
                symbol,
                currencies[symbol],
                is_common_stock=bool(rng.random() < 0.9),
            )
            for symbol in symbols
            if rng.random() < 0.85
        )
        universes[calculation_date] = BreadthUniverseSnapshot(
            calculation_date=calculation_date,
            members=members,
            broad_signature="test",
        )
    return policy, dates, universes, prices


@pytest.mark.parametrize(("market", "seed"), [("US", 21), ("HK", 22), ("JP", 23)])
def test_engine_totals_equal_the_sum_of_scalar_evaluations(market, seed):
    policy, dates, universes, prices = _engine_case(market, seed)

    batch = BreadthEngine().calculate_with_contributors(
        BreadthEngineRequest(
            market=market,
            dates=dates,
            universes_by_date=universes,
            prices_by_symbol=prices,
            market_policy=policy,
        )
    )

    features = {symbol: prepare_feature_frame(frame) for symbol, frame in prices.items()}
    for calculation_date in dates:
        evaluations = {
            member.symbol: _reference(
                features[member.symbol],
                calculation_date,
                POLICY,
                policy,
                currency_matches=member.currency.upper() == policy.currency,
            )
            for member in universes[calculation_date].members
            if member.is_common_stock
        }
        result = batch.daily_results[calculation_date]
        for field_name, attribute in _ELIGIBILITY_ATTRIBUTES:
            assert getattr(result.eligibility, field_name) == sum(
                getattr(evaluation.signals.eligibility, attribute)
                for evaluation in evaluations.values()
            ), (calculation_date, field_name)
        for field_name, attribute in _VALUE_ATTRIBUTES:
            assert getattr(result.values, field_name) == sum(
                getattr(evaluation.signals, attribute)
                for evaluation in evaluations.values()
            ), (calculation_date, field_name)
        assert result.stockbee_eligibility_signature == (
            hash_point_in_time_universe_symbols(
                tuple(
                    sorted(
                        symbol
                        for symbol, evaluation in evaluations.items()
                        if evaluation.signals.eligibility.stockbee_liquidity
                    )
                )
            )
        )
        contributors = batch.contributor_snapshots[calculation_date].contributors
        assert [
            (item.symbol, item.daily_change_pct, dict(item.signals))
            for item in contributors
        ] == [
            (symbol, evaluation.daily_change_pct, dict(evaluation.qualifying_values))
            for symbol, evaluation in sorted(evaluations.items())
            if evaluation.qualifying_values
        ]


@pytest.mark.parametrize(
    ("seed", "periods", "gaps", "variant"),
    [
        (3, 300, 0.0, "plain"),
        (5, 300, 0.03, "plain"),
        (8, 40, 0.0, "plain"),
        (13, 280, 0.0, "shuffled"),
        (21, 280, 0.02, "new_york_tz"),
        (34, 280, 0.0, "bad_ohlc"),
        (55, 300, 0.0, "nullable"),
        (89, 300, 0.0, "infinite"),
        (144, 300, 0.0, "nullable_infinite_ratio"),
    ],
)
def test_single_date_feature_row_matches_the_full_feature_frame(seed, periods, gaps, variant):
    prices = _walk_prices(seed, periods, gaps=gaps)
    if variant == "shuffled":
        prices = prices.sample(frac=1.0, random_state=seed)
    if variant == "new_york_tz":
        prices.index = prices.index.tz_localize("America/New_York")
    if variant == "nullable":
        prices = prices.astype("Float64")
        prices.iloc[::31, prices.columns.get_loc("Adj Close")] = pd.NA
        prices.iloc[::37, prices.columns.get_loc("High")] = pd.NA
    if variant == "infinite":
        # pandas rolling reads ±inf as missing; the single-date windows must too.
        prices.iloc[-30, prices.columns.get_loc("Adj Close")] = np.inf
        prices.iloc[-60, prices.columns.get_loc("High")] = np.inf
        prices.iloc[-90, prices.columns.get_loc("Low")] = -np.inf
    if variant == "nullable_infinite_ratio":
        prices = prices.astype("Float64")
        prices.iloc[-30, prices.columns.get_loc("Close")] = np.inf
        prices.iloc[-30, prices.columns.get_loc("Adj Close")] = np.inf
    if variant == "bad_ohlc":
        prices.iloc[::17, prices.columns.get_loc("Volume")] = -1.0
        prices.iloc[::23, prices.columns.get_loc("Close")] = 0.0
        prices.iloc[::29, prices.columns.get_loc("High")] = np.nan
    features = prepare_feature_frame(prices)
    if variant == "nullable_infinite_ratio":
        assert pd.isna(features["high_252"].iloc[-1])

    for session in _requested_dates(features):
        np.testing.assert_array_equal(
            feature_row_at(prices, session),
            feature_rows(features, (session,)),
            err_msg=str(session),
        )

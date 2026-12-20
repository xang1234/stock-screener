"""CustomScanner scores a failing filter at zero and never drops an enabled one."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.ports import CanonicalStockRsSource
from app.scanners.base_screener import StockData
from app.scanners.custom_scanner import CustomScanner


def _stock(
    *,
    fundamentals: dict | None = None,
    quarterly_growth: dict | None = None,
    close: float = 100.0,
    high: float | None = None,
    rs_rating: int | None = None,
) -> StockData:
    closes = np.full(260, close)
    data = StockData(
        symbol="TEST",
        market="US",
        price_data=pd.DataFrame(
            {
                "Open": closes,
                "High": np.full(260, close if high is None else high),
                "Low": closes,
                "Close": closes,
                "Volume": np.full(260, 1_000_000.0),
            },
            index=pd.bdate_range(end="2026-10-16", periods=260),
        ),
        benchmark_data=pd.DataFrame(),
        fundamentals=fundamentals,
        quarterly_growth=quarterly_growth,
    )
    if rs_rating is not None:
        data.rs_source = CanonicalStockRsSource(
            formula_version=BALANCED_RS_FORMULA_VERSION,
            run_id=1,
            universe_size=5000,
            ratings={"rs_rating": rs_rating},
        )
    return data


def _scan(data: StockData, **filters):
    return CustomScanner().scan_stock("TEST", data, {"custom_filters": filters})


@pytest.mark.parametrize(
    ("filters", "name", "max_points", "reason"),
    [
        ({"market_cap_min": 1}, "market_cap", 10.0, "missing_fundamentals"),
        ({"market_cap_max": 10**12}, "market_cap", 10.0, "missing_fundamentals"),
        ({"debt_to_equity_max": 1.0}, "debt_to_equity", 10.0, "missing_fundamentals"),
        ({"sectors": ["Technology"]}, "sector", 10.0, "missing_fundamentals"),
        ({"exclude_industries": ["Tobacco"]}, "industry_exclusion", 10.0, "missing_fundamentals"),
        ({"eps_growth_min": 20}, "eps_growth", 15.0, "missing_quarterly_growth"),
        ({"sales_growth_min": 15}, "sales_growth", 15.0, "missing_quarterly_growth"),
    ],
)
def test_an_enabled_filter_without_its_data_fails_instead_of_dropping_out(
    filters, name, max_points, reason
):
    result = _scan(_stock(), price_min=1, **filters)

    assert result.details["filter_results"][name] == {
        "passes": False,
        "points": 0.0,
        "max_points": max_points,
        "reason": reason,
    }
    assert result.score == pytest.approx(10.0 / (10.0 + max_points) * 100)
    assert result.passes is False


def test_a_stock_below_an_rs_minimum_above_90_earns_no_rs_points():
    result = _scan(_stock(rs_rating=92), rs_rating_min=95)

    rs = result.details["filter_results"]["rs_rating"]
    assert (rs["passes"], rs["points"]) == (False, 0.0)
    assert result.score == 0.0


def test_a_stock_meeting_an_rs_minimum_above_90_earns_full_rs_points():
    result = _scan(_stock(rs_rating=96), rs_rating_min=95)

    rs = result.details["filter_results"]["rs_rating"]
    assert (rs["passes"], rs["points"]) == (True, 15.0)


def test_a_stock_outside_a_tight_52w_high_window_earns_no_points():
    # 4% below the high, with the window set to 3%.
    result = _scan(_stock(close=96.0, high=100.0), near_52w_high=3)

    near = result.details["filter_results"]["near_52w_high"]
    assert (near["passes"], near["points"]) == (False, 0.0)
    assert result.score == 0.0


def test_a_stock_inside_a_5pct_52w_high_window_earns_full_points():
    result = _scan(_stock(close=96.0, high=100.0), near_52w_high=5)

    near = result.details["filter_results"]["near_52w_high"]
    assert (near["passes"], near["points"]) == (True, 10.0)


def test_a_zero_52w_high_fails_the_proximity_filter():
    result = _scan(_stock(close=50.0, high=0.0), near_52w_high=15)

    near = result.details["filter_results"]["near_52w_high"]
    assert (near["passes"], near["points"]) == (False, 0.0)


@pytest.mark.parametrize("de_max", [1.0, 0.0])
def test_negative_debt_to_equity_fails_and_keeps_the_score_in_range(de_max):
    # Negative D/E means negative shareholder equity, not zero debt.
    result = _scan(
        _stock(fundamentals={"debt_to_equity": -5.0}), debt_to_equity_max=de_max
    )

    de = result.details["filter_results"]["debt_to_equity"]
    assert (de["passes"], de["points"]) == (False, 0.0)
    assert result.score == 0.0


def test_zero_debt_to_equity_meets_a_zero_maximum():
    result = _scan(_stock(fundamentals={"debt_to_equity": 0.0}), debt_to_equity_max=0.0)

    de = result.details["filter_results"]["debt_to_equity"]
    assert (de["passes"], de["points"]) == (True, 10.0)


@pytest.mark.parametrize(
    ("filters", "growth", "name"),
    [
        ({"eps_growth_min": -10}, {"eps_growth_qq": -15.0}, "eps_growth"),
        ({"sales_growth_min": -10}, {"sales_growth_qq": -15.0}, "sales_growth"),
    ],
)
def test_growth_below_a_negative_minimum_earns_no_points(filters, growth, name):
    result = _scan(_stock(quarterly_growth=growth), **filters)

    growth_result = result.details["filter_results"][name]
    assert (growth_result["passes"], growth_result["points"]) == (False, 0.0)
    assert result.score == 0.0


def test_an_absent_debt_to_equity_fails_like_a_null_one():
    """Cached payloads drop empty fields, so the key itself can be missing."""
    result = _scan(_stock(fundamentals={"market_cap": 1e9}), debt_to_equity_max=0.5)

    de = result.details["filter_results"]["debt_to_equity"]
    assert de["passes"] is False
    assert de["points"] == 0.0

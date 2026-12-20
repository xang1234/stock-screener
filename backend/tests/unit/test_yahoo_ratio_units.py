"""Both Yahoo readers must store ratios in the units Finviz uses (#933).

Return on equity and margins are percentage points, debt/equity is a ratio.
The raw values are what ``yfinance==0.2.66`` returned on 2026-12-20.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import yfinance_service as ymod
from app.services.bulk_data_fetcher import BulkDataFetcher

SAMSUNG = {
    "returnOnEquity": 0.41577,
    "profitMargins": 0.35808998,
    "operatingMargins": 0.46132,
    "heldPercentInstitutions": 0.37,
    "debtToEquity": 2.799,
}


def _single_symbol(monkeypatch, info: dict) -> dict | None:
    svc = ymod.YFinanceService(rate_limiter=SimpleNamespace(), eps_rating_service=SimpleNamespace())
    monkeypatch.setattr(ymod.yf, "Ticker", lambda symbol: SimpleNamespace(info=info))
    monkeypatch.setattr(svc, "_wait_for_yfinance_rate_limit", lambda: None)
    monkeypatch.setattr(svc, "_extract_eps_rating_data", lambda ticker: {})
    return svc.get_fundamentals("005930.KS")


def _bulk(info: dict) -> dict:
    fetcher = BulkDataFetcher.__new__(BulkDataFetcher)  # no __init__: no clients
    fetcher._extract_earnings_calendar = lambda ticker, *, symbol=None: {}
    market_state = {"marketCap": 1e12, "sharesOutstanding": 1e9, "currentPrice": 100.0}
    return fetcher._extract_fundamentals(None, {**market_state, **info})


def test_the_single_symbol_path_stores_percentage_points(monkeypatch):
    result = _single_symbol(monkeypatch, SAMSUNG)

    assert result["roe"] == pytest.approx(41.58)
    assert result["profit_margin"] == pytest.approx(35.81)
    assert result["operating_margin"] == pytest.approx(46.13)


def test_the_bulk_path_stores_percentage_points():
    result = _bulk(SAMSUNG)

    assert result["roe"] == pytest.approx(41.58)
    assert result["profit_margin"] == pytest.approx(35.81)
    assert result["operating_margin"] == pytest.approx(46.13)


def test_both_paths_read_assets_return_gross_margin_and_liquidity(monkeypatch):
    """Moutai, 600519.SS (#938)."""
    info = {"returnOnAssets": 0.22198, "grossMargins": 0.89885, "currentRatio": 7.187, "quickRatio": 1.386}

    for result in (_single_symbol(monkeypatch, info), _bulk(info)):
        assert result["roa"] == pytest.approx(22.2)
        assert result["gross_margin"] == pytest.approx(89.89)  # 89.885 rounded
        assert result["current_ratio"] == 7.187
        assert result["quick_ratio"] == 1.386


@pytest.mark.parametrize(
    "gross, net, operating, stored",
    [
        pytest.param(0.0, 0.34592, 0.44787997, (None, 34.59, 44.79), id="JPM-bank"),
        pytest.param(0.0, 0.0, 0.0, (None, None, None), id="QS-no-revenue"),
        # Gross loss 5.2 and net loss 7.0 times revenue.
        pytest.param(0.0, 0.0, -7.34169, (None, None, -734.17), id="RXRX-large-loss"),
        pytest.param(0.93097, 0.0, -5.75002, (93.1, None, -575.0), id="688382.SS-large-net-loss"),
        pytest.param(-0.43012002, -0.71016, -0.67042, (-43.01, -71.02, -67.04), id="LUOYF-real-loss"),
        # Net income 443,629 on revenue of 17.9bn: a real margin that rounds to zero.
        pytest.param(0.07403, 2.0000001e-05, 0.01859, (7.4, 0.0, 1.86), id="688005.SS-break-even"),
    ],
)
def test_both_paths_store_a_placeholder_zero_margin_as_missing(monkeypatch, gross, net, operating, stored):
    """Yahoo sends exactly 0.0 for a margin it does not have (#943)."""
    info = {"grossMargins": gross, "profitMargins": net, "operatingMargins": operating}

    for result in (_single_symbol(monkeypatch, info), _bulk(info)):
        assert tuple(result.get(f) for f in ("gross_margin", "profit_margin", "operating_margin")) == stored


# AAPL's balance sheet gives 0.8429 for the same date.
@pytest.mark.parametrize("raw, ratio", [(84.286, 0.8429), (112.774, 1.1277), (0.0, 0.0)])
def test_both_paths_store_debt_to_equity_as_a_ratio(monkeypatch, raw, ratio):
    info = {"debtToEquity": raw}

    for result in (_single_symbol(monkeypatch, info), _bulk(info)):
        assert result["debt_to_equity"] == pytest.approx(ratio)


def test_a_loss_keeps_its_sign(monkeypatch):
    info = {"returnOnEquity": -0.101, "profitMargins": -1.5}

    for result in (_single_symbol(monkeypatch, info), _bulk(info)):
        assert result["roe"] == pytest.approx(-10.1)
        assert result["profit_margin"] == pytest.approx(-150.0)


@pytest.mark.parametrize("raw", [None, "Infinity", float("nan"), float("inf")])
def test_an_unreadable_ratio_is_missing_and_costs_no_other_field(monkeypatch, raw):
    info = {
        "returnOnEquity": raw,
        "debtToEquity": raw,
        "heldPercentInstitutions": raw,
        "profitMargins": 0.1,
    }

    for result in (_single_symbol(monkeypatch, info), _bulk(info)):
        assert result.get("roe") is None
        assert result.get("debt_to_equity") is None
        assert result.get("institutional_ownership") is None
        assert result["profit_margin"] == pytest.approx(10.0)

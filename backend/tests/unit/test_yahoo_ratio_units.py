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
    result = _bulk({**SAMSUNG, "returnOnAssets": 0.2, "grossMargins": 0.5})

    assert result["roa"] == pytest.approx(20.0)
    assert result["gross_margin"] == pytest.approx(50.0)
    assert result["roe"] == pytest.approx(41.58)
    assert result["profit_margin"] == pytest.approx(35.81)
    assert result["operating_margin"] == pytest.approx(46.13)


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

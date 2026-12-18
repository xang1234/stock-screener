"""A symbol the store cannot persist is not a refreshed symbol."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.price_refresh_execution import classify_price_refresh_batch
from app.services.price_refresh_planning import PriceRefreshJob, PriceRefreshJobKind
from app.services.price_row_normalization import has_storable_rows


def _job() -> PriceRefreshJob:
    return PriceRefreshJob(
        kind=PriceRefreshJobKind.STALE, symbols=("SUSP", "OK"), period="7d"
    )


def _all_nan_frame() -> pd.DataFrame:
    rows = pd.to_datetime(["2026-06-08", "2026-06-09"])
    return pd.DataFrame(
        {
            "Open": [np.nan, np.nan],
            "High": [np.nan, np.nan],
            "Low": [np.nan, np.nan],
            "Close": [np.nan, np.nan],
            "Volume": [0, 0],
        },
        index=rows,
    )


def _good_frame() -> pd.DataFrame:
    rows = pd.to_datetime(["2026-06-08", "2026-06-09"])
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0],
            "High": [11.0, 12.0],
            "Low": [9.5, 10.5],
            "Close": [10.5, 11.5],
            "Volume": [1000, 1200],
        },
        index=rows,
    )


def test_has_storable_rows_rejects_an_all_nan_frame():
    assert has_storable_rows(_all_nan_frame()) is False
    assert has_storable_rows(_good_frame()) is True
    assert has_storable_rows(_good_frame().iloc[0:0]) is False


def test_symbol_without_storable_rows_is_a_failure_not_a_refresh():
    batch = classify_price_refresh_batch(
        batch_number=1,
        total_batches=1,
        job=_job(),
        symbols=("SUSP", "OK"),
        batch_results={
            "SUSP": {"has_error": False, "price_data": _all_nan_frame()},
            "OK": {"has_error": False, "price_data": _good_frame()},
        },
        market_for_symbol=lambda _symbol: "US",
    )

    assert batch.successes == ("OK",)
    assert batch.failures == ("SUSP",)
    assert batch.failure_details["SUSP"] == "No storable rows returned"
    assert batch.refreshed_by_market == {"US": 1}

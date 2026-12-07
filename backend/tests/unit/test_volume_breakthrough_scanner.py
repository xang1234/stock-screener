"""VolumeBreakthroughScanner measures the since-IPO high from the real IPO date."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from app.scanners.base_screener import StockData
from app.scanners.volume_breakthrough_scanner import VolumeBreakthroughScanner


def test_a_mature_stocks_since_ipo_high_covers_its_whole_history():
    # Five years of 1M-share days, a 10M spike early on, and 5M today. The
    # IPO was long before the history starts, so no bar is a stabilization
    # day and the early spike stays in the since-IPO window.
    bars = 1300
    volume = np.full(bars, 1_000_000.0)
    volume[50] = 10_000_000.0
    volume[-1] = 5_000_000.0
    close = np.full(bars, 50.0)
    data = StockData(
        symbol="OLD",
        market="US",
        price_data=pd.DataFrame(
            {"Open": close, "High": close, "Low": close, "Close": close, "Volume": volume},
            index=pd.bdate_range(end="2026-10-16", periods=bars),
        ),
        benchmark_data=pd.DataFrame(),
        fundamentals={"ipo_date": date(2000, 1, 3)},
    )

    result = VolumeBreakthroughScanner().scan_stock("OLD", data)

    assert result.details["since_ipo_high_volume"] == 10_000_000
    assert result.details["is_since_ipo_high"] is False
    assert result.details["is_one_year_high"] is True

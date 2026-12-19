from __future__ import annotations

from app.services.finviz_parser import FinvizParser


def test_a_fund_quote_without_a_sector_leaves_the_field_out():
    """A None would overwrite the sector and industry the universe already knows."""
    normalized = FinvizParser.normalize_fundamentals(
        {"Sector": None, "Industry": None, "Country": None, "Beta": "1.01"}
    )

    assert normalized["beta"] == 1.01
    assert not {"sector", "industry", "country"} & normalized.keys()

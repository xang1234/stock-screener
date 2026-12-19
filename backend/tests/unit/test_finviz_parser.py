from __future__ import annotations

import pytest

from app.services.finviz_parser import FinvizParser


def test_a_fund_quote_without_a_sector_leaves_the_field_out():
    """A None would overwrite the sector and industry the universe already knows."""
    normalized = FinvizParser.normalize_fundamentals(
        {"Sector": None, "Industry": None, "Country": None, "Beta": "1.01"}
    )

    assert normalized["beta"] == 1.01
    assert not {"sector", "industry", "country"} & normalized.keys()


@pytest.mark.parametrize(
    ("text", "number"),
    [("1.07B", 1_070_000_000), ("2.01M", 2_010_000), ("4908.39B", 4_908_390_000_000), ("12.5", 12.5)],
)
def test_a_scaled_number_is_whole(text, number):
    """1.07 * 1e9 is 1070000000.0000001, which the API's integer market cap rejects."""
    assert FinvizParser.parse_number_with_suffix(text) == number

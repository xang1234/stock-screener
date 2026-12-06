import pandas as pd
import pytest

from app.services.eps_rating_service import EPSRatingService


@pytest.fixture
def service():
    return EPSRatingService()


def _quarterly(eps_by_date):
    return pd.DataFrame(
        [list(eps_by_date.values())],
        index=["Diluted EPS"],
        columns=pd.to_datetime(list(eps_by_date)),
    )


def test_cagr_penalizes_eps_collapsing_to_zero(service):
    # Earnings went from 2.00 to exactly 0: deterioration, not +50% growth.
    annual = [(2025, 0.0), (2024, 1.0), (2023, 1.5), (2022, 1.8), (2021, 2.0)]

    assert service.calculate_5yr_cagr(annual) == (-50.0, 5)


def test_cagr_compounds_over_elapsed_years_not_row_count(service):
    # Two reports four years apart: 4x over 4 years is ~41.42%/yr, not 300%.
    assert service.calculate_5yr_cagr([(2025, 4.0), (2021, 1.0)]) == (41.42, 2)


def test_cagr_ignores_duplicate_fiscal_years(service):
    # A fiscal-year change reports 2024 twice: three distinct years, two elapsed.
    annual = [(2025, 4.0), (2024, 2.0), (2024, 2.0), (2023, 1.0)]

    assert service.calculate_5yr_cagr(annual) == (100.0, 3)


def test_quarterly_yoy_matches_quarters_by_date(service):
    # Columns arrive oldest first and 2024-09-30 is missing: Q1 has no
    # year-ago quarter, Q2 compares against 2024-06-30.
    quarterly = _quarterly(
        {
            "2024-06-30": 1.0,
            "2024-12-31": 1.0,
            "2025-03-31": 1.5,
            "2025-06-30": 2.0,
            "2025-09-30": 3.0,
        }
    )

    assert service.extract_quarterly_yoy_growth(quarterly) == (None, 100.0)


def test_quarterly_yoy_on_a_complete_history(service):
    quarterly = _quarterly(
        {
            "2025-09-30": 3.0,
            "2025-06-30": 2.0,
            "2025-03-31": 1.5,
            "2024-12-31": 1.2,
            "2024-09-30": 2.0,
            "2024-06-30": 1.6,
        }
    )

    assert service.extract_quarterly_yoy_growth(quarterly) == (50.0, 25.0)


def test_percentile_ranks_skip_non_finite_scores(service):
    ranks = service.calculate_percentile_ranks(
        {"A": 1.0, "B": 2.0, "NAN": float("nan"), "INF": float("inf"), "NONE": None}
    )

    assert ranks == {"A": 0, "B": 50}


def test_percentile_ranks_split_ties_and_cap_at_99(service):
    assert service.calculate_percentile_ranks(
        {"a": 10.0, "b": 20.0, "c": 20.0, "d": 30.0}
    ) == {"a": 0, "b": 37, "c": 37, "d": 75}

    ranks = service.calculate_percentile_ranks({f"S{i}": float(i) for i in range(200)})
    assert (ranks["S0"], ranks["S100"], ranks["S199"]) == (0, 50, 99)


def test_non_finite_eps_inputs_are_rejected_in_cagr_and_quarterly_yoy(service):
    quarterly = _quarterly({"2025-09-30": 2.0, "2024-09-30": float("inf")})

    assert service.extract_quarterly_yoy_growth(quarterly) == (None, None)
    assert service.calculate_5yr_cagr([(2025, float("inf")), (2021, 1.0)]) == (None, 0)
    assert service.calculate_5yr_cagr([(2025, 2.0), (2021, float("-inf"))]) == (None, 0)

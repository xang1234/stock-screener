"""Unit rules for percentage and ratio fields, shared by every provider path.

``stock_fundamentals`` follows Finviz: percentages are percentage points (41.6
means 41.6 %) and debt/equity is a ratio (0.5 means 0.5). Yahoo's quote summary
mixes three units.

``returnOnEquity``, ``returnOnAssets``, ``*Margins``, ``*Growth``,
``payoutRatio`` and ``heldPercent*`` are decimal fractions. ``debtToEquity`` is
a percentage (AAPL 84.286 vs ``totalDebt`` / book equity 0.8429).

``dividendYield`` is already in percentage points (measured with the pinned
``yfinance==0.2.66`` against ``dividendRate / price``: AAPL 0.31 vs 0.3157 %,
KO 2.27 vs 2.2739 %), while ``trailingAnnualDividendYield`` is a decimal
fraction. Every provider path that reads the key must use this helper, so the
unit cannot drift between the single-symbol and the bulk path.
"""

from __future__ import annotations

import math
from typing import Any, Optional

#: A yield above this is a unit error or garbage, not a measurement. Kept
#: generous: one-off special dividends have produced three-digit yields.
MAX_PLAUSIBLE_YIELD_PERCENT = 1_000.0


def _finite_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def fraction_to_percentage_points(value: Any) -> Optional[float]:
    """Convert a decimal fraction (0.416 -> 41.6); ``None`` if it is not a number."""
    parsed = _finite_float(value)
    return None if parsed is None else round(parsed * 100, 2)


def margin_to_percentage_points(value: Any) -> Optional[float]:
    """Convert a Yahoo margin; an exact 0.0 means Yahoo has none, so ``None``.

    Yahoo sends 0.0 for a company without revenue, for a bank's gross margin,
    and for a gross or net margin below about -300 %. Of 639 symbols on
    2026-12-20, 154 had such a zero and only three could be real, each on
    revenue of 20,000 or less (#943). A company near break-even gets a small
    number (688005.SS 0.00002), which is kept.
    """
    return fraction_to_percentage_points(value or None)


def percentage_to_ratio(value: Any) -> Optional[float]:
    """Convert a percentage (84.286 -> 0.8429); ``None`` if it is not a number."""
    parsed = _finite_float(value)
    return None if parsed is None else round(parsed / 100, 4)


def as_percentage_points(value: Optional[float]) -> Optional[float]:
    """Return a percentage-point value unchanged, or ``None`` if it is not one.

    ``None`` stays ``None``, a real ``0`` stays ``0`` (a non-payer is an answer,
    not a gap), and a non-numeric, non-finite, negative or implausibly large
    value becomes ``None`` instead of a plausible-looking number.
    """
    parsed = _finite_float(value)
    if parsed is None or parsed < 0 or parsed > MAX_PLAUSIBLE_YIELD_PERCENT:
        return None
    return parsed

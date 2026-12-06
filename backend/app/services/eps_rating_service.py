"""
EPS Rating Service for IBD-style earnings quality score calculation.

Calculates an EPS Rating (0-99 percentile) that measures earnings quality by combining:
- Long-term growth (5-year CAGR) - 40% weight
- Short-term acceleration (recent 2 quarters YoY growth) - 50% weight
- Acceleration bonus (reward for accelerating growth) - 10% weight

Formula:
    raw_score = 0.40 * CAGR_5yr + 0.50 * avg(Q1_YoY, Q2_YoY) + 0.10 * (Q1_YoY - Q2_YoY)
"""
import logging
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class EPSRatingService:
    """
    Service for calculating IBD-style EPS Ratings.

    The EPS Rating measures earnings quality by combining:
    - CAGR (5-year compound annual growth rate) - 40% weight
    - Recent quarterly YoY growth - 50% weight
    - Acceleration bonus - 10% weight
    """

    # Weights for composite score
    ALPHA = 0.40  # 5-year CAGR weight
    BETA = 0.50   # Quarterly avg weight
    GAMMA = 0.10  # Acceleration bonus

    # Capping thresholds for extreme values
    MAX_GROWTH_PCT = 500.0   # Cap extreme growth at 500%
    MIN_GROWTH_PCT = -100.0  # Floor at -100%

    def extract_annual_eps_history(self, annual_income_stmt: pd.DataFrame) -> List[Tuple[int, float]]:
        """
        Extract annual EPS values from yfinance income_stmt DataFrame.

        Args:
            annual_income_stmt: DataFrame from ticker.income_stmt (annual)

        Returns:
            List of (year, eps_value) tuples sorted by year descending (most recent first)
        """
        if annual_income_stmt is None or annual_income_stmt.empty:
            return []

        try:
            # Find EPS row (Diluted EPS preferred)
            eps_row = None
            for idx in annual_income_stmt.index:
                idx_str = str(idx).lower()
                if 'diluted eps' in idx_str or 'dilutedeps' in idx_str:
                    eps_row = idx
                    break

            if eps_row is None:
                for idx in annual_income_stmt.index:
                    idx_str = str(idx).lower()
                    if 'basic eps' in idx_str or 'basiceps' in idx_str:
                        eps_row = idx
                        break

            if eps_row is None:
                logger.debug("No EPS row found in annual income statement")
                return []

            # Extract EPS values by year
            eps_history = []
            for col in annual_income_stmt.columns:
                try:
                    year = col.year if hasattr(col, 'year') else int(str(col)[:4])
                    eps_value = annual_income_stmt.loc[eps_row, col]

                    if pd.notna(eps_value):
                        eps_history.append((year, float(eps_value)))
                except Exception as e:
                    logger.debug(f"Error extracting EPS for column {col}: {e}")
                    continue

            # Sort by year descending (most recent first)
            eps_history.sort(key=lambda x: x[0], reverse=True)

            return eps_history

        except Exception as e:
            logger.debug(f"Error extracting annual EPS history: {e}")
            return []

    def calculate_5yr_cagr(self, annual_eps: List[Tuple[int, float]]) -> Tuple[Optional[float], int]:
        """
        Calculate 5-year compound annual growth rate from annual EPS data.

        CAGR = ((end_value / start_value) ^ (1/n)) - 1

        Args:
            annual_eps: List of (year, eps_value) tuples sorted by year descending

        Returns:
            Tuple of (cagr_percentage, years_available)
        """
        # One entry per fiscal year, most recent first. A repeated year keeps
        # its first entry, the latest column in yfinance's newest-first order.
        by_year: Dict[int, float] = {}
        for year, eps in sorted(annual_eps or [], key=lambda item: item[0], reverse=True):
            by_year.setdefault(year, eps)
        annual_eps = list(by_year.items())
        if len(annual_eps) < 2:
            return None, 0

        # Get start and end values
        years_available = min(len(annual_eps), 5)

        # Most recent value (end)
        end_value = annual_eps[0][1]

        # Value from n years ago (start)
        start_idx = years_available - 1
        start_value = annual_eps[start_idx][1]

        # Handle edge cases
        if (
            start_value is None
            or end_value is None
            or not math.isfinite(start_value)
            or not math.isfinite(end_value)
        ):
            return None, 0

        # For negative to positive or very small denominators
        if abs(start_value) < 0.01:
            # If earnings went from near-zero to positive, that's strong growth
            if end_value > 0.5:
                return min(self.MAX_GROWTH_PCT, 100.0), years_available
            return None, years_available

        try:
            # Standard CAGR calculation
            if start_value > 0 and end_value > 0:
                # Both positive: standard CAGR
                ratio = end_value / start_value
                # Distinct years, so at least one year has elapsed.
                n_years = annual_eps[0][0] - annual_eps[start_idx][0]
                cagr = (pow(ratio, 1.0 / n_years) - 1) * 100
            elif start_value < 0 and end_value > 0:
                # Turnaround: went from loss to profit
                # Calculate improvement rate
                improvement = (end_value - start_value) / abs(start_value)
                cagr = min(improvement * 20, self.MAX_GROWTH_PCT)  # Scale and cap
            elif start_value > 0 and end_value <= 0:
                # Deterioration: went from profit to loss
                cagr = max(-100.0, -50.0)  # Significant penalty
            else:
                # Both negative: check if losses are improving
                if abs(end_value) < abs(start_value):
                    # Losses shrinking
                    improvement = (abs(start_value) - abs(end_value)) / abs(start_value)
                    cagr = improvement * 50  # Moderate bonus
                else:
                    # Losses growing
                    cagr = -25.0  # Penalty

            # Cap extreme values
            cagr = max(self.MIN_GROWTH_PCT, min(self.MAX_GROWTH_PCT, cagr))

            return round(cagr, 2), years_available

        except Exception as e:
            logger.debug(f"Error calculating CAGR: {e}")
            return None, 0

    def extract_quarterly_yoy_growth(self, quarterly_income_stmt: pd.DataFrame) -> Tuple[Optional[float], Optional[float]]:
        """
        Extract most recent 2 quarters' YoY EPS growth from quarterly income statement.

        Args:
            quarterly_income_stmt: DataFrame from ticker.quarterly_income_stmt

        Returns:
            Tuple of (q1_yoy_growth, q2_yoy_growth) as percentages
        """
        if quarterly_income_stmt is None or quarterly_income_stmt.empty:
            return None, None

        try:
            # Find EPS row
            eps_row = None
            for idx in quarterly_income_stmt.index:
                idx_str = str(idx).lower()
                if 'diluted eps' in idx_str or 'dilutedeps' in idx_str:
                    eps_row = idx
                    break

            if eps_row is None:
                for idx in quarterly_income_stmt.index:
                    idx_str = str(idx).lower()
                    if 'basic eps' in idx_str or 'basiceps' in idx_str:
                        eps_row = idx
                        break

            if eps_row is None:
                return None, None

            # yfinance can skip a quarter or list columns oldest first, so pair
            # each of the two latest quarters with the column closest to a year
            # earlier, and only within 365 +/- 45 days.
            eps = quarterly_income_stmt.loc[eps_row]
            dates = pd.to_datetime(eps.index, errors="coerce")
            eps = pd.Series(eps.to_numpy(), index=dates)[dates.notna()].sort_index(ascending=False)

            def yoy(position: int) -> Optional[float]:
                if position >= len(eps):
                    return None
                offsets = np.abs((eps.index[position] - eps.index).days.to_numpy() - 365)
                match = int(np.argmin(offsets))
                recent, year_ago = eps.iloc[position], eps.iloc[match]
                if offsets[match] > 45 or pd.isna(recent) or pd.isna(year_ago):
                    return None
                recent_val, year_ago_val = float(recent), float(year_ago)
                if not math.isfinite(recent_val) or not math.isfinite(year_ago_val) or abs(year_ago_val) <= 0.01:
                    return None
                growth = ((recent_val - year_ago_val) / abs(year_ago_val)) * 100
                if not math.isfinite(growth):
                    return None
                return round(max(self.MIN_GROWTH_PCT, min(self.MAX_GROWTH_PCT, growth)), 2)

            return yoy(0), yoy(1)

        except Exception as e:
            logger.debug(f"Error extracting quarterly YoY growth: {e}")
            return None, None

    def calculate_raw_score(
        self,
        cagr_5yr: Optional[float],
        q1_yoy: Optional[float],
        q2_yoy: Optional[float]
    ) -> Optional[float]:
        """
        Calculate raw composite EPS score before percentile ranking.

        Formula:
            raw_score = ALPHA * CAGR_5yr + BETA * avg(Q1_YoY, Q2_YoY) + GAMMA * (Q1_YoY - Q2_YoY)

        Where:
            ALPHA = 0.40 (5-year CAGR weight)
            BETA = 0.50 (quarterly avg weight)
            GAMMA = 0.10 (acceleration bonus)

        Args:
            cagr_5yr: 5-year CAGR percentage
            q1_yoy: Most recent quarter YoY growth percentage
            q2_yoy: Prior quarter YoY growth percentage

        Returns:
            Raw score (unbounded, will be percentile-ranked later)
        """
        # Need at least quarterly data
        if q1_yoy is None and q2_yoy is None:
            return None

        # Calculate quarterly average
        if q1_yoy is not None and q2_yoy is not None:
            quarterly_avg = (q1_yoy + q2_yoy) / 2
            acceleration = q1_yoy - q2_yoy
        elif q1_yoy is not None:
            quarterly_avg = q1_yoy
            acceleration = 0
        else:
            quarterly_avg = q2_yoy
            acceleration = 0

        # Use CAGR if available, otherwise use quarterly as proxy
        cagr_component = cagr_5yr if cagr_5yr is not None else quarterly_avg

        # Calculate raw score
        raw_score = (
            self.ALPHA * cagr_component +
            self.BETA * quarterly_avg +
            self.GAMMA * acceleration
        )

        return round(raw_score, 2)

    def calculate_eps_rating_data(
        self,
        annual_income_stmt: pd.DataFrame,
        quarterly_income_stmt: pd.DataFrame
    ) -> Dict:
        """
        Calculate all EPS rating components for a single stock.

        Args:
            annual_income_stmt: DataFrame from ticker.income_stmt
            quarterly_income_stmt: DataFrame from ticker.quarterly_income_stmt

        Returns:
            Dict with all EPS rating fields:
            {
                'eps_5yr_cagr': float or None,
                'eps_q1_yoy': float or None,
                'eps_q2_yoy': float or None,
                'eps_raw_score': float or None,
                'eps_years_available': int
            }
        """
        result = {
            'eps_5yr_cagr': None,
            'eps_q1_yoy': None,
            'eps_q2_yoy': None,
            'eps_raw_score': None,
            'eps_years_available': 0
        }

        # Extract annual EPS history and calculate CAGR
        annual_eps = self.extract_annual_eps_history(annual_income_stmt)
        cagr, years = self.calculate_5yr_cagr(annual_eps)
        result['eps_5yr_cagr'] = cagr
        result['eps_years_available'] = years

        # Extract quarterly YoY growth
        q1_yoy, q2_yoy = self.extract_quarterly_yoy_growth(quarterly_income_stmt)
        result['eps_q1_yoy'] = q1_yoy
        result['eps_q2_yoy'] = q2_yoy

        # Calculate raw score
        raw_score = self.calculate_raw_score(cagr, q1_yoy, q2_yoy)
        result['eps_raw_score'] = raw_score

        return result

    def calculate_percentile_ranks(
        self,
        raw_scores: Dict[str, float]
    ) -> Dict[str, int]:
        """
        Calculate percentile ranks (0-99) for all stocks based on raw scores.

        Args:
            raw_scores: Dict mapping symbol to raw_score

        Returns:
            Dict mapping symbol to eps_rating (0-99)
        """
        if not raw_scores:
            return {}

        valid_scores = {
            symbol: float(score)
            for symbol, score in raw_scores.items()
            if score is not None and math.isfinite(score)
        }
        if not valid_scores:
            return {}

        scores = np.fromiter(valid_scores.values(), dtype=float, count=len(valid_scores))
        ordered = np.sort(scores)
        below = np.searchsorted(ordered, scores, side="left")
        equal = np.searchsorted(ordered, scores, side="right") - below
        # Mid-rank percentile of each score, truncated to the 0-99 scale.
        percentile = (below + 0.5 * (equal - 1)) / len(scores) * 100
        ratings = np.clip(percentile.astype(int), 0, 99)
        return dict(zip(valid_scores, ratings.tolist()))

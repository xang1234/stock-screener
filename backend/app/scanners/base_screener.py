"""
Base screener abstractions for multi-screener architecture.

Provides the foundation for implementing multiple screening strategies:
- BaseStockScreener: Abstract base class for all screeners
- DataRequirements: Specifies what data a screener needs
- ScreenerResult: Standardized result format from screeners
- StockData: Container for all fetched stock data
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from app.analysis.patterns.legacy_vcp_detection import VCPDetector
from app.analysis.patterns.rs_line import RsLineLeadershipSnapshot
from app.domain.scanning.ports import CanonicalStockRsSource


@dataclass
class DataRequirements:
    """
    Specifies what data a screener needs to perform its analysis.

    This allows the data preparation layer to fetch all required data
    once and share it across multiple screeners.
    """
    price_period: str = "2y"  # How much price history: "1y", "2y", "5y"
    needs_fundamentals: bool = False  # Basic fundamentals (market cap, P/E, etc.)
    needs_quarterly_growth: bool = False  # Quarterly earnings/revenue growth
    needs_benchmark: bool = False  # Market benchmark data for RS calculation
    needs_earnings_history: bool = False  # Historical earnings data
    needs_event_calendar: bool = False  # Upcoming earnings/event date context
    # Volume of the stored bars older than price_data, back to 5y (StockData.prior_volume)
    needs_prior_5y_volume: bool = False

    def merge(self, other: 'DataRequirements') -> 'DataRequirements':
        """
        Merge two data requirements, taking the union of needs.

        Args:
            other: Another DataRequirements instance

        Returns:
            New DataRequirements with merged needs
        """
        # Take the longer period
        periods = {"1y": 1, "2y": 2, "5y": 5, "max": 10}
        self_years = periods.get(self.price_period, 2)
        other_years = periods.get(other.price_period, 2)
        merged_period = self.price_period if self_years >= other_years else other.price_period

        return DataRequirements(
            price_period=merged_period,
            needs_fundamentals=self.needs_fundamentals or other.needs_fundamentals,
            needs_quarterly_growth=self.needs_quarterly_growth or other.needs_quarterly_growth,
            needs_benchmark=self.needs_benchmark or other.needs_benchmark,
            needs_earnings_history=self.needs_earnings_history or other.needs_earnings_history,
            needs_event_calendar=self.needs_event_calendar or other.needs_event_calendar,
            needs_prior_5y_volume=self.needs_prior_5y_volume or other.needs_prior_5y_volume,
        )

    @classmethod
    def merge_all(cls, requirements_list: list['DataRequirements']) -> 'DataRequirements':
        """Merge a list of data requirements into one, taking the union of needs.

        Args:
            requirements_list: List of DataRequirements to merge

        Returns:
            Single DataRequirements with all needs merged
        """
        if not requirements_list:
            return cls()
        result = requirements_list[0]
        for req in requirements_list[1:]:
            result = result.merge(req)
        return result


@dataclass
class ScreenerResult:
    """
    Standardized result format from a screener.

    All screeners return this format for consistent processing.
    """
    score: float  # Overall score (0-100)
    passes: bool  # Whether stock passes the screener
    rating: str  # Human-readable rating: "Strong Buy", "Buy", "Watch", "Pass"
    breakdown: Dict[str, float]  # Component scores (e.g., {"rs": 85, "stage": 90})
    details: Dict[str, Any]  # Full analysis details
    screener_name: str  # Name of screener that produced this result

    def __post_init__(self):
        """Validate score is in valid range."""
        if not 0 <= self.score <= 100:
            raise ValueError(f"Score must be between 0 and 100, got {self.score}")


# Scans load 2y-5y of history, so 52-week values must be windowed explicitly.
FIFTY_TWO_WEEK_BARS = 252


def fifty_two_week_range(close_rev: pd.Series) -> tuple[float, float]:
    """Return (high, low) close over the newest 52 weeks; ``close_rev`` is newest-first."""
    window = close_rev.iloc[:FIFTY_TWO_WEEK_BARS]
    return float(window.max()), float(window.min())


@dataclass
class PrecomputedScanContext:
    """Shared derived series and indicators for multi-screener scans."""

    close_chrono: pd.Series
    close_rev: pd.Series
    volume_chrono: Optional[pd.Series]
    volume_rev: Optional[pd.Series]
    benchmark_close_chrono: Optional[pd.Series]
    benchmark_close_rev: Optional[pd.Series]
    current_price: Optional[float]
    ma_50: Optional[float]
    ma_150: Optional[float]
    ma_200: Optional[float]
    ma_200_month_ago: Optional[float]
    ema_10: Optional[float]
    ema_20: Optional[float]
    ema_50: Optional[float]
    high_52w: Optional[float]
    low_52w: Optional[float]
    rs_ratings: Optional[Dict[str, float]] = None
    rs_line_leadership: RsLineLeadershipSnapshot = field(
        default_factory=RsLineLeadershipSnapshot.empty
    )
    _vcp: Optional[Dict[str, Any]] = field(default=None, init=False, repr=False)

    def vcp(self) -> Dict[str, Any]:
        """Legacy VCP detection on this scan's close/volume, run once per symbol.

        Minervini and the Setup Engine VCP detector both read it; neither mutates it.
        """
        if self._vcp is None:
            self._vcp = VCPDetector().detect_vcp(self.close_rev, self.volume_rev)
        return self._vcp

    def holds(self, close: pd.Series, volume: pd.Series) -> bool:
        """Whether ``close``/``volume`` (oldest first) are this scan's series."""
        return (
            self.volume_chrono is not None
            and _same_values(close, self.close_chrono)
            and _same_values(volume, self.volume_chrono)
        )


def _same_values(left: pd.Series, right: pd.Series) -> bool:
    return left.dtype == right.dtype and np.array_equal(left.to_numpy(), right.to_numpy())


@dataclass
class StockData:
    """
    Container for all fetched stock data.

    This is passed to screeners so they don't need to fetch data themselves.
    All data is fetched once by the data preparation layer and shared.
    """
    symbol: str
    price_data: pd.DataFrame  # OHLCV data with DatetimeIndex
    benchmark_data: pd.DataFrame  # Market benchmark data (same format as price_data)
    fundamentals: Optional[Dict[str, Any]] = None  # Basic fundamentals
    quarterly_growth: Optional[Dict[str, Any]] = None  # Quarterly growth metrics
    earnings_history: Optional[pd.DataFrame] = None  # Historical earnings data
    next_earnings_date: date | None = None
    event_calendar_available: bool = False
    # Volume of the stored bars before price_data's first bar, back to 5y, when a
    # screener asked for them (DataRequirements.needs_prior_5y_volume). None when
    # there are none: price_data then holds the whole history.
    prior_volume: Optional[pd.Series] = None

    # Additional metadata
    benchmark_symbol: Optional[str] = None
    benchmark_role: Optional[str] = None
    benchmark_kind: Optional[str] = None
    benchmark_candidates: tuple[str, ...] = ()
    market: Optional[str] = None
    exchange: Optional[str] = None
    currency: Optional[str] = None
    timezone: Optional[str] = None
    local_code: Optional[str] = None
    rs_source: CanonicalStockRsSource | None = None
    precomputed_scan_context: Optional[PrecomputedScanContext] = None
    # See app.domain.scanning.mixed_market_policy.
    is_mixed_market: bool = False
    fetch_errors: Dict[str, str] = field(default_factory=dict)  # Any errors during fetch

    def has_sufficient_data(self, min_days: int = 100) -> bool:
        """
        Check if we have sufficient price data for analysis.

        Args:
            min_days: Minimum number of days required

        Returns:
            True if sufficient data available
        """
        if self.price_data is None or self.price_data.empty:
            return False
        return len(self.price_data) >= min_days

    def get_current_price(self) -> Optional[float]:
        """Get the most recent closing price."""
        if self.price_data is None or self.price_data.empty:
            return None
        return float(self.price_data['Close'].iloc[-1])

    def get_error_summary(self) -> Optional[str]:
        """Get summary of any fetch errors."""
        if not self.fetch_errors:
            return None
        return "; ".join(f"{k}: {v}" for k, v in self.fetch_errors.items())


class BaseStockScreener(ABC):
    """
    Abstract base class for all stock screeners.

    Subclasses must implement:
    - screener_name: Unique identifier for the screener
    - get_data_requirements: What data the screener needs
    - scan_stock: Perform the actual screening logic
    - calculate_rating: Convert score to human-readable rating
    """

    @property
    @abstractmethod
    def screener_name(self) -> str:
        """
        Unique identifier for this screener.

        Examples: "minervini", "canslim", "ipo", "custom"
        """
        pass

    @abstractmethod
    def get_data_requirements(self, criteria: Optional[Dict] = None) -> DataRequirements:
        """
        Specify what data this screener needs.

        Args:
            criteria: Optional criteria that might affect data needs

        Returns:
            DataRequirements object
        """
        pass

    def needs_overall_rs(self, criteria: Optional[Dict] = None) -> bool:
        """Whether this screener scores the overall RS rating.

        The orchestrator marks such a screener unavailable for a young listing
        (placed horizon ratings, no overall) instead of running it, as it does
        for a screener that needs more bars. Defaults to True so a screener
        that forgets to declare itself fails closed.
        """
        return True

    @abstractmethod
    def scan_stock(self, symbol: str, data: StockData, criteria: Optional[Dict] = None) -> ScreenerResult:
        """
        Perform screening analysis on a stock.

        Args:
            symbol: Stock symbol
            data: Pre-fetched stock data
            criteria: Optional screening criteria/parameters

        Returns:
            ScreenerResult with score, rating, and details
        """
        pass

    @abstractmethod
    def calculate_rating(self, score: float, details: Dict) -> str:
        """
        Convert numeric score to human-readable rating.

        Args:
            score: Numeric score (0-100)
            details: Analysis details that might affect rating

        Returns:
            Rating string like "Strong Buy", "Buy", "Watch", "Pass"
        """
        pass

    def __str__(self) -> str:
        """String representation."""
        return f"{self.__class__.__name__}(name={self.screener_name})"

    def __repr__(self) -> str:
        """Developer representation."""
        return self.__str__()

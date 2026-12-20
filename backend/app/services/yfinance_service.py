"""
yfinance service wrapper for fetching stock data.

Canonical price contract ADR:
docs/learning_loop/adr_ll2_e1_canonical_price_contract_v1.md
"""
from __future__ import annotations

import yfinance as yf
import pandas as pd
from typing import TYPE_CHECKING, Optional, Dict, Any, List
from datetime import UTC, date, datetime
import logging
from threading import RLock

from .growth_cadence_service import compute_cadence_aware_growth
from .percentage_units import (
    as_percentage_points,
    fraction_to_percentage_points,
    percentage_to_ratio,
)
from .yahoo_earnings_calendar import (
    normalize_yahoo_earnings_dates,
    stamp_event_calendar_observation,
)

if TYPE_CHECKING:
    from app.services.eps_rating_service import EPSRatingService
    from app.services.rate_limiter import RedisRateLimiter

logger = logging.getLogger(__name__)


class YFinanceService:
    """Service for fetching stock data using yfinance."""
    _fallback_lock = RLock()

    _fallback_rate_limiter: "RedisRateLimiter | None" = None
    _fallback_eps_rating_service: "EPSRatingService | None" = None

    def __init__(
        self,
        *,
        rate_limiter: RedisRateLimiter | None = None,
        eps_rating_service: EPSRatingService | None = None,
    ):
        """Initialize yfinance service."""
        if rate_limiter is None:
            rate_limiter = self._get_fallback_rate_limiter()
        if eps_rating_service is None:
            eps_rating_service = self._get_fallback_eps_rating_service()
        self._rate_limiter = rate_limiter
        self._eps_rating_service = eps_rating_service

    @classmethod
    def _get_fallback_rate_limiter(cls) -> "RedisRateLimiter":
        with cls._fallback_lock:
            if cls._fallback_rate_limiter is None:
                from .rate_limiter import RedisRateLimiter

                cls._fallback_rate_limiter = RedisRateLimiter()
            return cls._fallback_rate_limiter

    @classmethod
    def _get_fallback_eps_rating_service(cls) -> "EPSRatingService":
        with cls._fallback_lock:
            if cls._fallback_eps_rating_service is None:
                from .eps_rating_service import EPSRatingService

                cls._fallback_eps_rating_service = EPSRatingService()
            return cls._fallback_eps_rating_service

    def _wait_for_yfinance_rate_limit(self) -> None:
        from ..config import settings

        self._rate_limiter.wait(
            "yfinance",
            min_interval_s=1.0 / settings.yfinance_rate_limit,
        )

    def get_stock_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get basic stock information.

        Args:
            symbol: Stock ticker symbol

        Returns:
            Dict with stock info or None if error
        """
        try:
            self._wait_for_yfinance_rate_limit()

            logger.info(f"Fetching stock info for {symbol}")
            ticker = yf.Ticker(symbol)
            info = ticker.info

            logger.info(f"Received info response for {symbol}, keys count: {len(info) if info else 0}")

            # Validate response has meaningful data
            if not info or len(info) < 3:
                logger.error(f"Empty or invalid info response for {symbol}. Info keys: {list(info.keys()) if info else 'None'}")
                return None

            # Check for essential fields
            if not info.get("longName") and not info.get("shortName") and not info.get("symbol"):
                logger.error(f"Missing essential fields for {symbol}. Available fields: {list(info.keys())[:10]}")
                return None

            logger.info(f"Successfully fetched stock info for {symbol}: {info.get('longName', 'N/A')}")

            return {
                "symbol": symbol,
                "name": info.get("longName") or info.get("shortName", ""),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap", 0),
                "current_price": info.get("currentPrice") or info.get("regularMarketPrice", 0),
                "pe_ratio": info.get("trailingPE"),
                "price_to_book": info.get("priceToBook"),
                "shares_outstanding": info.get("sharesOutstanding", 0),
                "institutional_ownership": fraction_to_percentage_points(info.get("heldPercentInstitutions")),
            }
        except Exception as e:
            logger.error(f"Exception fetching info for {symbol}: {type(e).__name__}: {str(e)}", exc_info=True)
            return None

    def get_historical_data(
        self,
        symbol: str,
        period: str = "1y",
        interval: str = "1d",
        use_cache: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Get historical price data with optional caching.

        Args:
            symbol: Stock ticker symbol
            period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)
            interval: Data interval (1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)
            use_cache: Whether to use cache (default True for 1d interval and common periods)

        Returns:
            DataFrame with OHLCV data or None if error
        """
        # Only use cache for daily data and common periods (1y, 2y, 5y, max)
        should_cache = (
            use_cache and
            interval == "1d" and
            period in ["1y", "2y", "5y", "max"]
        )

        if should_cache:
            try:
                # Import here to avoid circular dependency at module level
                from ..wiring.bootstrap import get_price_cache

                cache_service = get_price_cache()
                cached_data = cache_service.get_historical_data(symbol, period=period)

                if cached_data is not None:
                    return cached_data

                # If cache returns None, fall through to direct fetch
                logger.debug(f"Cache returned None for {symbol}, fetching directly")

            except Exception as e:
                logger.warning(f"Cache error for {symbol}: {e}, falling back to direct fetch")
                # Fall through to direct fetch on cache error

        # Direct fetch from yfinance (either cache disabled or cache failed)
        try:
            self._wait_for_yfinance_rate_limit()

            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period, interval=interval)

            if data.empty:
                logger.warning(f"No historical data for {symbol}")
                return None

            return data

        except Exception as e:
            logger.error(f"Error fetching historical data for {symbol}: {e}")
            return None

    def get_price_range(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Get 52-week high/low.

        Args:
            symbol: Stock ticker symbol

        Returns:
            Dict with 52-week range data
        """
        try:
            self._wait_for_yfinance_rate_limit()

            ticker = yf.Ticker(symbol)
            info = ticker.info

            return {
                "high_52w": info.get("fiftyTwoWeekHigh"),
                "low_52w": info.get("fiftyTwoWeekLow"),
                "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
            }

        except Exception as e:
            logger.error(f"Error fetching price range for {symbol}: {e}")
            return None

    def get_fundamentals(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get fundamental data including EPS rating components.

        Args:
            symbol: Stock ticker symbol

        Returns:
            Dict with fundamental data including EPS rating fields
        """
        try:
            self._wait_for_yfinance_rate_limit()

            ticker = yf.Ticker(symbol)
            info = ticker.info
            calendar_dates, recent_earnings, calendar_available = (
                self._get_earnings_calendar_from_ticker(
                    ticker,
                    symbol=symbol,
                    limit=4,
                )
            )
            calendar_as_of_date = datetime.now(UTC).date()

            result = {
                "symbol": symbol,
                # Classification — already present in ``info``; surfaced so the
                # universe sector/industry backfill can use it (foreign-market
                # ingest otherwise lands without sector/industry).
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "peg_ratio": info.get("pegRatio"),
                "price_to_book": info.get("priceToBook"),
                "price_to_sales": info.get("priceToSalesTrailing12Months"),
                "eps_current": info.get("trailingEps"),
                "revenue_current": info.get("totalRevenue"),
                "profit_margin": fraction_to_percentage_points(info.get("profitMargins")),
                "operating_margin": fraction_to_percentage_points(info.get("operatingMargins")),
                # Yahoo sends 0.0 for banks, which have no cost of sales.
                "gross_margin": fraction_to_percentage_points(info.get("grossMargins") or None),
                "roe": fraction_to_percentage_points(info.get("returnOnEquity")),
                "roa": fraction_to_percentage_points(info.get("returnOnAssets")),
                "current_ratio": info.get("currentRatio"),
                "quick_ratio": info.get("quickRatio"),
                "debt_to_equity": percentage_to_ratio(info.get("debtToEquity")),
                "beta": info.get("beta"),
                "dividend_yield": as_percentage_points(info.get("dividendYield")),
                "shares_outstanding": info.get("sharesOutstanding"),
                "institutional_ownership": fraction_to_percentage_points(info.get("heldPercentInstitutions")),
                "description_yfinance": info.get("longBusinessSummary"),
                # IPO date - yfinance provides this as milliseconds timestamp
                "first_trade_date_ms": info.get("firstTradeDateMilliseconds"),
            }
            if calendar_available:
                result.update(
                    stamp_event_calendar_observation(
                        calendar_dates,
                        recent_earnings,
                        True,
                        observed_at=calendar_as_of_date,
                    )
                )

            # Calculate EPS Rating components from income statements
            eps_data = self._extract_eps_rating_data(ticker)
            result.update(eps_data)

            return result

        except Exception as e:
            logger.error(f"Error fetching fundamentals for {symbol}: {e}")
            return None

    def _extract_eps_rating_data(self, ticker) -> Dict[str, Optional[float]]:
        """
        Extract EPS rating components from income statement data.

        Uses annual and quarterly income statements to calculate:
        - 5-year EPS CAGR
        - Recent quarterly YoY growth
        - Raw composite score for percentile ranking

        Args:
            ticker: yfinance Ticker object

        Returns:
            Dict with EPS rating fields:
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

        try:
            # Get income statements
            annual_income = ticker.income_stmt
            quarterly_income = ticker.quarterly_income_stmt

            # Calculate EPS rating data using the service
            eps_data = self._eps_rating_service.calculate_eps_rating_data(
                annual_income,
                quarterly_income
            )

            result.update(eps_data)
            logger.debug(f"Extracted EPS rating data: CAGR={result['eps_5yr_cagr']}, Q1={result['eps_q1_yoy']}, Q2={result['eps_q2_yoy']}")

        except Exception as e:
            logger.debug(f"Could not extract EPS rating data: {e}")

        return result

    def _get_earnings_calendar_from_ticker(
        self,
        ticker: Any,
        *,
        symbol: str,
        limit: int,
    ) -> tuple[List[date], List[Dict[str, Any]], bool]:
        """Normalize one ticker calendar lookup without another rate-limit wait."""
        try:
            return normalize_yahoo_earnings_dates(
                ticker.earnings_dates,
                symbol=symbol,
                limit=limit,
            )
        except Exception as exc:
            logger.error("Error fetching earnings dates for %s: %s", symbol, exc)
            return [], [], False

    def get_upcoming_earnings_dates_with_status(
        self,
        symbol: str,
        limit: int = 4,
    ) -> tuple[List[date], bool]:
        """Get upcoming dates and preserve whether Yahoo answered successfully.

        Args:
            symbol: Stock ticker symbol
            limit: Maximum number of upcoming earnings rows to inspect

        Returns:
            A normalized date list and an availability flag. A successful
            empty response is ``([], True)``; provider failure is
            ``([], False)``.
        """
        try:
            self._wait_for_yfinance_rate_limit()
            ticker = yf.Ticker(symbol)
        except Exception as e:
            logger.error(f"Error fetching earnings dates for {symbol}: {e}")
            return [], False
        dates, _recent_earnings, available = self._get_earnings_calendar_from_ticker(
            ticker,
            symbol=symbol,
            limit=limit,
        )
        return dates, available

    def get_upcoming_earnings_dates(self, symbol: str, limit: int = 4) -> List[date]:
        """Backward-compatible dates-only calendar lookup."""
        dates, _available = self.get_upcoming_earnings_dates_with_status(
            symbol,
            limit=limit,
        )
        return dates

    def get_quarterly_growth(
        self,
        symbol: str,
        market: str | None = None,
    ) -> Optional[Dict]:
        """
        Get cadence-aware growth metrics from quarterly income statements.

        Args:
            symbol: Stock ticker symbol
            market: Optional market code. HK/JP with non-quarterly cadence
                use comparable-period YoY as the primary growth basis.

        Returns:
            Dict containing:
            {
                'eps_growth_qq': float or None,
                'sales_growth_qq': float or None,
                'eps_growth_yy': float or None,
                'sales_growth_yy': float or None,
                'recent_quarter_date': str or None,
                'previous_quarter_date': str or None,
                'growth_reporting_cadence': str,
                'growth_metric_basis': str,
                'growth_comparable_period_date': str or None,
                'growth_reference_gap_days': int or None,
            }

            Returns None if ticker cannot be fetched.
            Individual metrics are None if data missing.
        """
        try:
            self._wait_for_yfinance_rate_limit()

            ticker = yf.Ticker(symbol)
            quarterly_income = ticker.quarterly_income_stmt
            return compute_cadence_aware_growth(quarterly_income, market=market)

        except Exception as e:
            logger.warning(f"Error fetching quarterly growth for {symbol}: {e}")
            return None

    def calculate_moving_averages(
        self,
        symbol: str,
        periods: List[int] = [50, 150, 200]
    ) -> Optional[Dict[str, float]]:
        """
        Calculate moving averages.

        Args:
            symbol: Stock ticker symbol
            periods: List of MA periods to calculate

        Returns:
            Dict with MA values
        """
        try:
            # Get enough historical data
            max_period = max(periods) + 30  # Extra buffer
            data = self.get_historical_data(symbol, period=f"{max_period}d")

            if data is None or data.empty or len(data) < max_period:
                logger.warning(f"Insufficient data for MA calculation: {symbol}")
                return None

            result = {
                "current_price": data["Close"].iloc[-1],
            }

            for period in periods:
                ma_value = data["Close"].rolling(window=period).mean().iloc[-1]
                result[f"ma_{period}"] = ma_value

            # Also get MA 200 from 1 month ago for trend
            if 200 in periods and len(data) >= 220:
                ma_200_month_ago = data["Close"].rolling(window=200).mean().iloc[-20]
                result["ma_200_month_ago"] = ma_200_month_ago

            return result

        except Exception as e:
            logger.error(f"Error calculating moving averages for {symbol}: {e}")
            return None

    def get_volume_data(self, symbol: str, period: str = "3mo") -> Optional[Dict[str, Any]]:
        """
        Get volume statistics.

        Args:
            symbol: Stock ticker symbol
            period: Period for volume calculation

        Returns:
            Dict with volume data
        """
        try:
            data = self.get_historical_data(symbol, period=period)

            if data is None or data.empty:
                return None

            return {
                "current_volume": int(data["Volume"].iloc[-1]),
                "avg_volume_50d": int(data["Volume"].tail(50).mean()),
                "avg_volume_20d": int(data["Volume"].tail(20).mean()),
            }

        except Exception as e:
            logger.error(f"Error fetching volume data for {symbol}: {e}")
            return None

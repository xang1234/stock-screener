"""
Data preparation layer for multi-screener architecture.

Centralizes data fetching so that data is fetched once and shared
across all screeners. This eliminates redundant API calls and improves
performance when running multiple screeners on the same stock.
"""
import dataclasses
import logging
import random
import time
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ..domain.common.errors import DataFetchError
from ..domain.scanning.ports import MarketRsResolution
from ..services.benchmark_cache_service import (
    BenchmarkCacheService,
    BenchmarkDataBundle,
)
from ..services.fundamentals_cache_service import FundamentalsCacheService
from ..services.market_calendar_service import MarketCalendarService
from ..services.price_cache_service import DEFAULT_PERIOD_DAYS, PERIOD_DAYS, PriceCacheService
from ..services.rate_limiter import RateLimitTimeoutError
from ..services.security_master_service import (
    SecurityMasterResolver,
    security_master_resolver,
)
from ..services.stock_event_context_service import StockEventContextService
from ..services.yahoo_earnings_calendar import persisted_next_earnings_date
from ..wiring.bootstrap import get_market_calendar_service, get_rate_limiter, get_yfinance_service
from .base_screener import DataRequirements, StockData

logger = logging.getLogger(__name__)

_TRANSIENT_TYPES = (ConnectionError, TimeoutError, RateLimitTimeoutError)
# A scan prepares its chunks seconds apart; they share one benchmark read.
_BENCHMARK_MEMO_SECONDS = 60.0
# Frames start at their window's first session; a week past the window start
# covers holidays and a provider frame's time-zone skew.
_FIRST_BAR_SLACK = timedelta(days=7)


def _volume_bounds(items: list[StockData], before: date) -> dict[str, date]:
    """Each item's volume read bound: ``before``, or the day after its first bar when sooner.

    Bars from that day on fall at or past the first bar and are cut anyway, so
    the result is the same; the tighter bound lets a cached read cover the
    item whatever else shares its chunk.
    """
    return {
        item.symbol: min(before, item.price_data.index[0].date() + timedelta(days=1))
        for item in items
    }


def _scan_price_frame(price_data: pd.DataFrame | None) -> pd.DataFrame:
    """Price history without Adj Close, which no screener reads.

    Scans copy every frame to their compute workers, so the unread column costs.
    """
    if price_data is None:
        return pd.DataFrame()
    if "Adj Close" in price_data.columns:
        return price_data.drop(columns="Adj Close")
    return price_data


def _quarterly_growth(fundamentals: dict) -> dict:
    eps_growth_qq = fundamentals.get('eps_growth_qq')
    return {
        # A reported 0% is real data; only a missing value falls back.
        'eps_growth_qq': (
            eps_growth_qq if eps_growth_qq is not None
            else fundamentals.get('eps_growth_quarterly')
        ),
        'sales_growth_qq': fundamentals.get('sales_growth_qq'),
        'eps_growth_yy': fundamentals.get('eps_growth_yy'),
        'sales_growth_yy': fundamentals.get('sales_growth_yy'),
        'recent_quarter_date': fundamentals.get('recent_quarter_date'),
        'previous_quarter_date': fundamentals.get('previous_quarter_date'),
    }


class DataPreparationLayer:
    """
    Centralized data fetching for all screeners.

    Fetches all required data once based on merged requirements from
    multiple screeners, then shares that data across all screeners.
    """

    def __init__(
        self,
        *,
        price_cache: PriceCacheService,
        benchmark_cache: BenchmarkCacheService,
        fundamentals_cache: FundamentalsCacheService,
        event_context_service: StockEventContextService | None = None,
        max_retries: int = 0,
        retry_base_delay: float = 1.0,
    ):
        """Initialize data preparation layer."""
        self.price_cache = price_cache
        self.benchmark_cache = benchmark_cache
        self.fundamentals_cache = fundamentals_cache
        self.event_context_service = event_context_service or StockEventContextService(
            price_cache=price_cache
        )
        self._max_retries = max_retries
        self._retry_base_delay = retry_base_delay
        self._yfinance_service = get_yfinance_service()
        self._rate_limiter = get_rate_limiter()
        self._security_master = security_master_resolver
        self._market_calendar: MarketCalendarService | None = None
        # (market, period) -> (monotonic time, completed session, bundle)
        self._benchmark_memo: dict[tuple[str, str], tuple[float, date, BenchmarkDataBundle]] = {}

    @staticmethod
    def _as_of_date(price_data: pd.DataFrame | None) -> date | None:
        if price_data is None or price_data.empty:
            return None
        try:
            return pd.Timestamp(price_data.index[-1]).date()
        except (TypeError, ValueError):
            return None

    def _prepare_event_calendar(
        self,
        *,
        symbol: str,
        price_data: pd.DataFrame | None,
        requirements: DataRequirements,
        fetch_errors: dict[str, str],
        fundamentals: dict | None = None,
        allow_remote: bool = True,
    ) -> tuple[date | None, bool]:
        if not requirements.needs_event_calendar:
            return None, False

        as_of_date = self._as_of_date(price_data)
        persisted_date, persisted_available = persisted_next_earnings_date(
            fundamentals,
            as_of_date=as_of_date,
        )
        if persisted_available:
            return persisted_date, True
        if not allow_remote:
            fetch_errors["event_calendar"] = (
                "No current persisted event calendar evidence"
            )
            return None, False
        try:
            next_earnings_date, _, available = (
                self.event_context_service.get_next_earnings_summary_with_status(
                    symbol,
                    as_of_date=as_of_date,
                )
            )
            if not available:
                fetch_errors["event_calendar"] = "Event calendar provider unavailable"
                return None, False
            return next_earnings_date, True
        except Exception as exc:
            logger.warning("Error fetching event calendar for %s: %s", symbol, exc)
            fetch_errors["event_calendar"] = str(exc)
            return None, False

    def _resolve_identity(self, symbol: str):
        resolver = getattr(self, "_security_master", None) or SecurityMasterResolver()
        return resolver.resolve_identity(symbol=symbol)

    def _fetch_benchmark_bundle(
        self,
        *,
        market: str,
        period: str,
    ) -> BenchmarkDataBundle | None:
        """Fetch benchmark data and preserve resolved benchmark metadata."""
        bundle_fn = getattr(self.benchmark_cache, "get_benchmark_bundle", None)
        if callable(bundle_fn):
            bundle = self._fetch_with_retry(
                bundle_fn,
                market=market,
                period=period,
            )
            if isinstance(bundle, BenchmarkDataBundle):
                return bundle
            if bundle is None:
                return None
            bundle_data = getattr(bundle, "data", None)
            if isinstance(bundle_data, pd.DataFrame):
                return BenchmarkDataBundle(
                    market=getattr(bundle, "market", market),
                    period=getattr(bundle, "period", period),
                    benchmark_symbol=getattr(bundle, "benchmark_symbol", "UNKNOWN"),
                    benchmark_role=getattr(bundle, "benchmark_role", "primary"),
                    benchmark_kind=getattr(bundle, "benchmark_kind", None),
                    candidate_symbols=tuple(getattr(bundle, "candidate_symbols", ()) or ()),
                    data=bundle_data,
                )

        # Backward-compatible fallback for test doubles that only expose get_benchmark_data.
        benchmark_data = self._fetch_with_retry(
            self.benchmark_cache.get_benchmark_data,
            market=market,
            period=period,
        )
        if benchmark_data is None or benchmark_data.empty:
            return None

        benchmark_symbol = None
        benchmark_candidates: tuple[str, ...] = ()
        symbol_fn = getattr(self.benchmark_cache, "get_benchmark_symbol", None)
        candidates_fn = getattr(self.benchmark_cache, "get_benchmark_candidates", None)
        if callable(symbol_fn):
            try:
                benchmark_symbol = symbol_fn(market)
            except Exception:
                benchmark_symbol = None
        if callable(candidates_fn):
            try:
                benchmark_candidates = tuple(candidates_fn(market))
            except Exception:
                benchmark_candidates = ()

        if benchmark_symbol is None and benchmark_candidates:
            benchmark_symbol = benchmark_candidates[0]

        return BenchmarkDataBundle(
            market=market,
            period=period,
            benchmark_symbol=benchmark_symbol or "UNKNOWN",
            benchmark_role="primary",
            benchmark_kind=None,
            candidate_symbols=benchmark_candidates,
            data=benchmark_data,
        )

    def _completed_session(self, market: str) -> date | None:
        """The market's last completed session; None when the calendar cannot tell."""
        calendar = self.__dict__.get("_market_calendar")
        if calendar is None:
            try:
                calendar = get_market_calendar_service()
            except RuntimeError:  # scripts that never initialized runtime services
                calendar = MarketCalendarService()
            self._market_calendar = calendar
        try:
            return calendar.last_completed_trading_day(market)
        except Exception:
            # Only reuse is lost: the benchmark is then read for every chunk.
            logger.debug("No completed session for %s; not reusing its benchmark", market, exc_info=True)
            return None

    def _scan_benchmark_bundle(
        self,
        *,
        market: str,
        period: str,
    ) -> BenchmarkDataBundle | None:
        """The benchmark cut to Close, the only column screeners read.

        Reused for up to a minute within one completed session, so a scan's
        chunks read it once and a session close starts a fresh read.
        """
        # Tests build the layer without __init__; the memo then starts here.
        memo = self.__dict__.setdefault("_benchmark_memo", {})
        session = self._completed_session(market)
        now = time.monotonic()
        cached = memo.get((market, period))
        if (
            cached is not None
            and session is not None
            and cached[1] == session
            and now - cached[0] < _BENCHMARK_MEMO_SECONDS
        ):
            return cached[2]
        bundle = self._fetch_benchmark_bundle(market=market, period=period)
        if bundle is None or bundle.data is None or "Close" not in bundle.data.columns:
            return bundle
        bundle = dataclasses.replace(bundle, data=bundle.data[["Close"]])
        if not bundle.data.empty and session is not None:
            memo[(market, period)] = (now, session, bundle)
        return bundle

    def _attach_prior_volume(self, items: Iterable[StockData], period: str) -> str | None:
        """Give each item the stored volume older than its price_data, back to 5y.

        ``period`` is the window price_data was read with. Returns the error
        when the read fails; each item records it and keeps only its
        price_data history.
        """
        items = [item for item in items if not item.price_data.empty]
        if not items:
            return None
        # One range scan for mature frames, bounded by the window rather than by
        # any one frame, so an early provider frame or a young listing cannot
        # move it. Late-start frames (e.g. a suspended or truncated-provider
        # stock whose first bar falls past the bound) get one scoped query up to
        # their own first bar so stored gap bars are not dropped.
        window_start = date.today() - timedelta(days=PERIOD_DAYS.get(period, DEFAULT_PERIOD_DAYS))
        before = window_start + _FIRST_BAR_SLACK
        mature_items = [item for item in items if item.price_data.index[0].date() <= before]
        late_items = [item for item in items if item.price_data.index[0].date() > before]
        volumes: dict[str, pd.Series] = {}
        try:
            if mature_items:
                volumes.update(
                    self.price_cache.get_volume_before(
                        _volume_bounds(mature_items, before), period="5y"
                    )
                )
            if late_items:
                late_before = max(item.price_data.index[0].date() for item in late_items)
                volumes.update(
                    self.price_cache.get_volume_before(
                        _volume_bounds(late_items, late_before), period="5y"
                    )
                )
        except Exception as exc:
            logger.warning("Could not read prior volume for %d symbols: %s", len(items), exc)
            for item in items:
                item.fetch_errors["prior_volume"] = str(exc)
            return str(exc)
        for item in items:
            prior = volumes.get(item.symbol)
            if prior is not None:
                first_bar = item.price_data.index[0]
                if first_bar.tz is not None:
                    prior = prior.tz_localize(first_bar.tz)
                prior = prior[prior.index < first_bar]
            item.prior_volume = prior if prior is not None and len(prior) else None
        return None

    def _detect_and_set_mixed_market_flag(
        self,
        results: dict[str, StockData],
    ) -> None:
        """Set ``is_mixed_market`` on every item based on the scan universe.

        Called unconditionally for every bulk scan so that cap/volume
        filters in the custom scanner can apply USD normalization even
        when ``needs_benchmark`` is False (i.e. no RS filter is enabled).
        """
        seen_market: Optional[str] = None
        mixed = False
        for item in results.values():
            key = (item.market or "").strip().upper() or "US"
            if not mixed:
                if seen_market is None:
                    seen_market = key
                elif key != seen_market:
                    mixed = True
        for item in results.values():
            item.is_mixed_market = mixed

    def apply_market_rs_resolution(
        self,
        results: dict[str, StockData],
        resolution: MarketRsResolution,
    ) -> None:
        """Attach the Market's stock RS sources to the items it covers."""
        normalized_market = resolution.market.strip().upper()
        for item in results.values():
            item_market = (item.market or "US").strip().upper()
            if item_market != normalized_market:
                continue
            item.rs_source = resolution.stock_source(item.symbol.strip().upper())

    def _is_transient(self, exc: Exception) -> bool:
        """Classify whether an exception is transient (worth retrying)."""
        if isinstance(exc, _TRANSIENT_TYPES):
            return True
        msg = str(exc).lower()
        return any(k in msg for k in ("rate limit", "429", "too many", "timeout", "connection reset", "connection refused"))

    def _fetch_with_retry(self, fn, *args, **kwargs):
        """Call *fn* with exponential-backoff retry on transient errors."""
        last_exc = None
        for attempt in range(self._max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_exc = e
                if attempt < self._max_retries and self._is_transient(e):
                    delay = self._retry_base_delay * (2 ** attempt)
                    jitter = random.uniform(0, delay * 0.1)
                    time.sleep(delay + jitter)
                else:
                    raise
        raise last_exc  # pragma: no cover — defensive, loop always re-raises

    def merge_requirements(self, requirements_list: List[DataRequirements]) -> DataRequirements:
        """
        Merge multiple data requirements into a single requirement.

        Takes the union of all needs - if any screener needs a particular
        type of data, it will be fetched.

        Args:
            requirements_list: List of DataRequirements from screeners

        Returns:
            Merged DataRequirements
        """
        if not requirements_list:
            return DataRequirements()

        # Start with first requirement
        merged = requirements_list[0]

        # Merge with remaining requirements
        for req in requirements_list[1:]:
            merged = merged.merge(req)

        return merged

    def prepare_data(
        self,
        symbol: str,
        requirements: DataRequirements,
        *,
        allow_partial: bool = True,
    ) -> StockData:
        """
        Fetch all required data for a symbol.

        Args:
            symbol: Stock symbol
            requirements: Merged data requirements
            allow_partial: If False, raise DataFetchError when any component fails.

        Returns:
            StockData object with all fetched data
        """
        identity = self._resolve_identity(symbol)
        normalized_symbol = identity.normalized_symbol
        canonical_symbol = identity.canonical_symbol
        normalized_market = identity.market or "US"
        fetch_errors = {}

        # 1. Fetch price data (always needed)
        # OPTIMIZATION: Check cache first to avoid rate limiting on cache hits
        price_data = None
        try:
            # Check cache first (no rate limiting)
            # Note: get_historical_data() handles Redis → DB fallback internally and ensures sufficient data
            price_data = self.price_cache.get_historical_data(
                canonical_symbol,
                period=requirements.price_period,
            )

            if price_data is None or price_data.empty:
                # Cache miss or insufficient - fetch directly
                # (yfinance_service has its own rate limiter)
                if normalized_market == "CN" and canonical_symbol.endswith(".BJ"):
                    logger.debug("Cache MISS for %s - Yahoo fallback disabled for Beijing", normalized_symbol)
                else:
                    logger.debug(f"Cache MISS for {normalized_symbol} - fetching from yfinance")
                    price_data = self._fetch_with_retry(
                        self._yfinance_service.get_historical_data,
                        canonical_symbol,
                        period=requirements.price_period,
                        use_cache=False,  # Already checked cache
                    )
            else:
                logger.debug(
                    "Cache HIT for %s (%d days) - no rate limiting",
                    normalized_symbol,
                    len(price_data),
                )

            if price_data is None or price_data.empty:
                fetch_errors["price_data"] = "No price data returned"
        except Exception as e:
            logger.error(f"Error fetching price data for {normalized_symbol}: {e}")
            fetch_errors["price_data"] = str(e)

        # 2. Fetch benchmark data (if needed)
        benchmark_bundle = None
        benchmark_data = None
        if requirements.needs_benchmark:
            try:
                benchmark_bundle = self._scan_benchmark_bundle(
                    market=normalized_market,
                    period=requirements.price_period,
                )
                benchmark_data = benchmark_bundle.data if benchmark_bundle is not None else None
                if benchmark_data is None or benchmark_data.empty:
                    fetch_errors["benchmark_data"] = "No benchmark data returned"
            except Exception as e:
                logger.error(f"Error fetching benchmark data: {e}")
                fetch_errors["benchmark_data"] = str(e)

        # 3. Fetch fundamentals (if needed, using cache)
        fundamentals = None
        if requirements.needs_fundamentals or requirements.needs_event_calendar:
            try:
                # Use cache service instead of direct API call (no rate limiting needed - cache handles it)
                fundamentals = self._fetch_with_retry(
                    self.fundamentals_cache.get_fundamentals,
                    canonical_symbol,
                    force_refresh=False,  # Use cache by default
                    market=normalized_market,
                )
                if fundamentals is None and requirements.needs_fundamentals:
                    fetch_errors["fundamentals"] = "No fundamental data returned"
            except Exception as e:
                logger.warning(f"Error fetching fundamentals for {normalized_symbol}: {e}")
                fetch_errors["fundamentals"] = str(e)

        # 4. Extract quarterly growth from fundamentals (consolidated cache)
        quarterly_growth = None
        if requirements.needs_quarterly_growth and fundamentals:
            quarterly_growth = _quarterly_growth(fundamentals)

        # 5. Earnings history - no longer used (consolidated into fundamentals)
        # CANSLIM now uses eps_growth_yy from fundamentals instead
        earnings_history = None

        next_earnings_date, event_calendar_available = self._prepare_event_calendar(
            symbol=canonical_symbol,
            price_data=price_data,
            requirements=requirements,
            fetch_errors=fetch_errors,
            fundamentals=fundamentals,
        )

        # Create StockData container
        stock_data = StockData(
            symbol=canonical_symbol,
            price_data=_scan_price_frame(price_data),
            benchmark_data=benchmark_data if benchmark_data is not None else pd.DataFrame(),
            fundamentals=fundamentals,
            quarterly_growth=quarterly_growth,
            earnings_history=earnings_history,
            next_earnings_date=next_earnings_date,
            event_calendar_available=event_calendar_available,
            benchmark_symbol=(
                benchmark_bundle.benchmark_symbol
                if benchmark_bundle is not None
                else None
            ),
            benchmark_role=(
                benchmark_bundle.benchmark_role
                if benchmark_bundle is not None
                else None
            ),
            benchmark_kind=(
                benchmark_bundle.benchmark_kind
                if benchmark_bundle is not None
                else None
            ),
            benchmark_candidates=(
                benchmark_bundle.candidate_symbols
                if benchmark_bundle is not None
                else ()
            ),
            market=normalized_market,
            exchange=identity.exchange,
            currency=identity.currency,
            timezone=identity.timezone,
            local_code=identity.local_code,
            fetch_errors=fetch_errors
        )
        if requirements.needs_prior_5y_volume:
            self._attach_prior_volume([stock_data], requirements.price_period)

        if not allow_partial and fetch_errors:
            raise DataFetchError(canonical_symbol, fetch_errors, partial_data=stock_data)

        return stock_data

    def prepare_data_bulk(
        self,
        symbols: List[str],
        requirements: DataRequirements,
        *,
        allow_partial: bool = True,
        batch_only_prices: bool = False,
        batch_only_fundamentals: bool = False,
        cache_only: bool = False,
    ) -> Dict[str, StockData]:
        """
        Fetch data for multiple stocks efficiently using bulk cache operations.

        Uses Redis pipelines to fetch cache data for all symbols in a single
        network call (10-20x faster than individual lookups).

        This is Phase 3 optimization: for a batch of 50 stocks, instead of
        making 150 individual Redis calls (50 × 3 caches), we make just
        3 pipeline calls (1 per cache type).

        Args:
            symbols: List of stock symbols
            requirements: Merged data requirements
            allow_partial: If False, raise DataFetchError when any component fails.
            batch_only_prices / batch_only_fundamentals: No per-symbol fallback
                fetch for symbols the bulk read did not return.
            cache_only: Implies ``batch_only_prices``, and the bulk per-stock
                price read does not call a provider either (see
                ``PriceCacheService.get_many``). The benchmark lookup below
                still can; manual scans are refused up front when it would
                need to (#455).

        Returns:
            Dict mapping symbols to their StockData objects
        """
        if not symbols:
            return {}

        logger.info(f"Preparing data for {len(symbols)} symbols using bulk cache operations")
        resolver = getattr(self, "_security_master", None) or SecurityMasterResolver()
        requested_keys = [resolver.normalize_symbol(symbol) for symbol in symbols]
        identities = [self._resolve_identity(symbol) for symbol in symbols]
        canonical_symbols = [identity.canonical_symbol for identity in identities]
        unique_canonical_symbols = list(dict.fromkeys(canonical_symbols))
        market_by_symbol = {
            identity.canonical_symbol: identity.market or "US"
            for identity in identities
        }

        # PHASE 3 OPTIMIZATION: Bulk cache lookups using Redis pipelines
        # Instead of N individual Redis calls, make 2 pipeline calls (1 per cache type)
        # Get cached data for all symbols in parallel
        # Price data is always needed (no needs_price_data flag)
        # IMPORTANT: Pass period so get_many() can fall back to database if Redis only has 30 days
        cached_prices = self.price_cache.get_many(
            unique_canonical_symbols,
            period=requirements.price_period,
            market_by_symbol=market_by_symbol,
            cache_only=cache_only,
        )
        # Fundamentals cache now includes quarterly growth data (consolidated)
        cached_fundamentals = (
            self.fundamentals_cache.get_many(
                unique_canonical_symbols,
                market_by_symbol=market_by_symbol,
            )
            if requirements.needs_fundamentals or requirements.needs_event_calendar
            else {}
        )

        # Get benchmark data once per market (shared by symbols in that market)
        benchmark_bundle_by_market: dict[str, BenchmarkDataBundle | None] = {}
        all_errors: dict[str, str] = {}
        if requirements.needs_benchmark:
            unique_markets = sorted({identity.market or "US" for identity in identities})
            for market in unique_markets:
                try:
                    benchmark_bundle = self._scan_benchmark_bundle(
                        market=market,
                        period=requirements.price_period,
                    )
                    benchmark_data = benchmark_bundle.data if benchmark_bundle is not None else None
                    if benchmark_data is None or benchmark_data.empty:
                        logger.warning("No benchmark data returned for market %s", market)
                        all_errors[f"<bulk>/benchmark_data:{market}"] = "No benchmark data returned"
                        benchmark_bundle_by_market[market] = None
                    else:
                        benchmark_bundle_by_market[market] = benchmark_bundle
                except Exception as e:
                    logger.warning("Error fetching benchmark data for market %s: %s", market, e)
                    all_errors[f"<bulk>/benchmark_data:{market}"] = str(e)
                    benchmark_bundle_by_market[market] = None

        # Build StockData for each symbol
        results = {}
        for requested_key, identity in zip(requested_keys, identities):
            symbol = identity.canonical_symbol
            fetch_errors = {}
            normalized_market = identity.market or "US"

            # Get price data (from cache or fetch)
            # Note: get_many() already handles sufficiency checks and database fallback
            price_data = cached_prices.get(symbol)

            if price_data is None or price_data.empty:
                if batch_only_prices or cache_only:
                    fetch_errors["price_data"] = "No price data returned from batch-only price path"
                    price_data = pd.DataFrame()
                else:
                    # Cache miss or insufficient - fetch directly
                    # (yfinance_service has its own rate limiter)
                    try:
                        if normalized_market == "CN" and symbol.endswith(".BJ"):
                            fetch_errors["price_data"] = "No price data returned; Yahoo fallback disabled for Beijing"
                        else:
                            price_data = self._fetch_with_retry(
                                self._yfinance_service.get_historical_data,
                                symbol,
                                period=requirements.price_period,
                            )
                            if price_data is None or price_data.empty:
                                fetch_errors["price_data"] = "No price data returned"
                    except Exception as e:
                        logger.error(f"Error fetching price data for {symbol}: {e}")
                        fetch_errors["price_data"] = str(e)
                        price_data = pd.DataFrame()

            # Get fundamentals (from cache or fetch)
            fundamentals = cached_fundamentals.get(symbol)
            if fundamentals is None and requirements.needs_fundamentals:
                if batch_only_fundamentals:
                    fetch_errors["fundamentals"] = "No fundamental data returned from batch-only fundamentals path"
                else:
                    # Cache miss - fetch
                    try:
                        fundamentals = self._fetch_with_retry(
                            self.fundamentals_cache.get_fundamentals,
                            symbol,
                            force_refresh=False,
                            market=normalized_market,
                        )
                        if fundamentals is None:
                            fetch_errors["fundamentals"] = "No fundamental data returned"
                    except Exception as e:
                        logger.warning(f"Error fetching fundamentals for {symbol}: {e}")
                        fetch_errors["fundamentals"] = str(e)

            # Extract quarterly growth from fundamentals (consolidated cache)
            quarterly_growth = None
            if requirements.needs_quarterly_growth and fundamentals:
                quarterly_growth = _quarterly_growth(fundamentals)

            # Earnings history - no longer used (consolidated into fundamentals)
            # CANSLIM now uses eps_growth_yy from fundamentals instead
            earnings_history = None

            next_earnings_date, event_calendar_available = (
                self._prepare_event_calendar(
                    symbol=symbol,
                    price_data=price_data,
                    requirements=requirements,
                    fetch_errors=fetch_errors,
                    fundamentals=fundamentals,
                    allow_remote=False,
                )
            )

            # Create StockData
            market_benchmark_bundle = (
                benchmark_bundle_by_market.get(normalized_market)
                if requirements.needs_benchmark
                else None
            )
            market_benchmark_data = (
                market_benchmark_bundle.data
                if market_benchmark_bundle is not None
                else None
            )
            if requirements.needs_benchmark and (
                market_benchmark_data is None or market_benchmark_data.empty
            ):
                fetch_errors["benchmark_data"] = (
                    f"No benchmark data returned for market {normalized_market}"
                )
            results[requested_key] = StockData(
                symbol=symbol,
                price_data=_scan_price_frame(price_data),
                benchmark_data=(
                    market_benchmark_data
                    if market_benchmark_data is not None
                    else pd.DataFrame()
                ),
                fundamentals=fundamentals,
                quarterly_growth=quarterly_growth,
                earnings_history=earnings_history,
                next_earnings_date=next_earnings_date,
                event_calendar_available=event_calendar_available,
                benchmark_symbol=(
                    market_benchmark_bundle.benchmark_symbol
                    if market_benchmark_bundle is not None
                    else None
                ),
                benchmark_role=(
                    market_benchmark_bundle.benchmark_role
                    if market_benchmark_bundle is not None
                    else None
                ),
                benchmark_kind=(
                    market_benchmark_bundle.benchmark_kind
                    if market_benchmark_bundle is not None
                    else None
                ),
                benchmark_candidates=(
                    market_benchmark_bundle.candidate_symbols
                    if market_benchmark_bundle is not None
                    else ()
                ),
                market=normalized_market,
                exchange=identity.exchange,
                currency=identity.currency,
                timezone=identity.timezone,
                local_code=identity.local_code,
                fetch_errors=fetch_errors
            )

            # Collect per-symbol errors into namespaced dict for bulk error reporting
            for key, msg in fetch_errors.items():
                all_errors[f"{requested_key}/{key}"] = msg

        if requirements.needs_prior_5y_volume:
            prior_volume_error = self._attach_prior_volume(results.values(), requirements.price_period)
            if prior_volume_error:
                all_errors["<bulk>/prior_volume"] = prior_volume_error

        logger.info(f"Bulk data preparation completed for {len(results)} symbols")

        if results:
            # Always detect mixed-market so cap/volume filters use USD columns
            # even when no RS filter is requested (needs_benchmark=False).
            self._detect_and_set_mixed_market_flag(results)
        if not allow_partial and all_errors:
            raise DataFetchError("<bulk>", all_errors, partial_data=results)

        return results

    def _fetch_fundamentals(self, symbol: str) -> Optional[Dict]:
        """
        Fetch fundamental data for a symbol.

        Returns:
            Dict with fundamental metrics or None
        """
        try:
            import yfinance as yf

            from ..config import settings
            self._rate_limiter.wait("yfinance", min_interval_s=1.0 / settings.yfinance_rate_limit)

            ticker = yf.Ticker(symbol)
            info = ticker.info

            # Extract key fundamentals
            fundamentals = {
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "price_to_book": info.get("priceToBook"),
                "price_to_sales": info.get("priceToSalesTrailing12Months"),
                "dividend_yield": info.get("dividendYield"),
                "profit_margin": info.get("profitMargins"),
                "operating_margin": info.get("operatingMargins"),
                "roe": info.get("returnOnEquity"),
                "roa": info.get("returnOnAssets"),
                "debt_to_equity": info.get("debtToEquity"),
                "current_ratio": info.get("currentRatio"),
                "quick_ratio": info.get("quickRatio"),
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                "institutional_ownership": info.get("heldPercentInstitutions"),
                "short_ratio": info.get("shortRatio"),
                "short_percent": info.get("shortPercentOfFloat"),
                "beta": info.get("beta"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                # IPO date: yfinance provides firstTradeDateMilliseconds (in ms), convert to seconds
                "first_trade_date": info.get("firstTradeDateMilliseconds") / 1000 if info.get("firstTradeDateMilliseconds") else None,
            }

            return fundamentals

        except Exception as e:
            logger.error(f"Error extracting fundamentals for {symbol}: {e}")
            return None

    def validate_data(self, data: StockData, min_days: int = 100) -> bool:
        """
        Validate that we have sufficient data for screening.

        Args:
            data: StockData to validate
            min_days: Minimum number of price data points required

        Returns:
            True if data is valid for screening
        """
        # Must have price data
        if data.price_data is None or data.price_data.empty:
            logger.warning(f"{data.symbol}: No price data")
            return False

        # Must have minimum number of days
        if len(data.price_data) < min_days:
            logger.warning(
                f"{data.symbol}: Insufficient price data "
                f"({len(data.price_data)} days, need {min_days})"
            )
            return False

        return True

"""
Benchmark Cache Service for market-aware benchmark data caching.

Provides singleton-style caching of benchmark data to eliminate redundant API calls
during bulk scans. Uses Redis for hot cache with database persistence.
"""
import logging
import time
from typing import Any, Optional, Callable
from datetime import date, datetime, timedelta
from uuid import uuid4
import pandas as pd
from sqlalchemy.orm import Session

try:
    import redis  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in desktop packaging
    redis = Any  # type: ignore

from ..database import SessionLocal
from ..models.stock import StockPrice
from ..config import settings
from .redis_pool import get_redis_client, is_redis_enabled
from .market_calendar_service import MarketCalendarService
from .benchmark_registry_service import benchmark_registry
from .benchmark_resolution import (
    BenchmarkCandidateOutcome,
    BenchmarkCandidateSource,
    BenchmarkCandidateStatus,
    BenchmarkDataBundle,
    BenchmarkFallbackPolicy,
    BenchmarkResolution,
    BenchmarkResolver,
    benchmark_data_meets_required_date,
)
from .cache.market_cache_policy import MarketAwareCachePolicy, market_cache_policy
from .cache.redis_codec import decode_frame, encode_frame
from .price_cache_service import DEFAULT_PERIOD_DAYS, PERIOD_DAYS
from .price_row_normalization import (
    normalize_price_frame,
    stock_price_frame,
    stock_price_row_from_ohlcv,
)
from ..utils.market_hours import get_eastern_now, get_last_trading_day, is_market_open, is_trading_day

logger = logging.getLogger(__name__)

# Delete the lock only while it still holds our token, so a holder that
# outlived LOCK_EXPIRY_SECONDS never deletes its successor's lock.
_LOCK_RELEASE_LUA = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class BenchmarkCacheService:
    """
    Singleton service for caching benchmark (SPY) data.

    Strategy:
    - Store SPY in Redis with 24-hour TTL (expires after market close)
    - Persist to StockPrice table for historical reference
    - Thread-safe singleton pattern for concurrent Celery workers
    - Automatic refresh if data is stale
    """

    # Redis keys
    REDIS_KEY_PREFIX = "benchmark:"
    REDIS_LOCK_KEY_SUFFIX = ":lock"

    # TTL: expires at market close + 1 hour buffer
    CACHE_TTL_SECONDS = 86400  # 24 hours
    LOCK_TIMEOUT_SECONDS = 10  # Max time to wait for lock
    LOCK_EXPIRY_SECONDS = 30  # Lock auto-expires after 30 seconds

    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        session_factory: Optional[Callable[[], Session]] = None,
        cache_policy: MarketAwareCachePolicy = market_cache_policy,
    ):
        """Initialize benchmark cache service."""
        self._session_factory = session_factory or SessionLocal
        self._cache_policy = cache_policy
        if redis_client:
            self._redis_client = redis_client
        else:
            # Use shared connection pool for efficiency
            self._redis_client = get_redis_client()
            if self._redis_client:
                logger.info("Connected to Redis for benchmark caching (using shared pool)")
            elif is_redis_enabled():
                logger.warning("Redis connection failed. Will use database fallback.")
            else:
                logger.info("Redis disabled for this runtime. Using database fallback.")
        self._market_calendar = MarketCalendarService()
        self._benchmark_registry = benchmark_registry

    def _normalize_market(self, market: str | None) -> str:
        return self._benchmark_registry.normalize_market(market)

    def get_benchmark_symbol(self, market: str = "US") -> str:
        return self._benchmark_registry.get_primary_symbol(market)

    def get_benchmark_candidates(self, market: str = "US") -> list[str]:
        return self._benchmark_registry.get_candidate_symbols(market)

    def _redis_data_key(self, benchmark_symbol: str, period: str, market: str) -> str:
        return self._cache_policy.key(
            "benchmark",
            benchmark_symbol,
            market=market,
            parts=(period,),
        )

    def _redis_lock_key(self, benchmark_symbol: str, period: str, market: str) -> str:
        return self._cache_policy.lock_key(
            "benchmark",
            benchmark_symbol,
            market=market,
            parts=(period,),
        )

    def get_spy_data(
        self,
        period: str = "2y",
        force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        """
        Compatibility wrapper for legacy SPY callers.
        """
        return self.get_benchmark_data(
            market="US",
            period=period,
            force_refresh=force_refresh,
        )

    def get_benchmark_data(
        self,
        market: str = "US",
        period: str = "2y",
        force_refresh: bool = False,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get benchmark data with market-aware caching.

        Args:
            market: Market code (US, HK, JP, TW)
            period: Time period ('1y' or '2y')
            force_refresh: Force fetch from yfinance, bypass cache

        Returns:
            DataFrame with OHLCV data for market benchmark

        Logic:
        1. Check Redis for cached benchmark
        2. If miss, acquire distributed lock
        3. Fetch from yfinance (once!)
        4. Cache in Redis + persist to database
        5. Return to all waiting callers
        """
        bundle = self.get_benchmark_bundle(
            market=market,
            period=period,
            force_refresh=force_refresh,
            required_as_of_date=required_as_of_date,
        )
        return bundle.data if bundle is not None else None

    def get_benchmark_bundle(
        self,
        market: str = "US",
        period: str = "2y",
        force_refresh: bool = False,
        fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
        required_as_of_date: date | None = None,
    ) -> Optional[BenchmarkDataBundle]:
        """Resolve benchmark data plus the selected candidate metadata."""
        return self.resolve_benchmark_bundle(
            market=market,
            period=period,
            force_refresh=force_refresh,
            fallback_policy=fallback_policy,
            required_as_of_date=required_as_of_date,
        ).bundle

    def resolve_benchmark_bundle(
        self,
        market: str = "US",
        period: str = "2y",
        force_refresh: bool = False,
        fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
        required_as_of_date: date | None = None,
    ) -> BenchmarkResolution:
        """Resolve benchmark data and return selection diagnostics explicitly."""
        return BenchmarkResolver(
            adapter=self,
            registry=self._benchmark_registry,
        ).resolve(
            market=market,
            period=period,
            force_refresh=force_refresh,
            fallback_policy=fallback_policy,
            required_as_of_date=required_as_of_date,
        )

    def load_benchmark_from_redis(
        self,
        benchmark_symbol: str,
        period: str,
        market: str,
    ) -> Optional[pd.DataFrame]:
        """Resolver-facing Redis cache lookup."""
        return self._get_from_redis(
            benchmark_symbol=benchmark_symbol,
            period=period,
            market=market,
        )

    def load_benchmark_from_database(
        self,
        benchmark_symbol: str,
        period: str,
        market: str = "US",
    ) -> Optional[pd.DataFrame]:
        """Resolver-facing database cache lookup."""
        return self._get_from_database(
            benchmark_symbol=benchmark_symbol,
            period=period,
            market=market,
        )

    def benchmark_data_is_fresh(
        self,
        data: pd.DataFrame,
        market: str = "US",
        max_age_hours: int = 24,
    ) -> bool:
        """Resolver-facing freshness check."""
        return self._is_data_fresh(
            data=data,
            market=market,
            max_age_hours=max_age_hours,
        )

    def store_benchmark_in_redis(
        self,
        benchmark_symbol: str,
        period: str,
        data: pd.DataFrame,
        market: str = "US",
    ) -> None:
        """Resolver-facing Redis cache write."""
        self._store_in_redis(
            benchmark_symbol=benchmark_symbol,
            period=period,
            data=data,
            market=market,
        )

    def fetch_and_cache_benchmark(
        self,
        benchmark_symbol: str,
        market: str,
        period: str,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        """Resolver-facing benchmark fetch path."""
        return self._fetch_and_cache_benchmark(
            benchmark_symbol=benchmark_symbol,
            market=market,
            period=period,
            required_as_of_date=required_as_of_date,
        )

    def _get_from_redis(
        self,
        benchmark_symbol: str,
        period: str,
        market: str,
    ) -> Optional[pd.DataFrame]:
        """Get cached benchmark data from Redis."""
        if not self._redis_client:
            return None

        try:
            redis_key = self._redis_data_key(benchmark_symbol, period, market=market)
            cached_bytes = self._redis_client.get(redis_key)

            if cached_bytes:
                # A legacy (pickled) payload decodes to None: a miss.
                df = normalize_price_frame(decode_frame(cached_bytes))
                if df is None:
                    return None
                logger.debug("Retrieved benchmark %s %s from Redis (%s rows)", benchmark_symbol, period, len(df))
                return df

            return None

        except Exception as e:
            logger.warning(f"Error reading from Redis: {e}")
            return None

    def _get_from_database(
        self,
        benchmark_symbol: str,
        period: str,
        market: str = "US",
    ) -> Optional[pd.DataFrame]:
        """Get cached benchmark data from database."""
        db = self._session_factory()

        try:
            # Calculate date range
            try:
                end_date = self._market_calendar.market_now(market).date()
            except Exception:
                end_date = datetime.utcnow().date()

            start_date = end_date - timedelta(days=PERIOD_DAYS.get(period, DEFAULT_PERIOD_DAYS))

            # Column select: several times cheaper than loading ORM entities (#418).
            prices = db.query(
                StockPrice.date,
                StockPrice.open,
                StockPrice.high,
                StockPrice.low,
                StockPrice.close,
                StockPrice.volume,
            ).filter(
                StockPrice.symbol == benchmark_symbol,
                StockPrice.date >= start_date,
                StockPrice.date <= end_date
            ).order_by(StockPrice.date.asc()).all()

            if not prices or len(prices) < 100:  # Need substantial data
                logger.debug("Insufficient data in database for benchmark %s %s", benchmark_symbol, period)
                return None

            df = normalize_price_frame(stock_price_frame(prices, include_adj_close=False), min_rows=100)
            if df is None:
                logger.debug("No finite database rows for benchmark %s %s", benchmark_symbol, period)
                return None

            logger.debug("Retrieved benchmark %s %s from database (%s rows)", benchmark_symbol, period, len(df))
            return df

        except Exception as e:
            logger.error(f"Error reading from database: {e}", exc_info=True)
            return None

        finally:
            db.close()

    def _fetch_from_yfinance(self, benchmark_symbol: str, period: str) -> Optional[pd.DataFrame]:
        """Fetch benchmark data from yfinance."""
        # Import here to avoid circular dependency
        from .yfinance_service import YFinanceService

        yfinance_service = YFinanceService()
        return yfinance_service.get_historical_data(
            benchmark_symbol,
            period=period,
            use_cache=False,
        )

    def _fetch_normalized_from_yfinance(self, benchmark_symbol: str, period: str) -> Optional[pd.DataFrame]:
        data = normalize_price_frame(self._fetch_from_yfinance(benchmark_symbol, period))
        if data is None:
            logger.error("Failed to fetch finite benchmark %s data from yfinance", benchmark_symbol)
        return data

    def _fetch_from_cn_index_provider(
        self,
        benchmark_symbol: str,
        period: str,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        from .cn_market_data_service import CnMarketDataService

        return CnMarketDataService().index_ohlcv_dataframe(
            benchmark_symbol,
            period=period,
            end=required_as_of_date,
            required_as_of_date=required_as_of_date,
        )

    def _fetch_normalized_benchmark(
        self,
        benchmark_symbol: str,
        period: str,
        market: str,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        normalized_market = self._normalize_market(market)
        if normalized_market == "CN":
            try:
                data = normalize_price_frame(
                    self._fetch_from_cn_index_provider(
                        benchmark_symbol,
                        period,
                        required_as_of_date=required_as_of_date,
                    )
                )
            except Exception as exc:  # pragma: no cover - provider/network variability
                logger.warning(
                    "CN index provider fetch failed for benchmark %s (%s): %s",
                    benchmark_symbol,
                    period,
                    exc,
                )
            else:
                if data is not None:
                    if not benchmark_data_meets_required_date(
                        data,
                        required_as_of_date=required_as_of_date,
                    ):
                        logger.warning(
                            "CN index provider benchmark %s is stale for %s; falling back to yfinance",
                            benchmark_symbol,
                            required_as_of_date.isoformat() if required_as_of_date else None,
                        )
                    else:
                        logger.info(
                            "Fetched CN benchmark %s %s from CN index provider",
                            benchmark_symbol,
                            period,
                        )
                        return data
                else:
                    logger.info(
                        "CN index provider returned no finite benchmark %s data; falling back to yfinance",
                        benchmark_symbol,
                    )
        return self._fetch_normalized_from_yfinance(benchmark_symbol, period)

    def _fetch_and_cache_benchmark(
        self,
        benchmark_symbol: str,
        market: str,
        period: str,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch benchmark from yfinance and cache it.

        Uses distributed lock to prevent multiple workers from fetching simultaneously.
        """
        # No Redis means no distributed coordination is possible; fetch directly
        # and persist to DB so subsequent calls can still hit local cache.
        if not self._redis_client:
            benchmark_data = self._fetch_normalized_benchmark(
                benchmark_symbol,
                period,
                market,
                required_as_of_date=required_as_of_date,
            )
            if benchmark_data is None:
                return None
            self._store_in_database(benchmark_symbol=benchmark_symbol, data=benchmark_data)
            return benchmark_data

        lock_key = self._redis_lock_key(benchmark_symbol, period, market=market)
        lock_token = uuid4().hex
        # Try to acquire lock
        lock_acquired = False
        if self._redis_client:
            try:
                lock_acquired = self._redis_client.set(
                    lock_key,
                    lock_token,
                    nx=True,  # Only set if not exists
                    ex=self.LOCK_EXPIRY_SECONDS
                )
            except Exception as e:
                logger.warning(f"Error acquiring lock: {e}")

        if not lock_acquired:
            # Another worker is fetching - wait for it to complete
            logger.info("Another worker is fetching benchmark %s (%s) - waiting...", benchmark_symbol, period)
            return self._wait_for_cache(
                benchmark_symbol=benchmark_symbol,
                period=period,
                market=market,
                required_as_of_date=required_as_of_date,
            )

        try:
            # We have the lock - fetch from the market-specific benchmark provider.
            logger.info("Fetching benchmark %s for market %s (%s)", benchmark_symbol, market, period)

            benchmark_data = self._fetch_normalized_benchmark(
                benchmark_symbol,
                period,
                market,
                required_as_of_date=required_as_of_date,
            )
            if benchmark_data is None:
                return None

            logger.info("Fetched benchmark %s %s: %s rows", benchmark_symbol, period, len(benchmark_data))

            # Redis holds only a history that reaches the required date, so a
            # waiter on the lock never adopts a short one as current. The
            # database keeps every real bar either way (insert-only).
            if benchmark_data_meets_required_date(
                benchmark_data, required_as_of_date=required_as_of_date
            ):
                self._store_in_redis(
                    benchmark_symbol=benchmark_symbol,
                    period=period,
                    data=benchmark_data,
                    market=market,
                )
            else:
                logger.info(
                    "Benchmark %s %s ends before %s; not cached in Redis",
                    benchmark_symbol, period, required_as_of_date,
                )

            # Persist to database
            self._store_in_database(benchmark_symbol=benchmark_symbol, data=benchmark_data)

            return benchmark_data

        finally:
            if self._redis_client and lock_acquired:
                try:
                    self._redis_client.eval(_LOCK_RELEASE_LUA, 1, lock_key, lock_token)
                except Exception as e:
                    logger.warning(f"Error releasing lock: {e}")

    def _wait_for_cache(
        self,
        benchmark_symbol: str,
        period: str,
        market: str,
        max_wait_seconds: int = None,
        required_as_of_date: date | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Wait for another worker to cache benchmark data.

        Polls Redis every 0.5 seconds for cached data.
        """
        if max_wait_seconds is None:
            max_wait_seconds = self.LOCK_TIMEOUT_SECONDS

        start_time = time.time()

        while (time.time() - start_time) < max_wait_seconds:
            # Check if data is now in cache
            cached_data = self._get_from_redis(
                benchmark_symbol=benchmark_symbol,
                period=period,
                market=market,
            )
            if cached_data is not None:
                logger.info("Benchmark %s %s is now cached by another worker", benchmark_symbol, period)
                return cached_data

            time.sleep(0.5)

        # Timeout - fetch directly as fallback
        logger.warning("Timeout waiting for benchmark %s %s cache - fetching directly", benchmark_symbol, period)
        benchmark_data = self._fetch_normalized_benchmark(
            benchmark_symbol,
            period,
            market,
            required_as_of_date=required_as_of_date,
        )
        if benchmark_data is not None:
            # Persist fallback fetch so future calls can use DB cache even when
            # lock-holder failed to populate Redis.
            self._store_in_database(benchmark_symbol=benchmark_symbol, data=benchmark_data)
        return benchmark_data

    def _store_in_redis(
        self,
        benchmark_symbol: str,
        period: str,
        data: pd.DataFrame,
        market: str = "US",
    ) -> None:
        """Store benchmark data in Redis."""
        if not self._redis_client:
            return

        try:
            data = normalize_price_frame(data)
            if data is None:
                return

            redis_key = self._redis_data_key(benchmark_symbol, period, market=market)

            self._redis_client.setex(
                redis_key,
                self._cache_policy.ttl_seconds("benchmark", market=market),
                encode_frame(data),
            )

            logger.info(
                "Cached benchmark %s %s in Redis (TTL: %ss)",
                benchmark_symbol,
                period,
                self._cache_policy.ttl_seconds("benchmark", market=market),
            )

        except Exception as e:
            logger.error(f"Error storing in Redis: {e}", exc_info=True)

    def _store_in_database(self, benchmark_symbol: str, data: pd.DataFrame) -> None:
        """
        Store benchmark data in database (StockPrice table).

        Uses bulk insert for efficiency (same pattern as PriceCacheService).
        """
        db = self._session_factory()

        try:
            # Reset index to get Date as a column
            data = normalize_price_frame(data)
            if data is None:
                logger.warning("No finite benchmark %s close rows to persist", benchmark_symbol)
                return
            df = data.reset_index()

            # Fetch all existing dates for benchmark upfront (avoid N+1 queries)
            existing_dates_query = db.query(StockPrice.date).filter(
                StockPrice.symbol == benchmark_symbol
            )
            existing_dates = set([row[0] for row in existing_dates_query.all()])

            # Prepare bulk insert data - only for dates that don't exist
            rows_to_insert = []

            for _, row in df.iterrows():
                row_date = row['Date']

                # Convert pd.Timestamp to date for proper comparison
                if isinstance(row_date, pd.Timestamp):
                    row_date = row_date.date()
                elif isinstance(row_date, datetime):
                    row_date = row_date.date()

                # Skip if already exists
                if row_date in existing_dates:
                    continue

                # Prepare row for bulk insert
                try:
                    price_dict = stock_price_row_from_ohlcv(
                        symbol=benchmark_symbol,
                        row_date=row_date,
                        row=row,
                    )
                    if price_dict is None:
                        continue
                    rows_to_insert.append(price_dict)

                except Exception as e:
                    logger.warning("Error preparing benchmark %s row for %s: %s", benchmark_symbol, row.get("Date"), e)
                    continue

            # Bulk insert all new rows in one operation
            if rows_to_insert:
                db.bulk_insert_mappings(StockPrice, rows_to_insert)
                db.commit()
                logger.info("Bulk inserted %s new benchmark %s rows to database", len(rows_to_insert), benchmark_symbol)
            else:
                logger.debug("No new benchmark %s rows to persist", benchmark_symbol)

        except Exception as e:
            logger.error("Error storing benchmark %s in database: %s", benchmark_symbol, e, exc_info=True)
            db.rollback()

        finally:
            db.close()

    def _is_data_fresh(self, data: pd.DataFrame, market: str = "US", max_age_hours: int = 24) -> bool:
        """
        Check if cached benchmark data is still fresh using market-aware trading-day logic.

        US continues using legacy NYSE helper for parity. Non-US uses
        exchange_calendars where available and falls back to max-age checks.
        """
        if data is None or data.empty:
            return False

        try:
            last_date = data.index[-1]
            if not isinstance(last_date, pd.Timestamp):
                last_date = pd.Timestamp(last_date)

            normalized_market = self._normalize_market(market)
            expected = None
            try:
                expected = self._market_calendar.last_completed_trading_day(normalized_market)
            except Exception:
                expected = None
            if expected is None:
                if normalized_market == "US":
                    return self._is_us_data_fresh_without_exchange_calendars(last_date)
                # Calendar fallback: avoid weekend/holiday false-stale by allowing data
                # through the next business day when exchange calendar lookup is unavailable.
                return self._is_data_fresh_without_calendar(last_date, max_age_hours=max_age_hours)

            is_fresh = last_date.date() >= expected
            if not is_fresh:
                logger.debug(
                    "Benchmark data stale for market %s (last: %s, expected: %s)",
                    normalized_market,
                    last_date.date(),
                    expected,
                )
            return is_fresh

        except Exception as e:
            logger.warning(f"Error checking data freshness: {e}")
            return False

    @staticmethod
    def _is_data_fresh_without_calendar(last_date: pd.Timestamp, max_age_hours: int = 24) -> bool:
        """Fallback freshness policy when exchange calendar is unavailable."""
        last_ts = pd.Timestamp(last_date)
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        else:
            last_ts = last_ts.tz_convert("UTC")

        now_utc = pd.Timestamp.utcnow()
        if now_utc.tzinfo is None:
            now_utc = now_utc.tz_localize("UTC")

        latest_allowed = now_utc - pd.Timedelta(hours=max_age_hours)
        if last_ts >= latest_allowed:
            return True

        # Allow Friday (or latest business-day) data to remain fresh until the end of
        # the next business day when calendars are unavailable (e.g., lookup failure).
        business_days_after_last = pd.bdate_range(
            start=last_ts.date() + timedelta(days=1),
            end=now_utc.date(),
        )
        return len(business_days_after_last) <= 1

    @staticmethod
    def _is_us_data_fresh_without_exchange_calendars(last_date: pd.Timestamp) -> bool:
        """US-specific fallback that preserves NYSE holiday semantics via market_hours."""
        eastern_now = get_eastern_now()
        today = eastern_now.date()
        if is_trading_day(today) and not is_market_open(eastern_now) and eastern_now.hour >= 17:
            # After 5 PM ET on a trading day, today's close should be available.
            expected = today
        else:
            # Pre-market, intraday, weekend, and holidays: previous completed trading day.
            expected = get_last_trading_day(today - timedelta(days=1))
        return last_date.date() >= expected

    def invalidate_cache(self, period: str = None) -> None:
        """
        Invalidate cached benchmark data.

        Args:
            period: Specific period to invalidate, or None for all
        """
        if not self._redis_client:
            logger.warning("Redis not available for cache invalidation")
            return

        try:
            keys: list[str]
            if period:
                keys = [
                    self._redis_data_key(symbol, period, market=market)
                    for market in self._benchmark_registry.supported_markets()
                    for symbol in self._benchmark_registry.get_candidate_symbols(market)
                ]
            else:
                keys = []
                for market in self._benchmark_registry.supported_markets():
                    for symbol in self._benchmark_registry.get_candidate_symbols(market):
                        keys.append(self._redis_data_key(symbol, "1y", market=market))
                        keys.append(self._redis_data_key(symbol, "2y", market=market))

            if keys:
                self._redis_client.delete(*keys)
            if period:
                logger.info("Invalidated all benchmark %s cache keys", period)
            else:
                logger.info("Invalidated all benchmark cache keys")

        except Exception as e:
            logger.error(f"Error invalidating cache: {e}", exc_info=True)

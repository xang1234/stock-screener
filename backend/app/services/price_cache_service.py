"""
Price Cache Service for stock OHLCV data caching.

Provides intelligent caching of stock price data with incremental updates
to minimize API calls. Uses Redis for hot cache and database for persistence.

Includes intraday staleness detection to handle data fetched during market
hours that becomes stale after market close.

Canonical price contract ADR:
docs/learning_loop/adr_ll2_e1_canonical_price_contract_v1.md
"""
import hashlib
import itertools
import json
import logging
import uuid
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional, Dict, Iterable, List, Callable, Mapping
from datetime import datetime, timedelta, date, timezone
import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

try:
    import redis  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in desktop packaging
    redis = Any  # type: ignore

from ..database import SessionLocal
from ..domain.markets.cn_symbols import cn_price_symbol_for_native_provider
from ..domain.markets.kr_symbols import is_kr_local_code
from ..models.app_settings import AppSetting
from ..models.stock import StockPrice
from .runtime_activity_staleness import parse_activity_timestamp
from ..models.stock_universe import StockUniverse, UNIVERSE_STATUS_ACTIVE
from ..config import settings
from ..utils.market_hours import (
    is_market_open, get_eastern_now, EASTERN, MARKET_CLOSE_TIME,
    is_trading_day, get_last_trading_day
)
from .cache.price_cache_freshness import (
    PriceCacheFreshnessPolicy,
    fetched_at,
    latest_fetch_metadata,
    warn_calendar_outage,
)
from .daily_price_bundle_contract import daily_price_sync_state_key
from .cache.market_cache_policy import MarketAwareCachePolicy, market_cache_policy
from .cache.price_cache_warmup import PriceCacheWarmupStore
from .cache.redis_codec import decode_frame, encode_frame
from .errors import CacheRefreshError
from .price_row_normalization import (
    normalize_price_batch,
    normalize_price_frame,
    ohlcv_row_mappings,
    STOCK_PRICE_FRAME_COLUMNS,
    STOCK_PRICE_ROW_COLUMNS,
    stock_price_frame,
    stock_price_frames_by_symbol,
    stock_price_row_from_ohlcv,
)
from .stock_price_persistence import persist_stock_price_mappings
from .redis_pool import get_redis_client, get_bulk_redis_client, is_redis_enabled

if TYPE_CHECKING:
    from .market_calendar_service import MarketCalendarService

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _registered_instrument_markets() -> Dict[str, str]:
    """Trading market of key-market instruments fetched outside ``stock_universe`` (e.g. ^HSI)."""
    from ..domain.markets.key_markets import KEY_MARKET_INSTRUMENTS_BY_MARKET

    return {
        instrument.data_symbol.upper(): instrument.market
        for instruments in KEY_MARKET_INSTRUMENTS_BY_MARKET.values()
        for instrument in instruments
    }

# Redis keys for warmup metadata
WARMUP_METADATA_KEY = "cache:warmup:metadata"
WARMUP_HEARTBEAT_KEY = "cache:warmup:heartbeat"

# Calendar days of history per requested period, shared by every cache tier.
PERIOD_DAYS: Dict[str, int] = {
    "5y": 1825,  # 5 years
    "2y": 730,   # 2 years
    "1y": 365,   # 1 year
    "7d": 7,     # live delta top-up
    "max": 3650  # 10 years for max
}
DEFAULT_PERIOD_DAYS = 730  # Unknown periods read as 2y for backward compat


def _period_days(period: str) -> int:
    return PERIOD_DAYS.get(period, DEFAULT_PERIOD_DAYS)


def _rejected_latest_date(
    raw: Optional[pd.DataFrame],
    normalized: Optional[pd.DataFrame],
) -> Optional[date]:
    """Date of the latest fetched bar when normalization dropped it, else None."""
    if raw is None or raw.empty:
        return None
    latest = raw.index.max()
    if normalized is not None and not normalized.empty and normalized.index.max() >= latest:
        return None
    return pd.Timestamp(latest).date()


# Closes within this relative tolerance are on the same price basis; the
# persistence policy's same-basis bar heal (stock_price_persistence) uses it too.
_SAME_BASIS_REL_TOL = 1e-4


def _with_wall_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` indexed by tz-naive session dates, as the database stores them."""
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    return frame.set_axis(index.normalize())


# DataFrame.attrs key on a Redis frame: the window (calendar days) it was cut from.
# A 5y read that returns 250 bars is complete for 5y; a 2y read of 500 bars is not,
# and row counts cannot tell the two apart.
_COVERAGE_ATTR = "price_cache_period_days"


def _float_values(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _redis_value_digest(value: Any) -> str:
    """SHA-1 hex of a value as Redis stores it: what Lua's ``redis.sha1hex`` returns.

    Compare-and-set scripts send this instead of the whole frame they read.
    It is computed from the value itself, so entries from any writer match.
    """
    raw = value if isinstance(value, bytes) else str(value).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


# Missing-key marker for the compare scripts; a digest or lineage is never empty.
_LUA_NIL = ""
# Fewest rows a Redis frame needs before a read trusts it over the database.
_REDIS_FRAME_MIN_ROWS = 200
# Delta-merge compare-and-set writes queued per Redis round trip.
_DELTA_CAS_CHUNK = 200
# DataFrame.attrs key binding the durable bundle revision directly to the encoded
# frame so a DB-only warmup (which writes `recent` without touching `fetch_meta`)
# cannot inherit a newer writer's `fetch_meta.bundle_revision`.
_BUNDLE_REVISION_ATTR = "price_cache_bundle_revision"
# Sentinel distinguishing an unsupplied `bundle_revision` argument from an
# explicitly observed absent revision (`None`).
_UNSET: Any = object()
# Sentinel for a Redis pre-read snapshot that failed; skip DB warming rather
# than risk overwriting a concurrent refresh.
_UNOBSERVED: Any = object()


def _raw_digest_or_nil(raw: Any) -> str:
    """Digest for a present Redis value, or ``_LUA_NIL`` for an absent key."""
    return _LUA_NIL if raw is None else _redis_value_digest(raw)


# A volume read caches this many calendar days past the latest bound it was
# asked for, so the entry still covers the bound as it moves on later days.
_PRIOR_VOLUME_READ_SLACK = timedelta(days=7)


def _volume_series(rows: list, before: date) -> Optional[pd.Series]:
    """Volume of the ``(date, volume)`` rows dated before ``before``; None when there are none."""
    rows = [row for row in rows if row[0] < before]
    if not rows:
        return None
    # A NULL volume makes the column float, as in a period read.
    volume = pd.to_numeric(pd.Series([row[1] for row in rows]), errors="coerce")
    return pd.Series(
        volume.to_numpy(),
        index=pd.DatetimeIndex([row[0] for row in rows], name="Date"),
        name="Volume",
    )


def _encode_volume_rows(rows: list, start: date, end: date, version: str) -> Optional[bytes]:
    """Redis entry for a symbol's ``(date, volume)`` rows from ``start`` up to ``end``,
    read at the symbol's prior-volume ``version``.

    Volumes are stored as int64 with a NULL mask, so only integer volumes
    (what the BIGINT column returns) round-trip exactly; None otherwise.
    """
    volumes = [row[1] for row in rows]
    if any(value is not None and type(value) is not int for value in volumes):
        return None
    frame = pd.DataFrame(
        {
            "Volume": np.array([value or 0 for value in volumes], dtype=np.int64),
            "Null": np.array([value is None for value in volumes], dtype=bool),
        },
        index=pd.DatetimeIndex([row[0] for row in rows], name="Date"),
    )
    frame.attrs = {"start": start, "end": end, "version": version}
    return encode_frame(frame)


def _cached_volume_series(raw: Any, start: date, before: date, version: str) -> Optional[pd.Series]:
    """Volume from ``start`` up to ``before`` in a Redis entry (empty when it holds no such
    bars); None when the entry is absent, malformed, read at another ``version``, or does
    not cover that range."""
    if not isinstance(raw, (bytes, bytearray)):
        return None
    try:
        entry = decode_frame(raw)
    except ValueError:
        return None
    if entry is None or not {"Volume", "Null"} <= set(entry.columns) or entry.index.tz is not None:
        return None
    if entry.attrs.get("version") != version:
        return None
    cached_start, cached_end = entry.attrs.get("start"), entry.attrs.get("end")
    if type(cached_start) is not date or type(cached_end) is not date:
        return None
    if cached_start > start or cached_end < before:
        return None
    # Rows are stored oldest first, one per date.
    first, last = entry.index.searchsorted([pd.Timestamp(start), pd.Timestamp(before)])
    volume = entry["Volume"].to_numpy()[first:last]
    nulls = entry["Null"].to_numpy()[first:last]
    if nulls.any():
        volume = volume.astype("float64")
        volume[nulls] = np.nan
    return pd.Series(volume, index=entry.index[first:last], name="Volume")


class PriceCacheService:
    """
    Service for caching stock price data with incremental updates.

    Strategy:
    - Store the last RECENT_DAYS of data in Redis for fast access
    - Store full historical data in StockPrice table
    - Fetch only missing data (incremental updates)
    - Merge cached + new data on retrieval
    """

    # Redis keys
    REDIS_KEY_PREFIX = "price:"
    REDIS_KEY_RECENT = "price:{symbol}:recent"
    REDIS_KEY_FETCH_META = "price:{symbol}:fetch_meta"
    REDIS_KEY_PRIOR_VOLUME = "price:{symbol}:prior_volume"
    # On the coordination Redis: a cache restart or eviction can drop fetch_meta
    # while the partial bar it describes stays in PostgreSQL. Outside "price:*",
    # which the cache-clearing scripts delete.
    REDIS_KEY_PARTIAL_BAR = "partial_bar:{symbol}"
    # Also there, with no TTL, so a cache restart, eviction or price-key clear
    # cannot drop it. It changes with the symbol's rows (retire_prior_volume);
    # a prior_volume entry read at another version is a miss.
    REDIS_KEY_PRIOR_VOLUME_VERSION = "prior_volume_version:{symbol}"

    # TTL settings
    CACHE_TTL_SECONDS = 604800  # 7 days (aligned with config.cache_ttl_seconds)
    RECENT_DAYS = 760  # 2y scans plus a TTL's slack; longer reads fall back to the DB

    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        session_factory: Optional[Callable[[], Session]] = None,
        cache_policy: MarketAwareCachePolicy = market_cache_policy,
        market_calendar: Optional["MarketCalendarService"] = None,
    ):
        """Initialize price cache service."""
        self._session_factory = session_factory or SessionLocal
        self._cache_policy = cache_policy
        self._market_calendar = market_calendar
        if redis_client:
            self._redis_client = redis_client
        else:
            # Use shared connection pool for efficiency
            self._redis_client = get_redis_client()
            if self._redis_client:
                logger.debug("Connected to Redis for price caching (using shared pool)")
            elif is_redis_enabled():
                logger.warning("Redis connection failed. Will use database fallback.")
            else:
                logger.info("Redis disabled for this runtime. Using database fallback.")

        self._freshness_policy = PriceCacheFreshnessPolicy(
            logger=logger,
            redis_client=self._redis_client,
            fetch_meta_key_template=self.REDIS_KEY_FETCH_META,
            get_expected_data_date=lambda market: self._get_expected_data_date(market),
            get_market_calendar=self._calendar,
            resolve_calendar_markets=lambda key_markets: self._calendar_markets(
                list(key_markets), fallback_by_symbol=key_markets
            ),
            read_partial_bars=self._all_partial_bar_markers,
        )
        # Warmup readiness says the session's prices reached PostgreSQL, so it
        # must outlive a cache restart.
        self._warmup_store = PriceCacheWarmupStore(
            logger=logger,
            redis_client=self._coordination_redis(),
            metadata_key=WARMUP_METADATA_KEY,
            heartbeat_key=WARMUP_HEARTBEAT_KEY,
        )

    def get_historical_data(
        self,
        symbol: str,
        period: str = "2y",
        force_refresh: bool = False,
        market: str | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get historical price data with caching and incremental updates.

        Args:
            symbol: Stock ticker symbol
            period: Time period ('1y' or '2y')
            force_refresh: Force fetch from yfinance, bypass cache

        Returns:
            DataFrame with OHLCV data

        Logic:
        1. Check database for cached data
        2. Determine how old the data is
        3. If fresh enough, return from cache
        4. If stale, fetch only missing dates (incremental!)
        5. Merge old + new data
        6. Update cache
        """
        if force_refresh:
            logger.info(f"Force refresh requested for {symbol}")
            return self._fetch_full_and_cache(symbol, period, market=market)

        # Snapshot Redis frame + freshness metadata before reading the database
        # so a concurrent refresh cannot certify rows read before it committed,
        # and a slow DB warm cannot clobber a newer Redis entry.
        calendar_market = self._calendar_markets([symbol], market=market)[symbol]
        pre_recent_raw, pre_meta_raw, pre_meta = self._snapshot_recent_and_meta(
            symbol, calendar_market=calendar_market
        )

        # Try to get cached data from database
        cached_data, last_date = self._get_from_database(symbol, period)

        if cached_data is not None and not cached_data.empty:
            # Check freshness against both pre-read metadata (a concurrent closing
            # refresh cannot certify rows read before it committed) and post-read
            # metadata (a partial intraday bar committed during the DB read is still
            # detected and refreshed).
            intraday_stale = self._is_fetch_metadata_stale(
                pre_meta, market=calendar_market
            ) or self._is_intraday_data_stale(
                symbol, market=market, calendar_market=calendar_market
            )
            if self._is_data_fresh(last_date, market=calendar_market) and not intraday_stale:
                logger.info(f"Cache HIT for {symbol} (Database, last: {last_date})")

                # Also store in Redis for faster next access, only if neither
                # key changed since before the DB read.
                self._store_recent_in_redis(
                    symbol,
                    cached_data,
                    market=market,
                    stamp_fetch_metadata=False,
                    period=period,
                    from_database=True,
                    expected_recent_raw=pre_recent_raw,
                    expected_meta_raw=pre_meta_raw,
                )

                return cached_data
            else:
                # Data is stale - fetch incremental update
                if intraday_stale:
                    logger.info(
                        "Cache HIT but STALE for %s (intraday bar requires after-close refresh) - fetching incremental",
                        symbol,
                    )
                else:
                    logger.info(
                        f"Cache HIT but STALE for {symbol} (last: {last_date}) - fetching incremental"
                    )
                return self._fetch_incremental_and_merge(
                    symbol,
                    period,
                    cached_data,
                    last_date,
                    force_same_day_refresh=intraday_stale,
                    market=market,
                )

        # No cached data - fetch full history
        logger.info(f"Cache MISS for {symbol} - fetching full history")
        return self._fetch_full_and_cache(symbol, period, market=market)

    # Symbols are unique across markets (stock_prices is keyed by symbol and
    # date), so one key per symbol: readers and writers never pick a namespace.
    def _redis_recent_key(self, symbol: str) -> str:
        return self.REDIS_KEY_RECENT.format(symbol=str(symbol).strip().upper())

    def _redis_fetch_meta_key(self, symbol: str) -> str:
        return self.REDIS_KEY_FETCH_META.format(symbol=str(symbol).strip().upper())

    def _redis_prior_volume_key(self, symbol: str) -> str:
        # Not normalized: the entry holds the rows an exact symbol match returned.
        return self.REDIS_KEY_PRIOR_VOLUME.format(symbol=symbol)

    def _prior_volume_version_key(self, symbol: str) -> str:
        return self.REDIS_KEY_PRIOR_VOLUME_VERSION.format(symbol=symbol)

    @staticmethod
    def _legacy_fetch_meta_keys(symbol: str, market: str | None) -> tuple[str, ...]:
        sym = str(symbol).strip().upper()
        normalized_market = (
            str(market).strip().upper() if market and str(market).strip() else None
        )
        markets = tuple(dict.fromkeys(m for m in (normalized_market, "US") if m))
        return tuple(f"price:{m}:{sym}:fetch_meta" for m in markets)

    def get_cached_only(
        self,
        symbol: str,
        period: str = "2y"
    ) -> Optional[pd.DataFrame]:
        """
        Get price data from cache ONLY - does NOT fetch from Yahoo if missing.

        Use this for operations that should only use existing cached data,
        such as signal detection where we don't want to trigger API calls.

        Args:
            symbol: Stock ticker symbol
            period: Time period ('1y', '2y', '5y')

        Returns:
            DataFrame with OHLCV data if cached, None otherwise
        """
        cached_data, last_date = self._get_from_database(symbol, period)
        if cached_data is not None and not cached_data.empty:
            logger.debug(f"Cache-only HIT for {symbol} (last: {last_date})")
            return cached_data
        logger.debug(f"Cache-only MISS for {symbol}")
        return None

    @staticmethod
    def _contains_required_as_of_date(
        data: Optional[pd.DataFrame],
        required_as_of_date: date | None,
    ) -> bool:
        if required_as_of_date is None:
            return True
        if data is None or data.empty:
            return False
        # Compare wall-clock dates, as Timestamp(value).date() does per row.
        index = pd.DatetimeIndex(data.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        day = pd.Timestamp(required_as_of_date)
        return bool(((index >= day) & (index < day + pd.Timedelta(days=1))).any())

    def get_cached_only_fresh(
        self,
        symbol: str,
        period: str = "2y",
        *,
        required_as_of_date: date | None = None,
        market: str | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get cache-only price data when the cached row is still fresh enough.

        Returns None for stale same-day/intraday rows so callers can treat the
        symbol as a cache miss without triggering Yahoo fetches. Freshness uses
        the symbol's own market calendar.
        """
        cached_data, last_date = self._get_from_database(symbol, period)
        if cached_data is None or cached_data.empty:
            logger.debug(f"Fresh cache-only MISS for {symbol}")
            return None

        if not self._contains_required_as_of_date(
            cached_data,
            required_as_of_date,
        ):
            logger.debug(
                "Fresh cache-only TARGET_DATE_MISS for %s (required: %s)",
                symbol,
                required_as_of_date,
            )
            return None

        calendar_market = self._calendar_markets([symbol], market=market)[symbol]
        if required_as_of_date is None and not self._is_data_fresh(last_date, market=calendar_market):
            logger.debug(f"Fresh cache-only STALE for {symbol} (last: {last_date})")
            return None

        if self._is_intraday_data_stale(symbol, market=market, calendar_market=calendar_market):
            logger.debug(f"Fresh cache-only INTRADAY_STALE for {symbol}")
            return None

        logger.debug(f"Fresh cache-only HIT for {symbol} (last: {last_date})")
        return cached_data

    def get_many_cached_only(
        self,
        symbols: List[str],
        period: str = "2y",
        *,
        minimum_rows: int = 50,
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Get price data for multiple symbols from cache ONLY.

        Efficient bulk operation that doesn't trigger Yahoo API calls.

        Args:
            symbols: List of stock symbols
            period: Time period ('1y', '2y', '5y')
            minimum_rows: Fewest rows a symbol needs to be returned

        Returns:
            Dict mapping symbol to DataFrame (or None if not cached)
        """
        results = self._get_many_from_database(symbols, period, minimum_rows=minimum_rows)
        return {symbol: data for symbol, (data, _) in results.items()}

    def get_volume_before(
        self,
        before: Mapping[str, date],
        period: str = "5y",
    ) -> Dict[str, pd.Series]:
        """Volume of each symbol's stored bars from the start of ``period`` up to its ``before`` date.

        Lets a 2y scan frame see a longer volume history without loading the
        older OHLCV. It returns the bars a ``period`` read keeps. Symbols with
        no such bars are left out; database errors raise.

        Each database read is kept in Redis (``price:{symbol}:prior_volume``)
        for later bounds up to ``_PRIOR_VOLUME_READ_SLACK`` past it, tagged
        with the symbol's version read before it. Writes to a symbol's rows
        change the version (``retire_prior_volume``), so a read-through that
        lands after a write, even after a cache restart, is never served.
        """
        start_date = datetime.now().date() - timedelta(days=_period_days(period))
        bounds = {symbol: bound for symbol, bound in before.items() if bound > start_date}
        if not bounds:
            return {}
        volumes: Dict[str, pd.Series] = {}
        versions = self._read_cached_volume(bounds, start_date, volumes)
        misses = [symbol for symbol in bounds if symbol not in volumes]
        if misses:
            read_before = max(bounds[symbol] for symbol in misses) + _PRIOR_VOLUME_READ_SLACK
            rows = self._read_volume_rows(misses, start_date, read_before)
            if versions is not _UNOBSERVED:
                self._cache_volume_rows(misses, rows, start_date, read_before, versions)
            for symbol in misses:
                series = _volume_series(rows.get(symbol, []), bounds[symbol])
                if series is not None:
                    volumes[symbol] = series
        return {symbol: series for symbol, series in volumes.items() if len(series)}

    def _read_cached_volume(
        self, bounds: Mapping[str, date], start_date: date, volumes: Dict[str, pd.Series]
    ) -> Any:
        """Fill ``volumes`` with the symbols Redis covers at their current version; return
        the version read for every other symbol, or ``_UNOBSERVED`` when either Redis is
        off or a read failed."""
        coordination = self._coordination_redis() if self._redis_client else None
        if coordination is None:
            return _UNOBSERVED
        symbols = list(bounds)
        versions: list = []
        raws: list = []
        try:
            for chunk in self._pipeline_chunks(symbols):
                versions.extend(
                    coordination.mget([self._prior_volume_version_key(symbol) for symbol in chunk])
                )
                pipeline = self._redis_client.pipeline(transaction=False)
                for symbol in chunk:
                    pipeline.get(self._redis_prior_volume_key(symbol))
                raws.extend(pipeline.execute())
        except Exception as exc:
            logger.warning("Could not read cached prior volume for %d symbols: %s", len(symbols), exc)
            return _UNOBSERVED
        missed = {}
        for symbol, version, raw in zip(symbols, versions, raws):
            version = (version or b"").decode()
            series = _cached_volume_series(raw, start_date, bounds[symbol], version)
            if series is None:
                missed[symbol] = version
            else:
                volumes[symbol] = series
        return missed

    def _read_volume_rows(
        self, symbols: list[str], start_date: date, before: date
    ) -> Dict[str, list]:
        """Each symbol's ``(date, volume)`` rows from ``start_date`` up to ``before``, oldest first."""
        from sqlalchemy import func

        # normalize_price_frame drops a bar whose open, high, low or close is
        # NULL, NaN or infinite; abs() < inf is false for exactly those, so the
        # same bars are dropped here and only Volume leaves the database.
        finite_ohlc = [
            func.abs(getattr(StockPrice, column)) < float("inf")
            for column in ("open", "high", "low", "close")
        ]
        chunk_size = max(1, int(getattr(settings, "price_cache_db_chunk_size", 250) or 250))
        rows_by_symbol: Dict[str, list] = {}
        db = self._session_factory()
        try:
            for start in range(0, len(symbols), chunk_size):
                rows = db.query(StockPrice.symbol, StockPrice.date, StockPrice.volume).filter(
                    StockPrice.symbol.in_(symbols[start:start + chunk_size]),
                    StockPrice.date >= start_date,
                    StockPrice.date < before,
                    *finite_ohlc,
                ).order_by(StockPrice.symbol, StockPrice.date.asc()).all()
                for symbol, bars in itertools.groupby(rows, key=lambda row: row[0]):
                    rows_by_symbol[symbol] = [(bar[1], bar[2]) for bar in bars]
        finally:
            db.close()
        return rows_by_symbol

    def _cache_volume_rows(
        self,
        symbols: list[str],
        rows: Mapping[str, list],
        start_date: date,
        before: date,
        versions: Mapping[str, str],
    ) -> None:
        """Write back the rows just read, each tagged with the version read before them.

        Caching is best effort: the read already succeeded, so a symbol that
        cannot be encoded or a failed write is logged and skipped.
        """
        entries: list[tuple[str, bytes]] = []
        for symbol in symbols:
            try:
                entry = _encode_volume_rows(rows.get(symbol, []), start_date, before, versions[symbol])
            except (TypeError, ValueError, OverflowError) as exc:
                logger.warning("Not caching prior volume for %s: %s", symbol, exc)
                continue
            if entry is not None:
                entries.append((self._redis_prior_volume_key(symbol), entry))
        ttl = self._cache_policy.ttl_seconds("price")
        for chunk in self._pipeline_chunks(entries):
            try:
                pipeline = self._redis_client.pipeline(transaction=False)
                for key, entry in chunk:
                    pipeline.setex(key, ttl, entry)
                pipeline.execute()
            except Exception as exc:
                logger.warning("Could not cache prior volume for %d symbols: %s", len(chunk), exc)

    def retire_prior_volume(self, symbols: Iterable[str]) -> None:
        """Give the symbols a new prior-volume version once their rows change.

        Call it after the commit, with or without a cache client: the version
        describes the rows, and an entry tagged with an older one is a miss
        however late its write-back lands. Each symbol's canonical spelling
        (stripped, upper case) is retired too, so a caller naming ``" aapl "``
        still retires the ``AAPL`` entry scans read.

        Symbols whose new version cannot be published have their cached
        entries deleted instead, so the old entry cannot outlive the outage.
        A read-through already past its database read can still write its
        rows back under the old version after that delete; closing that needs
        a durable record of the missed retirement.
        """
        spellings = list(dict.fromkeys(
            spelling
            for symbol in symbols
            for spelling in (symbol, str(symbol).strip().upper())
        ))
        if not spellings:
            return
        client = self._coordination_redis()
        unpublished = list(spellings) if client is None else []
        if client is not None:
            version = uuid.uuid4().hex  # never repeats, even if a version key is lost
            for chunk in self._pipeline_chunks(spellings):
                try:
                    pipeline = client.pipeline(transaction=False)
                    for spelling in chunk:
                        pipeline.set(self._prior_volume_version_key(spelling), version)
                    pipeline.execute()
                except Exception as exc:
                    logger.error(
                        "Could not publish a prior-volume version for %d symbols: %s",
                        len(chunk),
                        exc,
                        exc_info=True,
                    )
                    unpublished.extend(chunk)
        if not unpublished or not self._redis_client:
            return
        for chunk in self._pipeline_chunks(unpublished):
            try:
                self._redis_client.delete(*(self._redis_prior_volume_key(s) for s in chunk))
            except Exception as exc:
                logger.error(
                    "Could not delete cached prior volume for %d symbols: %s",
                    len(chunk),
                    exc,
                    exc_info=True,
                )

    def get_many_cached_only_fresh(
        self,
        symbols: List[str],
        period: str = "2y",
        *,
        required_as_of_date: date | None = None,
        minimum_rows: int = 50,
        since: date | None = None,
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Get fresh-enough cached price data for multiple symbols without Yahoo fetches.

        Symbols with stale or missing cached rows return None so callers can
        distinguish safe cached-only reads from symbols that still lack current
        technical input data. ``minimum_rows`` lets formula-specific consumers
        admit shorter but structurally valid histories. ``since`` replaces the
        period's first date.

        A warm Redis frame that matches what the database would return (see
        ``_recent_frame_since``) and is fresh by date is served without a
        database read; everything else reads the database. Either way the
        frame must hold ``required_as_of_date`` and pass the market-calendar
        and fetch-metadata (intraday) freshness checks.
        """
        start_date = since or datetime.now().date() - timedelta(days=_period_days(period))
        minimum_rows = max(1, int(minimum_rows))
        calendar_markets = self._calendar_markets(list(symbols))
        redis_frames, redis_meta = self._recent_frames_and_metadata(
            symbols, calendar_markets, start_date=start_date, minimum_rows=minimum_rows
        )

        def fresh_by_date(symbol: str, data: Optional[pd.DataFrame], last_date: Optional[date]) -> bool:
            return (
                data is not None
                and not data.empty
                and (
                    required_as_of_date is not None
                    or self._is_data_fresh(last_date, market=calendar_markets[symbol])
                )
                and self._contains_required_as_of_date(data, required_as_of_date)
            )

        served = {
            symbol: frame
            for symbol, (frame, last_date) in redis_frames.items()
            if fresh_by_date(symbol, frame, last_date)
        }
        # A Redis frame and its metadata come from one pipeline snapshot.
        meta_by_symbol = {symbol: redis_meta.get(symbol) for symbol in served}
        database = self._get_many_from_database(
            [symbol for symbol in symbols if symbol not in served],
            period,
            since=since,
            minimum_rows=minimum_rows,
        )
        from_database = {
            symbol: calendar_markets[symbol]
            for symbol, (frame, last_date) in database.items()
            if fresh_by_date(symbol, frame, last_date)
        }
        served.update((symbol, database[symbol][0]) for symbol in from_database)
        # Writers commit rows before they mark them, so a database row's
        # metadata is read after the row.
        meta_by_symbol.update(
            self._fetch_metadata_many(list(from_database), market_by_symbol=from_database)
        )
        meta_by_symbol.update(
            self._partial_bar_markers(s for s in served if not meta_by_symbol.get(s))
        )
        return {
            symbol: (
                served[symbol]
                if symbol in served
                and not self._is_fetch_metadata_stale(
                    meta_by_symbol.get(symbol), market=calendar_markets[symbol]
                )
                else None
            )
            for symbol in symbols
        }

    def _recent_frames_and_metadata(
        self,
        symbols: list[str],
        calendar_markets: Mapping[str, str | None],
        *,
        start_date: date,
        minimum_rows: int,
    ) -> tuple[
        Dict[str, tuple[pd.DataFrame, date]],
        Dict[str, Optional[Dict]],
    ]:
        """Read each symbol's recent frame and fetch metadata in one pipeline per chunk.

        Frames come back cut to start at ``start_date`` (``_recent_frame_since``).
        A window longer than Redis keeps reads nothing. A Redis error reads as no
        frame and no metadata, as a failed metadata read always did.
        """
        window_days = (datetime.now().date() - start_date).days
        if not self._redis_client or not symbols or window_days > self.RECENT_DAYS:
            return {}, {}
        client = get_bulk_redis_client() or self._redis_client
        frames: Dict[str, tuple[pd.DataFrame, date]] = {}
        meta_by_symbol: Dict[str, Optional[Dict]] = {}
        for chunk in self._pipeline_chunks(symbols):
            key_counts: list[int] = []
            try:
                pipeline = client.pipeline()
                for symbol in chunk:
                    keys = (
                        self._redis_recent_key(symbol),
                        self._redis_fetch_meta_key(symbol),
                        *self._legacy_fetch_meta_keys(symbol, calendar_markets.get(symbol)),
                    )
                    key_counts.append(len(keys))
                    for key in keys:
                        pipeline.get(key)
                raw_results = pipeline.execute(raise_on_error=False)
            except Exception as exc:
                logger.error("Error batch-reading recent frames: %s", exc, exc_info=True)
                continue
            offset = 0
            for symbol, count in zip(chunk, key_counts):
                sym_raws = raw_results[offset:offset + count]
                offset += count
                meta = self._fetch_metadata_from_raws(sym_raws[1:])
                meta_by_symbol[symbol] = meta
                if not self._frame_matches_metadata(sym_raws[0], meta):
                    continue
                frame = self._recent_frame_since(
                    sym_raws[0], start_date, window_days=window_days, minimum_rows=minimum_rows
                )
                if frame is not None:
                    frames[symbol] = (frame, frame.index[-1].date())
        return frames, meta_by_symbol

    @staticmethod
    def _frame_matches_metadata(raw_frame: Any, meta: Optional[Dict[str, Any]]) -> bool:
        """True unless ``meta`` binds a frame digest that ``raw_frame`` does not match."""
        expected_sha1 = meta.get("frame_sha1") if isinstance(meta, dict) else None
        if not expected_sha1 or not raw_frame or isinstance(raw_frame, Exception):
            return True
        return _redis_value_digest(raw_frame) == expected_sha1

    def _snapshot_recent_and_meta(
        self, symbol: str, *, calendar_market: str | None
    ) -> tuple[Any, Any, Optional[Dict[str, Any]]]:
        """Observe ``(recent_raw, meta_raw, parsed_meta)`` before a DB read."""
        if not self._redis_client:
            return _UNOBSERVED, _UNOBSERVED, None
        keys = (
            self._redis_recent_key(symbol),
            self._redis_fetch_meta_key(symbol),
            *self._legacy_fetch_meta_keys(symbol, calendar_market),
        )
        try:
            if hasattr(self._redis_client, "pipeline"):
                pipeline = self._redis_client.pipeline()
                if hasattr(pipeline, "get"):
                    for key in keys:
                        pipeline.get(key)
                    try:
                        raws = pipeline.execute(raise_on_error=False)
                    except TypeError:
                        raws = pipeline.execute()
                elif hasattr(self._redis_client, "get"):
                    raws = [self._redis_client.get(key) for key in keys]
                else:
                    return _UNOBSERVED, _UNOBSERVED, None
            elif hasattr(self._redis_client, "get"):
                raws = [self._redis_client.get(key) for key in keys]
            else:
                return _UNOBSERVED, _UNOBSERVED, None
        except Exception as exc:
            logger.debug("Could not snapshot Redis keys for %s before DB read: %s", symbol, exc)
            return _UNOBSERVED, _UNOBSERVED, None
        if not raws or isinstance(raws[0], Exception) or (len(raws) > 1 and isinstance(raws[1], Exception)):
            meta = self._fetch_metadata_from_raws(raws[1:]) if len(raws) > 1 else None
            return _UNOBSERVED, _UNOBSERVED, meta
        return raws[0], (raws[1] if len(raws) > 1 else None), self._fetch_metadata_from_raws(raws[1:])

    @staticmethod
    def _recent_frame_since(
        raw: Any,
        start_date: date,
        *,
        window_days: int,
        minimum_rows: int,
    ) -> Optional[pd.DataFrame]:
        """A Redis frame cut at ``start_date``, when it holds what the database would.

        The frame must be a full history (``_REDIS_FRAME_MIN_ROWS``, as
        ``get_many`` requires) in date order, cut from a window reaching back
        to ``start_date``, with every database column. The database stores
        Close for a missing Adj Close and an integer Volume (0 when missing),
        so a frame without finite Adj Close and finite whole Volume is left to
        the database.
        """
        if not raw or isinstance(raw, Exception):
            return None
        try:
            frame = normalize_price_frame(decode_frame(raw))
        except ValueError:  # a malformed payload is a miss
            return None
        if (
            frame is None
            or len(frame) < _REDIS_FRAME_MIN_ROWS
            or not frame.index.is_monotonic_increasing
            or not set(STOCK_PRICE_FRAME_COLUMNS) <= set(frame.columns)
            or frame.attrs.get(_COVERAGE_ATTR, DEFAULT_PERIOD_DAYS) < window_days
        ):
            return None
        adjusted_close = _float_values(frame["Adj Close"])
        volume = _float_values(frame["Volume"])
        if not (
            np.isfinite(adjusted_close).all()
            and np.isfinite(volume).all()
            and (volume == np.trunc(volume)).all()
        ):
            return None
        start = frame.index.searchsorted(
            pd.Timestamp(start_date, tz=getattr(frame.index, "tz", None))
        )
        if start:
            frame = frame.iloc[start:].copy()
            # The cut frame covers only this window, whatever the full one claimed.
            frame.attrs = {
                **frame.attrs,
                _COVERAGE_ATTR: min(
                    frame.attrs.get(_COVERAGE_ATTR, DEFAULT_PERIOD_DAYS), window_days
                ),
            }
        return frame if len(frame) >= minimum_rows else None

    def _fetch_metadata_from_raws(self, raws: list) -> Optional[Dict]:
        """The canonical metadata, else the latest of the legacy (pre-cutover) keys."""
        canonical = self._parse_fetch_metadata(raws[0]) if raws else None
        if canonical is not None:
            return canonical
        return latest_fetch_metadata([
            parsed
            for raw in raws[1:]
            if isinstance((parsed := self._parse_fetch_metadata(raw)), dict)
        ])

    def _fetch_metadata_many(
        self,
        symbols: list[str],
        *,
        market_by_symbol: Mapping[str, str | None] | None = None,
    ) -> Dict[str, Optional[Dict]]:
        """Fetch metadata per symbol in chunked pipelines; a Redis error reads as no metadata."""
        if not self._redis_client or not symbols:
            return {}
        # Full-universe reads use the long-timeout bulk client in bounded chunks,
        # like get_many; a failing chunk loses only its own symbols' metadata.
        # Canonical and pre-cutover 4-part keys are read in the same pipeline
        # so cutover fallback adds zero extra round trips or direct GET calls.
        client = get_bulk_redis_client() or self._redis_client
        meta_by_symbol: Dict[str, Optional[Dict]] = {}
        for chunk in self._pipeline_chunks(symbols):
            key_counts: list[int] = []
            try:
                pipeline = client.pipeline()
                for symbol in chunk:
                    market = market_by_symbol.get(symbol) if market_by_symbol is not None else None
                    keys = (
                        self._redis_fetch_meta_key(symbol),
                        *self._legacy_fetch_meta_keys(symbol, market),
                    )
                    key_counts.append(len(keys))
                    for key in keys:
                        pipeline.get(key)
                # Per-command errors (e.g. WRONGTYPE on one corrupted key) come back
                # in place, so only that key reads as missing.
                raw_results = pipeline.execute(raise_on_error=False)
            except Exception as exc:
                logger.error("Error batch-reading fetch metadata: %s", exc, exc_info=True)
                continue
            offset = 0
            for symbol, count in zip(chunk, key_counts):
                meta_by_symbol[symbol] = self._fetch_metadata_from_raws(
                    raw_results[offset:offset + count]
                )
                offset += count
        return meta_by_symbol

    @staticmethod
    def _pipeline_chunks(items: list) -> Iterable[list]:
        size = max(1, int(getattr(settings, "redis_pipeline_chunk_size", 500) or 500))
        return (items[start:start + size] for start in range(0, len(items), size))

    def _get_from_database(self, symbol: str, period: str) -> tuple[Optional[pd.DataFrame], Optional[date]]:
        """
        Get cached price data from database.

        Returns:
            Tuple of (DataFrame, last_date) or (None, None)
        """
        db = self._session_factory()

        try:
            # Calculate date range
            end_date = datetime.now().date()

            start_date = end_date - timedelta(days=_period_days(period))

            # Column select: several times cheaper than loading ORM entities (#418).
            prices = db.query(
                *(getattr(StockPrice, column) for column in STOCK_PRICE_ROW_COLUMNS[1:])
            ).filter(
                StockPrice.symbol == symbol,
                StockPrice.date >= start_date,
                StockPrice.date <= end_date
            ).order_by(StockPrice.date.asc()).all()

            if not prices or len(prices) < 50:  # Need substantial data
                logger.debug(f"Insufficient cached data for {symbol} ({len(prices) if prices else 0} rows)")
                return None, None

            df = normalize_price_frame(stock_price_frame(prices, include_adj_close=True), min_rows=50)
            if df is None:
                logger.debug(f"Insufficient finite cached data for {symbol}")
                return None, None

            # Get last date
            last_date = df.index[-1].date()

            logger.debug(f"Retrieved {symbol} from database ({len(df)} rows, last: {last_date})")
            return df, last_date

        except Exception as e:
            logger.error(f"Error reading {symbol} from database: {e}", exc_info=True)
            return None, None

        finally:
            db.close()

    def _get_many_from_database(
        self,
        symbols: list[str],
        period: str,
        *,
        since: date | None = None,
        minimum_rows: int = 50,
        raise_on_error: bool = False,
    ) -> Dict[str, tuple[Optional[pd.DataFrame], Optional[date]]]:
        """
        Bulk fetch from database for multiple symbols.

        More efficient than calling _get_from_database() repeatedly
        because it uses a single DB session for all queries.

        Args:
            symbols: List of stock symbols to fetch
            period: Time period ("1y", "2y", "5y", "max")
            since: First date to read, in place of the period's window
            minimum_rows: Fewest structurally valid rows required per symbol
            raise_on_error: Raise a query failure instead of reporting every
                symbol as missing (read paths fall back; write paths must not
                mistake an outage for an empty history)

        Returns:
            Dict mapping symbol to (DataFrame, last_date) or (None, None)
        """
        if not symbols:
            return {}

        minimum_rows = max(1, int(minimum_rows))

        db = self._session_factory()
        results = {}

        try:
            end_date = datetime.now().date()
            start_date = since or end_date - timedelta(days=_period_days(period))

            chunk_size = max(1, int(getattr(settings, "price_cache_db_chunk_size", 250) or 250))
            total_chunks = (len(symbols) + chunk_size - 1) // chunk_size

            # Query symbols in bounded chunks. A full US cache-only group ranking
            # can touch thousands of symbols and millions of price rows; loading
            # that as ORM entities in one query can spike worker RSS enough for
            # the container OOM killer to terminate the Celery child.
            from sqlalchemy import and_

            for chunk_idx in range(0, len(symbols), chunk_size):
                chunk_symbols = symbols[chunk_idx:chunk_idx + chunk_size]
                chunk_num = (chunk_idx // chunk_size) + 1
                rows = db.query(
                    *(getattr(StockPrice, column) for column in STOCK_PRICE_ROW_COLUMNS)
                ).filter(
                    and_(
                        StockPrice.symbol.in_(chunk_symbols),
                        StockPrice.date >= start_date,
                        StockPrice.date <= end_date
                    )
                ).order_by(StockPrice.symbol, StockPrice.date.asc()).all()

                # One frame per chunk, cut by symbol (#418); rows are ordered by symbol.
                frames = stock_price_frames_by_symbol(rows, include_adj_close=True)

                for symbol in chunk_symbols:
                    frame = frames.get(symbol)

                    if frame is None or len(frame) < minimum_rows:
                        results[symbol] = (None, None)
                        continue

                    df = normalize_price_frame(frame, min_rows=minimum_rows)
                    if df is None:
                        results[symbol] = (None, None)
                        continue

                    last_date = df.index[-1].date()
                    results[symbol] = (df, last_date)

                logger.debug(
                    "Bulk DB query chunk %d/%d: %d symbols, %d rows",
                    chunk_num,
                    total_chunks,
                    len(chunk_symbols),
                    len(rows),
                )

            logger.debug(f"Bulk DB query: {len([r for r in results.values() if r[0] is not None])} hits, "
                        f"{len([r for r in results.values() if r[0] is None])} misses")

            return results

        except Exception as e:
            if raise_on_error:
                raise
            logger.error(f"Error in bulk database query: {e}", exc_info=True)
            return {symbol: (None, None) for symbol in symbols}

        finally:
            db.close()

    def _fetch_full_and_cache(
        self,
        symbol: str,
        period: str,
        market: str | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch full historical data from the market provider and cache it.
        """
        try:
            raw = self._fetch_direct_historical_data(symbol, period=period)

            data = normalize_price_frame(raw)
            if data is None:
                logger.warning("Failed to fetch finite price data for %s", symbol)
                return None

            logger.info(f"Fetched {symbol}: {len(data)} rows")

            # Persist first: fetch metadata must only vouch for committed rows.
            if self._store_in_database(symbol, data) and not self._unreplaced_rejected_rows(
                {symbol: raw}, {symbol: data}
            ):
                self._record_partial_bars([symbol], market=market)
                self._store_recent_in_redis(symbol, data, market=market, period=period)

            return data

        except Exception as exc:
            error = CacheRefreshError(
                f"Full cache refresh failed for {symbol}: {exc}",
                error_code="price_cache_full_refresh_failed",
            )
            logger.error(
                "%s",
                error,
                extra={
                    "event": "cache_refresh_failed",
                    "path": "price_cache_service._fetch_full_and_cache",
                    "pipeline": None,
                    "run_id": None,
                    "symbol": symbol,
                    "error_code": error.error_code,
                },
                exc_info=exc,
            )
            return None

    @staticmethod
    def _is_kr_price_symbol(symbol: str) -> bool:
        normalized = str(symbol or "").strip().upper()
        return normalized.endswith(".KS") or normalized.endswith(".KQ")

    @staticmethod
    def _is_cn_price_symbol(symbol: str) -> bool:
        normalized = str(symbol or "").strip().upper()
        return normalized.endswith(".SS") or normalized.endswith(".SZ") or normalized.endswith(".BJ")

    def _fetch_kr_historical_data(self, symbol: str, *, period: str) -> Optional[pd.DataFrame]:
        try:
            from .kr_market_data_service import KrxPriceService
            from .security_master_service import security_master_resolver

            identity = security_master_resolver.resolve_identity(symbol=symbol, market="KR")
            local_code = str(identity.local_code or "").strip()
            if not is_kr_local_code(local_code):
                return None
            return KrxPriceService().daily_ohlcv_dataframe(local_code, period=period)
        except Exception as exc:  # pragma: no cover - provider/network variability
            logger.warning("KRX historical fetch failed for %s: %s", symbol, exc)
            return None

    def _fetch_cn_historical_data(self, symbol: str, *, period: str) -> Optional[pd.DataFrame]:
        try:
            from .cn_market_data_service import CnMarketDataService
            from .security_master_service import security_master_resolver

            identity = security_master_resolver.resolve_identity(symbol=symbol, market="CN")
            provider_symbol = cn_price_symbol_for_native_provider(
                symbol,
                local_code=identity.local_code,
                canonical_symbol=identity.canonical_symbol,
            )
            if provider_symbol is None:
                return None
            return CnMarketDataService().daily_ohlcv_dataframe(
                provider_symbol,
                period=period,
            )
        except Exception as exc:  # pragma: no cover - provider/network variability
            logger.warning("CN historical fetch failed for %s: %s", symbol, exc)
            return None

    def _fetch_direct_historical_data(self, symbol: str, *, period: str) -> Optional[pd.DataFrame]:
        if self._is_kr_price_symbol(symbol):
            krx_data = self._fetch_kr_historical_data(symbol, period=period)
            if krx_data is not None and not krx_data.empty:
                return krx_data
        if self._is_cn_price_symbol(symbol):
            cn_data = self._fetch_cn_historical_data(symbol, period=period)
            if cn_data is not None and not cn_data.empty:
                return cn_data
            if str(symbol or "").strip().upper().endswith(".BJ"):
                return None

        from .yfinance_service import YFinanceService

        yfinance_service = YFinanceService()
        # IMPORTANT: use_cache=False to avoid circular dependency
        return yfinance_service.get_historical_data(symbol, period=period, use_cache=False)

    def _fetch_incremental_and_merge(
        self,
        symbol: str,
        period: str,
        cached_data: pd.DataFrame,
        last_cached_date: date,
        force_same_day_refresh: bool = False,
        market: str | None = None,
    ) -> Optional[pd.DataFrame]:
        """
        Fetch only new data since last_cached_date and merge with cached data.

        This is the key optimization - instead of fetching 2 years of data,
        we only fetch the missing days!
        """
        try:
            cached_data = normalize_price_frame(cached_data)
            if cached_data is None:
                return self._fetch_full_and_cache(symbol, period, market=market)

            # Calculate how many days we're missing
            today = datetime.now().date()
            days_missing = (today - last_cached_date).days

            if days_missing <= 0 and not force_same_day_refresh:
                logger.info(f"{symbol} cache is current (last: {last_cached_date})")
                return cached_data

            if force_same_day_refresh and days_missing <= 0:
                logger.info(
                    "%s has a same-day intraday bar that needs after-close refresh - fetching overlap update",
                    symbol,
                )
            else:
                logger.info(f"{symbol} is {days_missing} days old - fetching incremental update")

            # Fetch only recent data (last 7 days to ensure overlap)
            raw_new_data = self._fetch_direct_historical_data(symbol, period="7d")

            new_data = normalize_price_frame(raw_new_data)
            if new_data is None:
                logger.warning(f"Failed to fetch finite incremental data for {symbol}")
                return cached_data  # Return stale cache as fallback

            # Filter new_data to only dates after last_cached_date
            # Ensure timezone compatibility for comparison
            last_cached_ts = pd.Timestamp(last_cached_date)
            if new_data.index.tz is not None and last_cached_ts.tz is None:
                last_cached_ts = last_cached_ts.tz_localize(new_data.index.tz)
            if force_same_day_refresh:
                new_data_filtered = new_data[new_data.index >= last_cached_ts]
            else:
                new_data_filtered = new_data[new_data.index > last_cached_ts]

            new_data_filtered = normalize_price_frame(new_data_filtered)
            if new_data_filtered is None:
                logger.info(f"No finite new data available for {symbol}")
                return cached_data

            logger.info(f"Fetched {len(new_data_filtered)} new rows for {symbol}")

            # Convert cached_data index to pd.Timestamp to match new_data
            # (cached_data from DB has datetime.date index, new_data has pd.Timestamp)
            if not isinstance(cached_data.index, pd.DatetimeIndex):
                cached_data.index = pd.to_datetime(cached_data.index)

            # Ensure both are timezone-naive for consistent merging
            # Remove timezone info from both DataFrames to avoid comparison errors
            if cached_data.index.tz is not None:
                cached_data.index = cached_data.index.tz_localize(None)
            if new_data_filtered.index.tz is not None:
                new_data_filtered.index = new_data_filtered.index.tz_localize(None)

            # Merge: concatenate and remove duplicates
            merged_data = pd.concat([cached_data, new_data_filtered])
            merged_data = merged_data[~merged_data.index.duplicated(keep='last')]
            merged_data = merged_data.sort_index()

            # Trim to requested period
            cutoff_date = today - timedelta(days=_period_days(period))

            merged_data = merged_data[merged_data.index >= pd.Timestamp(cutoff_date)]
            merged_data = normalize_price_frame(merged_data)
            if merged_data is None:
                logger.warning("Merged %s data produced no finite close rows", symbol)
                return None

            logger.info(f"Merged data for {symbol}: {len(merged_data)} total rows")

            # Persist only new/updated rows first; fetch metadata must only
            # vouch for committed rows, so Redis is updated after the DB.
            # The merged history is the database window for ``period`` plus the top-up.
            if self._store_in_database(symbol, new_data_filtered) and not self._unreplaced_rejected_rows(
                {symbol: raw_new_data}, {symbol: new_data}
            ):
                self._record_partial_bars([symbol], market=market)
                # `cached_data` came from DB without a pre/post bundle revision check,
                # so do not certify a bundle revision on the merged frame.
                self._store_recent_in_redis(
                    symbol,
                    merged_data,
                    market=market,
                    period=period,
                    from_database=True,
                    bundle_revision=None,
                )

            return merged_data

        except Exception as exc:
            error = CacheRefreshError(
                f"Incremental cache refresh failed for {symbol}: {exc}",
                error_code="price_cache_incremental_refresh_failed",
            )
            logger.error(
                "%s",
                error,
                extra={
                    "event": "cache_refresh_failed",
                    "path": "price_cache_service._fetch_incremental_and_merge",
                    "pipeline": None,
                    "run_id": None,
                    "symbol": symbol,
                    "error_code": error.error_code,
                },
                exc_info=exc,
            )
            return cached_data  # Return stale cache as fallback

    _LUA_WARM_RECENT_IF_UNCHANGED = """
    local cur_recent = redis.call('GET', KEYS[1])
    local cur_meta = redis.call('GET', KEYS[2])
    local exp_recent = ARGV[1]
    local exp_meta = ARGV[2]
    local recent_ok = (exp_recent == '' and cur_recent == false) or (exp_recent ~= '' and cur_recent ~= false and redis.sha1hex(cur_recent) == exp_recent)
    local meta_ok = (exp_meta == '' and cur_meta == false) or (exp_meta ~= '' and cur_meta ~= false and redis.sha1hex(cur_meta) == exp_meta)
    if recent_ok and meta_ok then
        redis.call('SETEX', KEYS[1], tonumber(ARGV[3]), ARGV[4])
        return 1
    end
    return 0
    """

    @classmethod
    def _meta_binds_frame(cls, raw_meta: Any) -> bool:
        """True when ``raw_meta`` already binds a specific frame via ``frame_sha1``."""
        parsed = cls._parse_fetch_metadata(raw_meta)
        return bool(parsed and parsed.get("frame_sha1"))

    def _store_recent_in_redis(
        self,
        symbol: str,
        data: pd.DataFrame,
        market: str | None = None,
        *,
        stamp_fetch_metadata: bool = True,
        period: str | None = None,
        from_database: bool = False,
        fetch_time: datetime | None = None,
        bundle_revision: Any = _UNSET,
        expected_recent_raw: Any = _UNSET,
        expected_meta_raw: Any = _UNSET,
    ) -> bool:
        """
        Store the last ``RECENT_DAYS`` of ``data`` in Redis for fast access.

        That covers every 2y scan read; longer reads fall back to the database.

        ``period`` is the window ``data`` was read or fetched with, when known,
        and ``from_database`` says its history is a database read of that window;
        ``get_many`` only serves the frame to requests it covers (see
        ``_mark_coverage``).

        Also stores fetch metadata for intraday staleness detection, unless the
        frame is a warm copy of DB rows (``stamp_fetch_metadata=False``): that is
        not a provider fetch, so it must not vouch for the DB row later. When
        ``expected_recent_raw`` / ``expected_meta_raw`` are supplied (pre-DB
        snapshot), the warm write is skipped unless both keys are still unchanged.
        """
        if not self._redis_client:
            return False

        try:
            if not stamp_fetch_metadata and (
                expected_recent_raw is _UNOBSERVED or expected_meta_raw is _UNOBSERVED
            ):
                return False
            data = normalize_price_frame(data)
            if data is None:
                return False
            if bundle_revision is not _UNSET:
                resolved_revision = bundle_revision
            elif stamp_fetch_metadata:
                calendar_market = self._calendar_markets([symbol], market=market)[symbol]
                resolved_revision = self._current_bundle_revisions([calendar_market]).get(
                    calendar_market
                )
            else:
                resolved_revision = None
            recent_data = self._recent_window(
                data,
                period,
                from_database=from_database,
                bundle_revision=resolved_revision,
            )
            if recent_data is None:
                return False

            ttl = self._cache_policy.ttl_seconds("price")
            encoded = encode_frame(recent_data)
            recent_key = self._redis_recent_key(symbol)

            if not stamp_fetch_metadata and expected_recent_raw is not _UNSET:
                if expected_meta_raw is not _UNSET and self._meta_binds_frame(expected_meta_raw):
                    return False
                meta_key = self._redis_fetch_meta_key(symbol)
                exp_recent = _raw_digest_or_nil(expected_recent_raw)
                exp_meta = _raw_digest_or_nil(
                    None if expected_meta_raw is _UNSET else expected_meta_raw
                )
                if hasattr(self._redis_client, "register_script"):
                    script = self._redis_client.register_script(self._LUA_WARM_RECENT_IF_UNCHANGED)
                    ok = int(
                        script(
                            keys=[recent_key, meta_key],
                            args=[exp_recent, exp_meta, ttl, encoded],
                        )
                        or 0
                    )
                    if not ok:
                        return False
                elif hasattr(self._redis_client, "get"):
                    cur_recent = _raw_digest_or_nil(self._redis_client.get(recent_key))
                    cur_meta = _raw_digest_or_nil(self._redis_client.get(meta_key))
                    if cur_recent != exp_recent or cur_meta != exp_meta:
                        return False
                    self._redis_client.setex(recent_key, ttl, encoded)
                else:
                    return False
                logger.debug(f"Warmed {symbol} recent data in Redis ({len(recent_data)} rows)")
                return True

            self._redis_client.setex(recent_key, ttl, encoded)

            # Store fetch metadata for intraday staleness detection
            if stamp_fetch_metadata:
                self._store_fetch_metadata(
                    symbol,
                    market=market,
                    fetch_time=fetch_time,
                    bundle_revision=resolved_revision,
                    frame_sha1=_redis_value_digest(encoded),
                )

            logger.debug(f"Cached {symbol} recent data in Redis ({len(recent_data)} rows)")
            return True

        except Exception as e:
            logger.error(f"Error storing {symbol} in Redis: {e}", exc_info=True)
            return False

    @classmethod
    def _recent_cutoff_date(cls) -> date:
        """Normalized session-date cutoff shared by ``_recent_window`` and prefix checks."""
        return (datetime.now() - timedelta(days=cls.RECENT_DAYS)).date()

    @staticmethod
    def _mark_bundle_revision(
        frame: pd.DataFrame, bundle_revision: Optional[str]
    ) -> pd.DataFrame:
        """Bind observed bundle revision directly to ``frame.attrs`` (or strip any stale one)."""
        attrs = {k: v for k, v in frame.attrs.items() if k != _BUNDLE_REVISION_ATTR}
        if isinstance(bundle_revision, str) and bundle_revision:
            attrs[_BUNDLE_REVISION_ATTR] = bundle_revision
        frame.attrs = attrs
        return frame

    def _recent_window(
        self,
        data: pd.DataFrame,
        period: str | None,
        *,
        from_database: bool,
        bundle_revision: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """The last RECENT_DAYS of ``data``, stamped with coverage and bundle revision; None when empty."""
        cutoff = pd.Timestamp(
            self._recent_cutoff_date(), tz=getattr(data.index, "tz", None)
        )
        recent = self._mark_coverage(data[data.index >= cutoff], period, from_database=from_database)
        if recent.empty:
            return None
        return self._mark_bundle_revision(recent, bundle_revision)

    def _pipeline_frames(
        self,
        frames: Mapping[str, pd.DataFrame],
        *,
        period: str | None,
        from_database: bool,
        meta_json_by_symbol: Mapping[str, str] | None = None,
        meta_payload_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
        calendar_markets: Mapping[str, str] | None = None,
        bundle_revisions_by_symbol: Mapping[str, Optional[str]] | None = None,
        acknowledged: set[str] | None = None,
        uncertain: set[str] | None = None,
    ) -> int:
        """Cache normalized frames in one pipeline per chunk; returns symbols written.

        With ``meta_payload_by_symbol`` (preferred, binding ``frame_sha1`` to each
        encoded frame) or ``meta_json_by_symbol``, each symbol's fetch metadata
        goes in the same pipeline as its frame. Redis errors raise. When
        ``acknowledged`` / ``uncertain`` sets are supplied, callers know which
        chunks Redis already committed versus which chunk failed mid-execute.
        """
        ttl = self._cache_policy.ttl_seconds("price")
        written = 0
        for chunk in self._pipeline_chunks(list(frames)):
            pipeline = self._redis_client.pipeline()
            queued_symbols: list[str] = []
            for symbol in chunk:
                try:
                    recent = self._recent_window(
                        frames[symbol],
                        period,
                        from_database=from_database,
                        bundle_revision=(
                            bundle_revisions_by_symbol.get(symbol)
                            if bundle_revisions_by_symbol is not None
                            else None
                        ),
                    )
                    if recent is None:
                        continue
                    encoded = encode_frame(recent)
                    pipeline.setex(self._redis_recent_key(symbol), ttl, encoded)
                    meta_json: str | None = None
                    if meta_payload_by_symbol is not None:
                        meta_json = json.dumps(
                            {
                                **meta_payload_by_symbol[symbol],
                                "frame_sha1": _redis_value_digest(encoded),
                            }
                        )
                    elif meta_json_by_symbol is not None:
                        meta_json = meta_json_by_symbol[symbol]
                    if meta_json is not None:
                        pipeline.setex(self._redis_fetch_meta_key(symbol), ttl, meta_json)
                        legacy_keys = self._legacy_fetch_meta_keys(
                            symbol,
                            calendar_markets.get(symbol) if calendar_markets is not None else None,
                        )
                        if legacy_keys and hasattr(pipeline, "delete"):
                            pipeline.delete(*legacy_keys)
                    queued_symbols.append(symbol)
                except Exception as e:
                    logger.warning(f"Error preparing Redis pipeline for {symbol}: {e}")
            try:
                pipeline.execute()
            except Exception:
                if uncertain is not None:
                    uncertain.update(queued_symbols)
                raise
            written += len(queued_symbols)
            if acknowledged is not None:
                acknowledged.update(queued_symbols)
        return written

    def _warm_frames_if_unchanged(
        self,
        frames: Mapping[str, pd.DataFrame],
        *,
        period: str | None,
        expected_redis_state: Mapping[str, tuple[Any, Any]],
    ) -> int:
        """Warm Redis with DB hits only when neither ``recent`` nor ``fetch_meta`` changed."""
        if not self._redis_client or not frames:
            return 0
        ttl = self._cache_policy.ttl_seconds("price")
        script = (
            self._redis_client.register_script(self._LUA_WARM_RECENT_IF_UNCHANGED)
            if hasattr(self._redis_client, "register_script")
            else None
        )
        if script is None:
            unchanged: Dict[str, pd.DataFrame] = {}
            for symbol, frame in frames.items():
                if symbol not in expected_redis_state:
                    continue
                expected_recent, expected_meta = expected_redis_state[symbol]
                if (
                    expected_recent is _UNOBSERVED
                    or expected_meta is _UNOBSERVED
                    or self._meta_binds_frame(expected_meta)
                ):
                    continue
                if hasattr(self._redis_client, "get"):
                    recent_key = self._redis_recent_key(symbol)
                    meta_key = self._redis_fetch_meta_key(symbol)
                    if (
                        _raw_digest_or_nil(self._redis_client.get(recent_key))
                        != _raw_digest_or_nil(expected_recent)
                        or _raw_digest_or_nil(self._redis_client.get(meta_key))
                        != _raw_digest_or_nil(expected_meta)
                    ):
                        continue
                unchanged[symbol] = frame
            if not unchanged:
                return 0
            return self._pipeline_frames(unchanged, period=period, from_database=True)

        queued: list[tuple[list[str], list[Any]]] = []
        for symbol, frame in frames.items():
            if symbol not in expected_redis_state:
                continue
            expected_recent, expected_meta = expected_redis_state[symbol]
            if (
                expected_recent is _UNOBSERVED
                or expected_meta is _UNOBSERVED
                or self._meta_binds_frame(expected_meta)
            ):
                continue
            try:
                recent = self._recent_window(
                    frame,
                    period,
                    from_database=True,
                    bundle_revision=None,
                )
                if recent is None:
                    continue
                encoded = encode_frame(recent)
                queued.append((
                    [self._redis_recent_key(symbol), self._redis_fetch_meta_key(symbol)],
                    [
                        _raw_digest_or_nil(expected_recent),
                        _raw_digest_or_nil(expected_meta),
                        ttl,
                        encoded,
                    ],
                ))
            except Exception as exc:
                logger.warning("Error preparing conditional Redis warm for %s: %s", symbol, exc)
        if not queued:
            return 0
        written = 0
        client = get_bulk_redis_client() or self._redis_client
        for start in range(0, len(queued), _DELTA_CAS_CHUNK):
            chunk = queued[start:start + _DELTA_CAS_CHUNK]
            pipeline = client.pipeline(transaction=False)
            for keys, args in chunk:
                script(keys=keys, args=args, client=pipeline)
            results = pipeline.execute(raise_on_error=False)
            written += sum(
                1 for res in results if not isinstance(res, Exception) and int(res or 0)
            )
        return written

    def _current_bundle_revisions(
        self, markets: Iterable[str], *, raise_on_error: bool = False
    ) -> Dict[str, Optional[str]]:
        """Read each market's durable daily-price bundle ``source_revision`` from ``app_settings``."""
        normalized_markets = sorted(
            {str(market).strip().upper() for market in markets if market and str(market).strip()}
        )
        revisions: Dict[str, Optional[str]] = {market: None for market in normalized_markets}
        if not normalized_markets:
            return revisions
        key_to_market = {
            daily_price_sync_state_key(market): market for market in normalized_markets
        }
        db = None
        try:
            db = self._session_factory()
            if db is None:
                return revisions
            rows = (
                db.query(AppSetting.key, AppSetting.value)
                .filter(AppSetting.key.in_(list(key_to_market)))
                .all()
            )
            for key, raw_value in rows:
                market = key_to_market.get(key)
                if market is None or not raw_value:
                    continue
                try:
                    payload = json.loads(raw_value)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if isinstance(payload, dict):
                    rev = payload.get("source_revision")
                    if isinstance(rev, str) and rev:
                        revisions[market] = rev
            return revisions
        except Exception as exc:
            if raise_on_error and "no such table" not in str(exc).lower():
                raise
            logger.debug("Could not read bundle revisions from app_settings: %s", exc)
            return revisions
        finally:
            if db is not None and hasattr(db, "close"):
                db.close()

    def _fetch_metadata_payload(
        self,
        calendar_market: str,
        now_et: datetime,
        *,
        bundle_revision: str | None = None,
        frame_sha1: str | None = None,
    ) -> Dict[str, Any]:
        """Fetch metadata for a fetch at ``now_et``, judged by ``calendar_market``'s session.

        Readers derive staleness from ``fetch_timestamp``; the flags are kept for
        diagnostics and for readers still on the pre-calendar rule during rollout.
        """
        try:
            partial = self._freshness_policy.partial_session_day(now_et, calendar_market) is not None
        except Exception:
            warn_calendar_outage(
                logger, calendar_market, "Calendar unavailable for %s; judging the fetch by the fallback session rule"
            )
            partial = is_market_open(now_et) if calendar_market == "US" else True
        payload: Dict[str, Any] = {
            "fetch_timestamp": now_et.isoformat(),
            "market": calendar_market,
            "market_was_open": partial,
            "data_type": "intraday" if partial else "closing",
            "needs_refresh_after_close": partial,
        }
        if bundle_revision:
            payload["bundle_revision"] = bundle_revision
        if frame_sha1:
            payload["frame_sha1"] = frame_sha1
        return payload

    def _store_fetch_metadata(
        self,
        symbol: str,
        market: str | None = None,
        *,
        fetch_time: datetime | None = None,
        bundle_revision: Any = _UNSET,
        frame_sha1: str | None = None,
    ) -> None:
        """
        Store metadata about when data was fetched for staleness detection.

        Tracks:
        - fetch_timestamp: When data was fetched
        - market_was_open: Whether market was open at fetch time
        - data_type: 'intraday' if fetched during market hours, 'closing' otherwise
        - needs_refresh_after_close: True if this is intraday data
        - market: the market whose session the flags describe
        """
        if not self._redis_client:
            return

        try:
            calendar_market = self._calendar_markets([symbol], market=market)[symbol]
            resolved_revision = (
                bundle_revision
                if bundle_revision is not _UNSET
                else self._current_bundle_revisions([calendar_market]).get(calendar_market)
            )
            fetch_meta = self._fetch_metadata_payload(
                calendar_market,
                fetch_time or get_eastern_now(),
                bundle_revision=resolved_revision,
                frame_sha1=frame_sha1,
            )

            meta_key = self._redis_fetch_meta_key(symbol)
            self._redis_client.setex(
                meta_key,
                self._cache_policy.ttl_seconds("price"),
                json.dumps(fetch_meta)
            )
            legacy_keys = self._legacy_fetch_meta_keys(symbol, calendar_market)
            if legacy_keys and hasattr(self._redis_client, "delete"):
                self._redis_client.delete(*legacy_keys)

            if fetch_meta["needs_refresh_after_close"]:
                logger.debug(f"Stored fetch metadata for {symbol}: intraday data, needs refresh after close")

        except Exception as e:
            logger.error(f"Error storing fetch metadata for {symbol}: {e}", exc_info=True)

    def _partial_bar_key(self, symbol: str) -> str:
        return self.REDIS_KEY_PARTIAL_BAR.format(symbol=str(symbol).strip().upper())

    @staticmethod
    def _coordination_redis():
        from .redis_pool import get_coordination_redis_client

        return get_coordination_redis_client()

    def _record_partial_bars(
        self,
        symbols: Iterable[str],
        *,
        market: str | None = None,
        market_by_symbol: Mapping[str, str | None] | None = None,
    ) -> None:
        """Mark rows just committed mid-session on the persistent coordination Redis.

        Writers call this after the PostgreSQL write, whether or not the cache
        client is up: the marker describes the rows, not the cache. Readers use
        it when ``fetch_meta`` is gone. A write after the session settles
        deletes it, so a cache restart marks nothing else stale.
        """
        symbols = list(symbols)
        client = self._coordination_redis() if symbols else None
        if client is None:
            return
        now_et = get_eastern_now()
        markets = self._calendar_markets(symbols, market=market, market_by_symbol=market_by_symbol)
        meta_by_market = {m: self._fetch_metadata_payload(m, now_et) for m in set(markets.values())}
        try:
            pipeline = client.pipeline()
            for symbol in symbols:
                meta = meta_by_market[markets[symbol]]
                key = self._partial_bar_key(symbol)
                if meta["needs_refresh_after_close"]:
                    marker = {
                        field: meta[field]
                        for field in ("fetch_timestamp", "market", "needs_refresh_after_close")
                    }
                    pipeline.setex(key, self._cache_policy.ttl_seconds("price"), json.dumps(marker))
                else:
                    pipeline.delete(key)
            pipeline.execute()
        except Exception as exc:
            logger.warning(
                "Could not record partial-bar markers for %d symbols: %s", len(symbols), exc
            )

    def _partial_bar_markers(self, symbols: Iterable[str]) -> Dict[str, Dict]:
        """The partial-bar marker of each of ``symbols`` that has one."""
        symbols = list(symbols)
        client = self._coordination_redis() if symbols else None
        if client is None:
            return {}
        try:
            raws = client.mget([self._partial_bar_key(symbol) for symbol in symbols])
        except Exception as exc:
            logger.warning("Could not read partial-bar markers for %d symbols: %s", len(symbols), exc)
            return {}
        return {
            symbol: meta
            for symbol, raw in zip(symbols, raws)
            if (meta := self._parse_fetch_metadata(raw)) is not None
        }

    def _all_partial_bar_markers(self) -> Dict[str, Dict]:
        client = self._coordination_redis()
        if client is None:
            return {}
        try:
            keys = list(client.scan_iter(match=self._partial_bar_key("*"), count=500))
        except Exception as exc:
            logger.warning("Could not scan partial-bar markers: %s", exc)
            return {}
        return self._partial_bar_markers(
            (key.decode() if isinstance(key, bytes) else key).split(":")[1] for key in keys
        )

    @staticmethod
    def _parse_fetch_metadata(raw: Any) -> Optional[Dict]:
        if not raw or isinstance(raw, Exception):
            return None
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) and parsed else None

    def _safe_redis_get(self, key: str) -> Any:
        try:
            return self._redis_client.get(key)
        except Exception as exc:
            logger.debug("Ignoring Redis GET error for %s: %s", key, exc)
            return None

    def _get_fetch_metadata(
        self, symbol: str, *, market: str | None = None
    ) -> Optional[Dict]:
        """
        Get fetch metadata for a symbol, falling back to legacy 4-part keys during
        cutover, then to its partial-bar marker.

        Returns:
            Dict with fetch metadata or None if not found
        """
        if not self._redis_client:
            return self._partial_bar_markers([symbol]).get(symbol)

        try:
            meta_key = self._redis_fetch_meta_key(symbol)
            canonical = self._parse_fetch_metadata(self._safe_redis_get(meta_key))
            if canonical is not None:
                return canonical
            legacy_metas = [
                parsed
                for legacy_key in self._legacy_fetch_meta_keys(symbol, market)
                if isinstance((parsed := self._parse_fetch_metadata(self._safe_redis_get(legacy_key))), dict)
            ]
            return latest_fetch_metadata(legacy_metas) or self._partial_bar_markers([symbol]).get(symbol)

        except Exception as e:
            logger.error(f"Error getting fetch metadata for {symbol}: {e}", exc_info=True)
            return None

    def _is_fetch_metadata_stale(
        self,
        meta: Optional[Dict],
        *,
        market: str = "US",
        now: Optional[datetime] = None,
    ) -> bool:
        """Return True when the cached bar was fetched mid-session and that session has closed."""
        return self._freshness_policy.is_fetch_metadata_stale(meta, market=market, now=now)

    def _is_intraday_data_stale(
        self,
        symbol: str,
        market: str | None = None,
        *,
        calendar_market: str | None = None,
    ) -> bool:
        """
        Check if cached data holds a partial bar from a now-completed session.

        ``calendar_market`` is the symbol's own market, resolved from ``market``
        when omitted. This catches data fetched mid-session (e.g. 2 PM) whose
        "today" bar is incomplete once that market's session has closed.
        """
        calendar_market = calendar_market or self._calendar_markets([symbol], market=market)[symbol]
        meta = self._get_fetch_metadata(symbol, market=calendar_market)
        if not meta:
            return False
        is_stale = self._is_fetch_metadata_stale(meta, market=calendar_market)
        if is_stale:
            logger.debug(
                "%s: intraday data is stale for market %s (fetched mid-session, session now closed)",
                symbol,
                calendar_market,
            )
        return is_stale

    def get_stale_intraday_symbols(self) -> List[str]:
        """
        Scan Redis for all symbols with stale intraday data.

        Uses pipeline to batch-read all fetch_meta values after SCAN,
        reducing from ~N individual GETs to 1 pipeline round-trip.

        Returns:
            List of symbols that have stale intraday data
        """
        return self._freshness_policy.get_stale_intraday_symbols()

    def get_staleness_status(self) -> Dict:
        """
        Get overall staleness status for the cache.

        Returns:
            Dict with staleness info including count and market status
        """
        return self._freshness_policy.get_staleness_status()

    def get_cache_health_status(self) -> Dict:
        """
        O(1) cache health check using SPY as proxy.

        Uses SPY benchmark as the health indicator because:
        1. SPY is always the first thing warmed in every cache refresh
        2. If SPY is fresh, the warmup task ran successfully
        3. Single Redis lookup vs scanning thousands of symbols

        Read-only: it reports a held data-fetch lock and never releases one.

        Returns 6 possible states:
        - fresh: Cache is up to date (SPY has expected date + last warmup complete)
        - updating: A refresh task holds the lock (starting, running or finishing)
        - stuck: Task running but no progress for >30 minutes
        - partial: Last warmup incomplete (some symbols failed)
        - stale: SPY missing expected trading date
        - error: Redis unavailable or other error

        Returns:
            Dict with:
            - status: "fresh"|"updating"|"stuck"|"partial"|"stale"|"error"
            - spy_last_date: Last date in SPY data
            - expected_date: Date cache should have
            - message: Human-readable explanation
            - can_refresh: Whether refresh is allowed
            - task_running: Task info if updating
            - last_warmup: Warmup metadata if available
        """
        try:
            # Check Redis connectivity
            if not self._redis_client:
                return {
                    "status": "error",
                    "message": "Cache unavailable - Redis not connected",
                    "can_refresh": False,
                    "spy_last_date": None,
                    "expected_date": None,
                    "task_running": None,
                    "last_warmup": None
                }

            try:
                self._redis_client.ping()
            except Exception as e:
                logger.error(f"Redis ping failed: {e}")
                return {
                    "status": "error",
                    "message": "Cache unavailable - Redis connection failed",
                    "can_refresh": False,
                    "spy_last_date": None,
                    "expected_date": None,
                    "task_running": None,
                    "last_warmup": None
                }

            # Check if a refresh task is currently running across all market scopes.
            from ..wiring.bootstrap import get_data_fetch_lock
            lock = get_data_fetch_lock()
            current_holder = lock.get_any_current_holder()

            if current_holder and current_holder.get('task_name'):
                # Report the held lock, judged by its own market; never release it.
                # A dead holder's lease expires, worker startup clears stale locks,
                # and POST /v1/cache/force-cancel or /v1/data-fetch/force-release-lock
                # releases one on demand.
                market = current_holder.get('market')
                task_name = current_holder.get('task_name')
                task = {
                    "task_id": current_holder.get('task_id'),
                    "task_name": task_name,
                    "started_at": current_holder.get('started_at'),
                    "market": market,
                }
                held = {
                    "spy_last_date": None,
                    "expected_date": None,
                    "last_warmup": self.get_warmup_metadata(market),
                }
                stuck = {**held, "status": "stuck", "can_refresh": True, "can_force_cancel": True}
                updating = {**held, "status": "updating", "can_refresh": False}

                started_at = parse_activity_timestamp(task["started_at"])
                hb_info = self._get_heartbeat_info(market)
                minutes = (hb_info or {}).get('minutes')
                # A heartbeat older than the lock is an earlier run's (e.g. a holder
                # that died mid-run), so it says nothing about this holder.
                hb_predates_lock = (
                    minutes is not None
                    and started_at is not None
                    and datetime.now(timezone.utc) - timedelta(minutes=minutes) < started_at
                )
                if hb_info and hb_info.get('status') == 'running' and not hb_predates_lock:
                    if minutes is not None and minutes > 30:
                        return {
                            **stuck,
                            "message": f"Task appears stuck (no progress for {int(minutes)} min)",
                            "task_running": {**task, "minutes_since_heartbeat": int(minutes)},
                        }
                    return {
                        **updating,
                        "message": f"Cache refresh in progress ({task_name})",
                        "task_running": {**task, **self._get_task_progress(market)},
                    }

                # No running heartbeat. A terminal one may be an earlier run's, so
                # judge the holder by its market's last warmup and its lock age.
                completed_at = parse_activity_timestamp((held["last_warmup"] or {}).get('completed_at'))
                if (
                    completed_at is not None and started_at is not None and completed_at > started_at
                    and datetime.now(timezone.utc) - completed_at < timedelta(minutes=30)
                ):
                    # Its warmup finished; the lock is released next. Past 30 min the
                    # post-warmup work has hung while renewals kept the lease alive.
                    return {**updating, "message": f"Cache refresh finishing ({task_name})",
                            "task_running": task}
                if started_at is not None and datetime.now(timezone.utc) - started_at < timedelta(minutes=2):
                    return {**updating, "message": f"Cache refresh starting ({task_name})",
                            "task_running": task}
                return {
                    **stuck,
                    "message": "Task unresponsive (no heartbeat)",
                    "task_running": {**task, "minutes_since_heartbeat": None},
                }

            # No task running — check SPY freshness
            spy_last_date = self._get_spy_last_date()
            expected_date = self._get_expected_data_date("US")
            warmup_meta = self.get_warmup_metadata()

            if spy_last_date is None:
                return {
                    "status": "stale",
                    "message": "SPY benchmark not cached",
                    "can_refresh": True,
                    "spy_last_date": None,
                    "expected_date": str(expected_date) if expected_date else None,
                    "task_running": None,
                    "last_warmup": warmup_meta
                }

            # Compare SPY date with expected date
            is_fresh = spy_last_date >= expected_date if expected_date else True

            if is_fresh:
                # SPY is fresh — this is the authoritative signal.
                # Return "fresh" regardless of last warmup's partial status.
                return {
                    "status": "fresh",
                    "message": "Cache is up to date",
                    "can_refresh": True,
                    "spy_last_date": str(spy_last_date),
                    "expected_date": str(expected_date) if expected_date else None,
                    "task_running": None,
                    "last_warmup": warmup_meta
                }

            # SPY is stale — check if warmup metadata gives more context
            if warmup_meta and warmup_meta.get('status') == 'partial':
                return {
                    "status": "partial",
                    "message": f"Partial refresh: {warmup_meta.get('count', 0)}/{warmup_meta.get('total', 0)} symbols",
                    "can_refresh": True,
                    "spy_last_date": str(spy_last_date),
                    "expected_date": str(expected_date) if expected_date else None,
                    "task_running": None,
                    "last_warmup": warmup_meta
                }

            return {
                "status": "stale",
                "message": f"Missing data for {expected_date}",
                "can_refresh": True,
                "spy_last_date": str(spy_last_date),
                "expected_date": str(expected_date),
                "task_running": None,
                "last_warmup": warmup_meta
            }

        except Exception as e:
            logger.error(f"Error in get_cache_health_status: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Error checking cache health: {str(e)}",
                "can_refresh": True,
                "spy_last_date": None,
                "expected_date": None,
                "task_running": None,
                "last_warmup": None
            }

    def _get_spy_last_date(self) -> Optional[date]:
        """
        Get the last date in SPY cache from Redis only (no API calls).

        IMPORTANT: This is called by the health endpoint (polled every 5-60s).
        It must never trigger a yfinance download. If SPY isn't in Redis,
        we return None (stale) and the user can trigger a refresh.

        Returns:
            date object of last SPY data, or None if not cached
        """
        try:
            if not self._redis_client:
                return None

            frame = decode_frame(self._redis_client.get(self._redis_recent_key("SPY")))
            if frame is None or frame.empty:
                return None
            return frame.index[-1].date()

        except Exception as e:
            logger.error(f"Error getting SPY last date from Redis: {e}")
            return None

    def _get_expected_data_date(self, market: str | None = None) -> Optional[date]:
        """Latest session the cache must cover: the market's last completed trading day.

        ``MarketCalendarService`` counts a session complete 30 minutes after its
        close. Calendar failure falls back to the pre-calendar US rule for US and
        to ``None`` (stale) elsewhere.
        """
        market = (market or "US").upper()
        try:
            return self._freshness_policy.last_completed_trading_day(market)
        except Exception as exc:
            warn_calendar_outage(logger, market, "Calendar unavailable for %s expected session: %s", exc)
            return self._legacy_us_expected_data_date() if market == "US" else None

    def _legacy_us_expected_data_date(self) -> Optional[date]:
        """
        Calculate the date that cache should have data for (US clock only).

        Logic:
        - During market hours: Yesterday's close is sufficient
        - From 4:30 PM ET on trading day: Today's close expected
        - Before 9:30 AM on trading day: Yesterday's close is fine
        - Weekend/Holiday: Last trading day before today

        Grace period: Between 4:00-4:29 PM, don't expect today's
        close yet (data providers may have delay).

        Returns:
            date that cache should have
        """
        now_et = get_eastern_now()
        today = now_et.date()

        if is_market_open(now_et):
            # During market hours: yesterday's close is sufficient
            # (intraday data is a bonus, not required)
            return get_last_trading_day(today - timedelta(days=1))

        if is_trading_day(today):
            if now_et.hour > 16 or (now_et.hour == 16 and now_et.minute >= 30):
                # After 4:30 PM on trading day: expect today's close.
                return today
            elif now_et.hour >= 16:
                # Grace period 4:00-4:29 PM: yesterday's close is acceptable
                # while data providers finalize the close.
                return get_last_trading_day(today - timedelta(days=1))
            else:
                # Before market open (e.g., 7 AM Monday)
                # Yesterday's close (or Friday's if Monday) is fine
                return get_last_trading_day(today - timedelta(days=1))

        # Weekend or holiday: last trading day before today
        return get_last_trading_day(today - timedelta(days=1))

    def get_warmup_metadata(self, market: Optional[str] = None) -> Optional[Dict]:
        """Public wrapper for last warmup metadata used by downstream scheduled tasks."""
        return self._warmup_store.get_warmup_metadata(market=market)

    def save_warmup_metadata(
        self,
        status: str,
        count: int,
        total: int,
        error: str = None,
        market: Optional[str] = None,
    ) -> None:
        """Save warmup operation metadata, scoped per market."""
        self._warmup_store.save_warmup_metadata(
            status=status, count=count, total=total, error=error, market=market,
        )

    def update_warmup_heartbeat(
        self,
        current: int,
        total: int,
        percent: float = None,
        market: Optional[str] = None,
    ) -> None:
        """Update heartbeat during warmup, scoped per market."""
        self._warmup_store.update_warmup_heartbeat(
            current=current, total=total, percent=percent, market=market,
        )

    def _get_heartbeat_info(self, market: Optional[str] = None) -> Optional[Dict]:
        """Get heartbeat info including status and age."""
        return self._warmup_store.get_heartbeat_info(market=market)

    def _get_minutes_since_heartbeat(self, market: Optional[str] = None) -> Optional[float]:
        """Get minutes since last heartbeat update for the given market scope."""
        return self._warmup_store.get_minutes_since_heartbeat(market=market)

    def _get_task_progress(self, market: Optional[str] = None) -> Dict:
        """Get current task progress from heartbeat for the given market scope."""
        return self._warmup_store.get_task_progress(market=market)

    def clear_warmup_heartbeat(self, market: Optional[str] = None) -> None:
        """Clear the warmup heartbeat for the given market scope."""
        self._warmup_store.clear_warmup_heartbeat(market=market)

    def complete_warmup_heartbeat(
        self,
        status: str = "completed",
        market: Optional[str] = None,
    ) -> None:
        """Write terminal heartbeat state instead of deleting (per market)."""
        self._warmup_store.complete_warmup_heartbeat(status=status, market=market)

    def get_symbols_needing_refresh(
        self,
        symbols: List[str],
        max_age_hours: float = 4.0,
    ) -> List[str]:
        """
        Filter symbols to only those whose cache is older than max_age_hours.

        Uses Redis pipeline to batch-read fetch_meta keys for efficiency.
        Returns symbols that are either missing from cache or have a
        fetch_timestamp older than the threshold.

        Args:
            symbols: List of symbols to check
            max_age_hours: Maximum age in hours before a symbol needs refresh

        Returns:
            List of symbols that need refreshing
        """
        if not self._redis_client or not symbols:
            return symbols  # Can't check freshness without Redis — refresh all

        try:
            # Use Eastern time for cutoff since fetch_timestamp is stored in ET
            now_et = get_eastern_now()
            cutoff = now_et - timedelta(hours=max_age_hours)

            # Batch-read fetch_meta keys via pipeline
            pipeline = self._redis_client.pipeline()
            for symbol in symbols:
                meta_key = self._redis_fetch_meta_key(symbol)
                pipeline.get(meta_key)
            results = pipeline.execute()

            needs_refresh = []
            for symbol, meta_json in zip(symbols, results):
                if not meta_json:
                    # No metadata — never fetched or expired
                    needs_refresh.append(symbol)
                    continue

                try:
                    meta = json.loads(meta_json)
                    fetch_ts_str = meta.get("fetch_timestamp")
                    if not fetch_ts_str:
                        needs_refresh.append(symbol)
                        continue

                    fetch_ts = datetime.fromisoformat(fetch_ts_str)
                    # Compare as aware datetimes (both are Eastern)
                    # If fetch_ts somehow lost tz info, localize it to Eastern
                    if fetch_ts.tzinfo is None:
                        fetch_ts = EASTERN.localize(fetch_ts)

                    if fetch_ts < cutoff:
                        needs_refresh.append(symbol)
                except (json.JSONDecodeError, ValueError):
                    needs_refresh.append(symbol)

            return needs_refresh

        except Exception as e:
            logger.error(f"Error checking symbol freshness: {e}", exc_info=True)
            return symbols  # On error, refresh all to be safe

    def get_all_cached_symbols(self) -> List[str]:
        """
        Get all symbols that have cached price data in Redis.

        Returns:
            List of all cached symbol names
        """
        if not self._redis_client:
            return []

        symbols = []

        try:
            pattern = self.REDIS_KEY_RECENT.format(symbol="*")
            cursor = 0

            while True:
                cursor, keys = self._redis_client.scan(cursor, match=pattern, count=100)

                for key in keys:
                    key_str = key.decode('utf-8') if isinstance(key, bytes) else key
                    parts = key_str.split(':')
                    # The glob also matches pre-unification price:<MARKET>:<SYMBOL>:recent
                    # keys; nothing reads those, and they expire with the price TTL.
                    if len(parts) == 3:
                        symbols.append(parts[1])

                if cursor == 0:
                    break

            logger.info(f"Found {len(symbols)} cached symbols in Redis")
            return symbols

        except Exception as e:
            logger.error(f"Error scanning for cached symbols: {e}", exc_info=True)
            return []

    def _unreplaced_rejected_rows(
        self,
        raw_by_symbol: Mapping[str, Optional[pd.DataFrame]],
        normalized_by_symbol: Mapping[str, Optional[pd.DataFrame]],
    ) -> set[str]:
        """Symbols whose dropped latest bar left a stored row for that date in place.

        Normalization drops non-finite bars (a provider returns today's bar with
        a NaN close while data is delayed). If the DB already holds a row for
        that date, usually a partial mid-session bar, this fetch did not replace
        it, so its metadata must not vouch for it. Without a stored row (an
        illiquid ticker's no-trade day) there is nothing to vouch for.
        """
        rejected = {
            symbol: day
            for symbol, raw in raw_by_symbol.items()
            if (day := _rejected_latest_date(raw, normalized_by_symbol.get(symbol))) is not None
        }
        if not rejected:
            return set()
        db = None
        try:
            db = self._session_factory()
            rows = db.query(StockPrice.symbol, StockPrice.date).filter(
                StockPrice.symbol.in_(list(rejected)),
                StockPrice.date.in_(set(rejected.values())),
            ).all()
            return {symbol for symbol, day in rows if rejected.get(symbol) == day}
        except Exception as exc:
            # Cannot tell whether a partial row is stored: do not vouch for it.
            logger.warning("Could not check stored rows for dropped latest bars: %s", exc)
            return set(rejected)
        finally:
            if db is not None:
                db.close()

    def _store_in_database(self, symbol: str, data: pd.DataFrame) -> bool:
        """
        Store price data in database (StockPrice table).

        Uses insert for historical rows and upsert/replace for the latest row so
        intraday partial bars can be corrected after the close.

        Returns True once the rows are committed (or already present); callers
        stamp fetch metadata only then, so it never vouches for a failed write.
        """
        db = self._session_factory()

        try:
            data = normalize_price_frame(data)
            if data is None:
                return False
            rows = list(ohlcv_row_mappings(data))
            if not rows:
                return False

            normalized_dates = [row_date for row_date, _ in rows]
            latest_row_date = max(normalized_dates)
            existing_dates = {
                record.date
                for record in db.query(StockPrice.date).filter(
                    StockPrice.symbol == symbol,
                    StockPrice.date.in_(normalized_dates),
                ).all()
            }

            rows_to_insert = []
            rows_to_update = []

            for row_date, row in rows:
                # Prepare row for bulk insert
                try:
                    price_dict = stock_price_row_from_ohlcv(
                        symbol=symbol,
                        row_date=row_date,
                        row=row,
                    )
                    if price_dict is None:
                        continue
                    if row_date not in existing_dates:
                        rows_to_insert.append(price_dict)
                    elif row_date == latest_row_date:
                        rows_to_update.append(price_dict)

                except Exception as e:
                    logger.warning(f"Error preparing row for {symbol} on {row_date}: {e}")
                    continue

            # Bulk insert historical rows, overwrite the latest day if it already exists.
            if rows_to_insert:
                db.bulk_insert_mappings(StockPrice, rows_to_insert)
            if rows_to_update:
                db.bulk_update_mappings(StockPrice, rows_to_update)

            db.commit()
            if rows_to_insert or rows_to_update:
                self.retire_prior_volume([symbol])
                logger.info(
                    "Persisted %s price rows for %s (%d inserts, %d latest-day updates)",
                    len(rows_to_insert) + len(rows_to_update),
                    symbol,
                    len(rows_to_insert),
                    len(rows_to_update),
                )
            else:
                logger.debug(f"No new rows to persist for {symbol}")
            return True

        except Exception as e:
            logger.error(f"Error storing {symbol} in database: {e}", exc_info=True)
            db.rollback()
            return False

        finally:
            db.close()

    def _is_data_fresh(
        self,
        last_date: date,
        max_age_days: int = 1,
        *,
        market: str = "US",
    ) -> bool:
        """
        Check if cached data covers ``market``'s last completed session.

        Delegates to _get_expected_data_date(market), which follows the
        market's calendar: sessions, holidays and early closes.
        """
        del max_age_days
        return self._freshness_policy.is_data_fresh(last_date, market)

    def store_in_cache(
        self,
        symbol: str,
        data: pd.DataFrame,
        also_store_db: bool = True,
        market: str | None = None,
    ) -> None:
        """
        Store price data in cache (Redis and optionally database).

        Public method for bulk fetching operations to populate cache.

        Args:
            symbol: Stock symbol
            data: Price data DataFrame
            also_store_db: Whether to also store in database (default True).
                With False the caller owns the DB write and must call this only
                after it succeeded, because the Redis write stamps fetch metadata.
        """
        if data is None or data.empty:
            logger.warning(f"Cannot cache {symbol}: data is empty")
            return
        raw = data
        data = normalize_price_frame(raw)
        if data is None:
            logger.warning(f"Cannot cache {symbol}: no finite close rows")
            return

        try:
            # Persist first: fetch metadata must only vouch for committed rows.
            if also_store_db:
                if not self._store_in_database(symbol, data):
                    return
                logger.debug(f"Stored {symbol} in database ({len(data)} rows)")

            if self._unreplaced_rejected_rows({symbol: raw}, {symbol: data}):
                return
            self._record_partial_bars([symbol], market=market)
            self._store_recent_in_redis(symbol, data, market=market)
            logger.debug(f"Stored {symbol} in Redis cache ({len(data)} rows)")

        except Exception as e:
            logger.error(f"Error caching {symbol}: {e}")

    _LUA_SET_IF_META_UNCHANGED = """
    local cur = redis.call('GET', KEYS[2])
    local expected = ARGV[1]
    local nil_sentinel = ARGV[2]
    local unchanged = (expected == nil_sentinel and cur == false) or (expected ~= nil_sentinel and cur == expected)
    if unchanged then
        local ttl = tonumber(ARGV[3])
        redis.call('SETEX', KEYS[1], ttl, ARGV[4])
        redis.call('SETEX', KEYS[2], ttl, ARGV[5])
        for k = 3, #KEYS do
            redis.call('DEL', KEYS[k])
        end
        return 1
    end
    return 0
    """

    def store_batch_in_cache(
        self,
        batch_data: Dict[str, pd.DataFrame],
        also_store_db: bool = True,
        market: str | None = None,
        period: str | None = None,
        from_database: bool = False,
        market_by_symbol: Dict[str, str | None] | None = None,
        bundle_revisions_by_market: Mapping[str, str | None] | None = None,
    ) -> int:
        """
        Store multiple symbols' price data in cache using chunked Redis pipelines.

        Args:
            batch_data: Dict mapping symbol to price DataFrame
            also_store_db: Whether to also store in database (default True).
                With False the caller owns the DB write and must call this only
                after it succeeded, because the Redis write stamps fetch metadata.
            market, market_by_symbol: The symbols' market, when known; it picks
                the calendar the fetch metadata is judged by, not the key.
            period: Period the frames were fetched with. Pass it when it can be
                shorter than 2y, so ``get_many`` does not serve them to longer
                requests.
            from_database: The frames are committed rows read back for ``period``,
                so they vouch for that whole window (up to RECENT_DAYS), not just 2y.
            bundle_revisions_by_market: Optional pre-observed durable bundle
                revisions per market so DB rereads stamp the revision observed
                before reading rather than a later revision.

        Returns:
            Number of symbols successfully cached (0 when the DB write failed)
        """
        if not batch_data:
            return 0
        raw_batch = batch_data
        batch_data = normalize_price_batch(raw_batch)
        if not batch_data:
            return 0

        # Persist first: fetch metadata must only vouch for committed rows. The
        # batch is one transaction; a failure raises before Redis is touched, so
        # the older frame + metadata pair stays in place for every symbol.
        if also_store_db:
            self._store_batch_in_database(batch_data)

        # Keep the older pair for symbols whose dropped latest bar left a stored
        # (partial) row in place; everything else is cached as usual.
        unreplaced = self._unreplaced_rejected_rows(raw_batch, batch_data)
        if unreplaced:
            batch_data = {s: d for s, d in batch_data.items() if s not in unreplaced}
            if not batch_data:
                return 0

        now_et = get_eastern_now()
        calendar_markets = self._calendar_markets(
            list(batch_data), market=market, market_by_symbol=market_by_symbol
        )
        self._record_partial_bars(batch_data, market_by_symbol=calendar_markets)
        if not self._redis_client:
            return 0
        bundle_revisions = (
            dict(bundle_revisions_by_market)
            if bundle_revisions_by_market is not None
            else self._current_bundle_revisions(set(calendar_markets.values()))
        )
        acknowledged: set[str] = set()
        uncertain: set[str] = set()
        try:
            meta_payload_by_market = {
                calendar_market: self._fetch_metadata_payload(
                    calendar_market,
                    now_et,
                    bundle_revision=bundle_revisions.get(calendar_market),
                )
                for calendar_market in set(calendar_markets.values())
            }
            meta_payload_by_symbol = {
                s: meta_payload_by_market[calendar_markets[s]] for s in batch_data
            }
            return self._pipeline_frames(
                batch_data,
                period=period,
                from_database=from_database,
                meta_payload_by_symbol=meta_payload_by_symbol,
                calendar_markets=calendar_markets,
                bundle_revisions_by_symbol={
                    s: bundle_revisions.get(calendar_markets[s]) for s in batch_data
                },
                acknowledged=acknowledged,
                uncertain=uncertain,
            )
        except Exception as e:
            logger.error(f"Error in batch Redis write: {e}", exc_info=True)
            written = len(acknowledged)
            ttl = self._cache_policy.ttl_seconds("price")
            cas_script = (
                self._redis_client.register_script(self._LUA_SET_IF_META_UNCHANGED)
                if uncertain and hasattr(self._redis_client, "register_script")
                else None
            )
            nil_token = f"__nil__:{uuid.uuid4().hex}"
            for symbol, data in batch_data.items():
                if symbol in acknowledged:
                    continue
                sym_market = calendar_markets.get(symbol, market)
                sym_rev = bundle_revisions.get(sym_market) if sym_market else None
                if symbol in uncertain and hasattr(self._redis_client, "get"):
                    meta_key = self._redis_fetch_meta_key(symbol)
                    try:
                        raw_existing = self._redis_client.get(meta_key)
                        existing = self._parse_fetch_metadata(raw_existing)
                        existing_ts = fetched_at(existing) if existing is not None else None
                        if existing_ts is not None and existing_ts >= now_et:
                            continue
                    except Exception:
                        continue
                    if cas_script is not None:
                        try:
                            normalized = normalize_price_frame(data)
                            if normalized is None:
                                continue
                            recent = self._recent_window(
                                normalized,
                                period,
                                from_database=from_database,
                                bundle_revision=sym_rev,
                            )
                            if recent is None:
                                continue
                            encoded = encode_frame(recent)
                            meta_json = json.dumps(
                                self._fetch_metadata_payload(
                                    sym_market or "US",
                                    now_et,
                                    bundle_revision=sym_rev,
                                    frame_sha1=_redis_value_digest(encoded),
                                )
                            )
                            use_bytes = isinstance(raw_existing, bytes)
                            nil_sentinel: Any = nil_token.encode() if use_bytes else nil_token
                            expected_meta = nil_sentinel if raw_existing is None else raw_existing
                            keys = [
                                self._redis_recent_key(symbol),
                                meta_key,
                                *self._legacy_fetch_meta_keys(symbol, sym_market),
                            ]
                            ok = int(
                                cas_script(
                                    keys=keys,
                                    args=[
                                        expected_meta,
                                        nil_sentinel,
                                        ttl,
                                        encoded,
                                        meta_json,
                                    ],
                                )
                                or 0
                            )
                            if ok:
                                written += 1
                        except Exception:
                            logger.warning(
                                "Atomic uncertain-chunk fallback failed for %s", symbol, exc_info=True
                            )
                        continue
                if self._store_recent_in_redis(
                    symbol,
                    data,
                    market=sym_market,
                    period=period,
                    from_database=from_database,
                    fetch_time=now_et,
                    bundle_revision=sym_rev,
                ):
                    written += 1
            return written

    def store_refreshed_batch(
        self,
        batch_data: Dict[str, pd.DataFrame],
        *,
        period: str | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
    ) -> int:
        """Persist a price refresh, then cache it; a DB failure raises before Redis is touched.

        A top-up fetched for less than 2y (``period``, e.g. the 7d delta; an
        unknown period counts as short) holds too few bars for readers, so
        caching it alone would replace the full history with a frame every read
        rejects. It extends the cached frame when that frame can take it
        (``_extend_cached_frames``); other symbols cache the committed
        database history for the Redis window. A symbol the database returns nothing for keeps its
        fetched frame, stamped with the short period it covers; a failed read
        writes nothing, leaving readers to fall back to the rows just committed.
        """
        if not batch_data:
            return 0
        self._store_batch_in_database(batch_data)
        if (
            not self._redis_client
            or period is None
            or PERIOD_DAYS.get(period, 0) >= DEFAULT_PERIOD_DAYS
        ):
            return self.store_batch_in_cache(
                batch_data, also_store_db=False, period=period, market_by_symbol=market_by_symbol
            )

        normalized = normalize_price_batch(batch_data)
        unreplaced = self._unreplaced_rejected_rows(batch_data, normalized)
        # Normalized, so a fetch with no usable rows (a suspended stock's NaN
        # bars) stored nothing and gets no fetch metadata vouching for it.
        fetched = {s: frame for s, frame in normalized.items() if s not in unreplaced}
        if not fetched:
            return 0
        # Before the cache writes: a symbol they drop still has committed rows.
        self._record_partial_bars(fetched, market_by_symbol=market_by_symbol)
        try:
            merged, expected_raw, expected_lineage, validated_revisions = (
                self._extend_cached_frames(fetched, market_by_symbol=market_by_symbol)
            )
        except Exception as exc:
            logger.warning(
                "Could not read cached frames for %d refreshed symbols; falling back to a DB read: %s",
                len(fetched),
                exc,
                exc_info=True,
            )
            merged, expected_raw, expected_lineage, validated_revisions = {}, {}, {}, {}

        stored = 0
        conflicted: list[str] = []
        if merged:
            written, conflicted = self._write_delta_merged_frames(
                merged,
                expected_raw,
                expected_lineage,
                validated_revisions=validated_revisions,
                market_by_symbol=market_by_symbol,
            )
            stored += written

        reread = [s for s in fetched if s not in merged or s in conflicted]
        if not reread:
            return stored

        reread_markets = self._calendar_markets(reread, market_by_symbol=market_by_symbol)
        try:
            pre_read_revisions = self._current_bundle_revisions(
                set(reread_markets.values()), raise_on_error=True
            )
            history = self._get_many_from_database(
                reread,
                "5y",
                since=self._recent_cutoff_date(),
                minimum_rows=1,
                raise_on_error=True,
            )
            post_read_revisions = self._current_bundle_revisions(
                set(reread_markets.values()), raise_on_error=True
            )
        except Exception as exc:
            logger.error(
                "Committed %d refreshed symbols but could not read their stored history; "
                "leaving their Redis frames for the database fallback: %s",
                len(reread),
                exc,
                exc_info=True,
            )
            return stored
        full = {
            s: history[s][0]
            for s in reread
            if history.get(s, (None, None))[0] is not None
            and post_read_revisions.get(reread_markets[s])
            == pre_read_revisions.get(reread_markets[s])
        }
        short = {
            s: fetched[s]
            for s in reread
            if history.get(s, (None, None))[0] is None
            and post_read_revisions.get(reread_markets[s])
            == pre_read_revisions.get(reread_markets[s])
        }
        if full:
            stored += self.store_batch_in_cache(
                full,
                also_store_db=False,
                period="5y",
                from_database=True,
                market_by_symbol=market_by_symbol,
                bundle_revisions_by_market=pre_read_revisions,
            )
        if short:
            stored += self.store_batch_in_cache(
                short,
                also_store_db=False,
                period=period,
                market_by_symbol=market_by_symbol,
                bundle_revisions_by_market=pre_read_revisions,
            )
        return stored

    _LUA_SET_IF_RECENT_UNCHANGED = """
    local cur = redis.call('GET', KEYS[1])
    if cur and redis.sha1hex(cur) == ARGV[1] then
        local ttl = tonumber(ARGV[2])
        redis.call('SETEX', KEYS[1], ttl, ARGV[3])
        if ARGV[4] ~= '' then
            redis.call('SETEX', KEYS[2], ttl, ARGV[4])
        end
        for k = 3, #KEYS do
            redis.call('DEL', KEYS[k])
        end
        return 1
    end
    return 0
    """

    @staticmethod
    def _frame_lineage_token(recent_raw: Any, meta_raw: Any) -> Optional[str]:
        """Lineage token identifying the historical prefix carried by a cached frame.

        A delta-merged frame inherits the lineage token stored in its prior
        ``fetch_meta`` (or the SHA-256 of the base ``recent`` bytes when none
        was stamped yet). Full writes omit ``delta_lineage``, so a bundle
        invalidation can distinguish recycled pre-bundle history from a fresh
        full rewrite.
        """
        if meta_raw and not isinstance(meta_raw, Exception):
            try:
                decoded = meta_raw.decode("utf-8") if isinstance(meta_raw, bytes) else meta_raw
                if isinstance(decoded, str):
                    parsed = json.loads(decoded)
                    if isinstance(parsed, dict):
                        lineage = parsed.get("delta_lineage")
                        if isinstance(lineage, str) and lineage:
                            return lineage
            except (UnicodeDecodeError, ValueError, TypeError):
                pass
        if recent_raw and not isinstance(recent_raw, Exception):
            raw_bytes = (
                recent_raw.encode("utf-8")
                if isinstance(recent_raw, str)
                else bytes(recent_raw)
            )
            return hashlib.sha256(raw_bytes).hexdigest()
        return None

    def _write_delta_merged_frames(
        self,
        frames: Mapping[str, pd.DataFrame],
        expected_raw: Mapping[str, Any],
        expected_lineage: Mapping[str, Optional[str]],
        *,
        validated_revisions: Mapping[str, Optional[str]] | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
    ) -> tuple[int, list[str]]:
        """Publish delta-merged frames only if ``price:<SYM>:recent`` is unchanged.

        If a concurrent bundle import invalidated or replaced the key while the
        merge read the DB suffix, or advanced the market's durable bundle
        revision past ``validated_revisions``, the symbol is returned in
        ``conflicted`` so the caller re-reads the committed DB history. Each
        published ``fetch_meta`` carries ``delta_lineage`` and the exact
        validated revision rather than a later observation.
        """
        if not self._redis_client or not frames:
            return 0, list(frames)
        now_et = get_eastern_now()
        calendar_markets = self._calendar_markets(
            list(frames), market_by_symbol=market_by_symbol
        )
        try:
            current_revisions = self._current_bundle_revisions(
                set(calendar_markets.values()), raise_on_error=True
            )
        except Exception as exc:
            logger.warning(
                "Could not verify durable bundle revisions before delta publish: %s", exc
            )
            return 0, list(frames)
        ttl = self._cache_policy.ttl_seconds("price")
        script = (
            self._redis_client.register_script(self._LUA_SET_IF_RECENT_UNCHANGED)
            if hasattr(self._redis_client, "register_script")
            else None
        )
        written = 0
        conflicted: list[str] = []
        queued: list[tuple[str, list[str], list[Any]]] = []
        for symbol, frame in frames.items():
            try:
                calendar_market = calendar_markets[symbol]
                current_rev = current_revisions.get(calendar_market)
                if validated_revisions is not None:
                    validated_rev = validated_revisions.get(symbol)
                    if current_rev != validated_rev:
                        conflicted.append(symbol)
                        continue
                    stamped_rev = validated_rev
                else:
                    stamped_rev = current_rev
                normalized = normalize_price_frame(frame)
                if normalized is None:
                    conflicted.append(symbol)
                    continue
                recent = self._recent_window(
                    normalized,
                    "5y",
                    from_database=True,
                    bundle_revision=stamped_rev,
                )
                if recent is None:
                    conflicted.append(symbol)
                    continue
                encoded = encode_frame(recent)
                meta_payload = self._fetch_metadata_payload(
                    calendar_market,
                    now_et,
                    bundle_revision=stamped_rev,
                    frame_sha1=_redis_value_digest(encoded),
                )
                lineage = expected_lineage.get(symbol)
                if lineage:
                    meta_payload["delta_lineage"] = lineage
                meta_json = json.dumps(meta_payload)
                recent_key = self._redis_recent_key(symbol)
                meta_key = self._redis_fetch_meta_key(symbol)
                legacy_meta_keys = self._legacy_fetch_meta_keys(symbol, calendar_market)
                expected = expected_raw.get(symbol)
                if expected is None:
                    conflicted.append(symbol)
                    continue
                if script is not None:
                    queued.append((
                        symbol,
                        [recent_key, meta_key, *legacy_meta_keys],
                        [_redis_value_digest(expected), ttl, encoded, meta_json],
                    ))
                else:
                    if self._redis_client.get(recent_key) == expected:
                        self._redis_client.setex(recent_key, ttl, encoded)
                        self._redis_client.setex(meta_key, ttl, meta_json)
                        if legacy_meta_keys and hasattr(self._redis_client, "delete"):
                            self._redis_client.delete(*legacy_meta_keys)
                        written += 1
                    else:
                        conflicted.append(symbol)
            except Exception as exc:
                logger.warning("Delta-merge CAS write failed for %s: %s", symbol, exc)
                conflicted.append(symbol)
        # Each pipeline carries up to _DELTA_CAS_CHUNK whole frames: use the
        # long-timeout bulk client, as the bulk reads do.
        client = (get_bulk_redis_client() or self._redis_client) if queued else None
        for start in range(0, len(queued), _DELTA_CAS_CHUNK):
            chunk = queued[start:start + _DELTA_CAS_CHUNK]
            try:
                pipeline = client.pipeline(transaction=False)
                for _, keys, args in chunk:
                    script(keys=keys, args=args, client=pipeline)
                results = pipeline.execute(raise_on_error=False)
            except Exception as exc:
                logger.warning(
                    "Delta-merge CAS pipeline failed for %d symbols: %s", len(chunk), exc
                )
                conflicted.extend(symbol for symbol, _, _ in chunk)
                continue
            failures = [result for result in results if isinstance(result, Exception)]
            if failures:
                logger.warning(
                    "Delta-merge CAS: %d of %d writes in a pipeline failed (first: %s)",
                    len(failures),
                    len(chunk),
                    failures[0],
                )
            for (symbol, _, _), result in zip(chunk, results):
                if not isinstance(result, Exception) and int(result or 0):
                    written += 1
                else:
                    conflicted.append(symbol)
        return written, conflicted

    def _prefix_row_counts(
        self,
        symbols: list[str],
        *,
        lower_bound: date,
        upper_bound: date,
    ) -> Optional[Dict[str, int]]:
        """Count committed DB price rows per symbol in ``[lower_bound, upper_bound)``."""
        if not symbols or upper_bound <= lower_bound:
            return None
        from sqlalchemy import func

        db = None
        try:
            db = self._session_factory()
            if db is None:
                return None
            counts = {symbol: 0 for symbol in symbols}
            for start in range(0, len(symbols), 500):
                chunk = symbols[start:start + 500]
                for symbol, row_count in (
                    db.query(StockPrice.symbol, func.count(StockPrice.date))
                    .filter(
                        StockPrice.symbol.in_(chunk),
                        StockPrice.date >= lower_bound,
                        StockPrice.date < upper_bound,
                    )
                    .group_by(StockPrice.symbol)
                    .all()
                ):
                    counts[symbol] = int(row_count or 0)
            return counts
        finally:
            if db is not None and hasattr(db, "close"):
                db.close()

    def _extend_cached_frames(
        self,
        fetched: Mapping[str, pd.DataFrame],
        *,
        market_by_symbol: Dict[str, str | None] | None = None,
    ) -> tuple[
        Dict[str, pd.DataFrame],
        Dict[str, Any],
        Dict[str, Optional[str]],
        Dict[str, Optional[str]],
    ]:
        """Cached frames extended with a just-committed short top-up.

        A cached frame qualifies when it decodes, claims the whole Redis window,
        matches the market's durable bundle revision (when recorded), has
        complete positive finite adjusted closes, has no unobserved prefix row
        count gap in PostgreSQL, and shares at least one overlapping bar with
        both the top-up and the committed PostgreSQL suffix whose close and
        adjusted close match within tolerance.
        """
        if not self._redis_client:
            return {}, {}, {}, {}
        calendar_markets = self._calendar_markets(
            list(fetched), market_by_symbol=market_by_symbol
        )
        bundle_revisions = self._current_bundle_revisions(
            set(calendar_markets.values()), raise_on_error=True
        )
        cached: Dict[str, pd.DataFrame] = {}
        expected_raw: Dict[str, Any] = {}
        expected_lineage: Dict[str, Optional[str]] = {}
        validated_revisions: Dict[str, Optional[str]] = {}
        starts: Dict[str, pd.Timestamp] = {}
        for chunk in self._pipeline_chunks(list(fetched)):
            pipeline = self._redis_client.pipeline()
            for symbol in chunk:
                pipeline.get(self._redis_recent_key(symbol))
                pipeline.get(self._redis_fetch_meta_key(symbol))
            results = pipeline.execute(raise_on_error=False)
            for idx, symbol in enumerate(chunk):
                raw = results[idx * 2]
                meta_raw = results[idx * 2 + 1]
                try:
                    frame = self._decode_cached_frame(raw)
                    if frame is None:
                        continue
                    expected_rev = bundle_revisions.get(calendar_markets[symbol])
                    if expected_rev is not None:
                        if frame.attrs.get(_BUNDLE_REVISION_ATTR) != expected_rev:
                            continue
                    top_up = _with_wall_dates(fetched[symbol]).sort_index()
                    if top_up.empty or not top_up.index.is_unique:
                        continue
                    if self._shares_price_basis(frame, top_up):
                        cached[symbol] = frame
                        expected_raw[symbol] = raw
                        expected_lineage[symbol] = self._frame_lineage_token(raw, meta_raw)
                        validated_revisions[symbol] = expected_rev
                        starts[symbol] = top_up.index.min()
                except Exception:
                    logger.debug("Skipping delta merge for %s", symbol, exc_info=True)
        if not cached:
            return {}, {}, {}, {}
        min_start = min(starts.values()).date()
        min_start_ts = pd.Timestamp(min_start)
        cutoff = self._recent_cutoff_date()
        prefix_counts = self._prefix_row_counts(
            list(cached), lower_bound=cutoff, upper_bound=min_start
        )
        if prefix_counts is not None:
            cutoff_ts = pd.Timestamp(cutoff)
            cached = {
                symbol: frame
                for symbol, frame in cached.items()
                if int(((frame.index >= cutoff_ts) & (frame.index < min_start_ts)).sum())
                == prefix_counts.get(symbol, -1)
            }
            if not cached:
                return {}, {}, {}, {}
        window = self._get_many_from_database(
            list(cached), "7d", since=min_start, minimum_rows=1, raise_on_error=True
        )
        extended: Dict[str, pd.DataFrame] = {}
        extended_raw: Dict[str, Any] = {}
        extended_lineage: Dict[str, Optional[str]] = {}
        extended_revisions: Dict[str, Optional[str]] = {}
        for symbol, frame in cached.items():
            rows = window.get(symbol, (None, None))[0]
            if rows is not None and not rows.empty:
                db_slice = _with_wall_dates(rows).sort_index()
                if not self._shares_price_basis(frame, db_slice):
                    continue
                extended[symbol] = pd.concat(
                    [frame[frame.index < min_start_ts], rows[rows.index >= min_start_ts]]
                )
                extended_raw[symbol] = expected_raw[symbol]
                extended_lineage[symbol] = expected_lineage[symbol]
                extended_revisions[symbol] = validated_revisions[symbol]
        return extended, extended_raw, extended_lineage, extended_revisions

    @staticmethod
    def _decode_cached_frame(raw: Any) -> Optional[pd.DataFrame]:
        if not raw or isinstance(raw, Exception):
            return None
        try:
            return normalize_price_frame(decode_frame(raw))
        except Exception:
            logger.debug("Unreadable cached price frame", exc_info=True)
            return None

    @classmethod
    def _shares_price_basis(cls, cached: pd.DataFrame, top_up: pd.DataFrame) -> bool:
        if cached.attrs.get(_COVERAGE_ATTR, 0) < cls.RECENT_DAYS:
            return False
        if not cached.index.is_monotonic_increasing or not cached.index.is_unique:
            return False
        if not top_up.index.is_monotonic_increasing or not top_up.index.is_unique:
            return False
        for column in ("Close", "Adj Close"):
            if column not in cached.columns or column not in top_up.columns:
                return False
        cached_adj_all = pd.to_numeric(cached["Adj Close"], errors="coerce")
        if not (np.isfinite(cached_adj_all) & (cached_adj_all > 0)).all():
            return False
        shared = cached.index.intersection(top_up.index)
        if shared.empty:
            return False
        for column in ("Close", "Adj Close"):
            left = pd.to_numeric(cached.reindex(shared)[column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(top_up.reindex(shared)[column], errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(left) & (left > 0) & np.isfinite(right) & (right > 0)).all():
                return False
            if not np.isclose(left, right, rtol=_SAME_BASIS_REL_TOL, atol=0.0, equal_nan=False).all():
                return False
        return True

    def _store_batch_in_database(self, batch_data: Dict[str, pd.DataFrame]) -> None:
        """
        Store multiple symbols' price data in database in a single transaction.

        Queries existing dates for ALL symbols at once, bulk inserts historical
        rows, and replaces the latest row when it already exists.

        Args:
            batch_data: Dict mapping symbol to price DataFrame

        Raises:
            The database error after rolling back. It is one transaction, so a
            failure means nothing in the batch was persisted.
        """
        if not batch_data:
            return
        batch_data = normalize_price_batch(batch_data)
        if not batch_data:
            return

        db = self._session_factory()

        try:
            price_rows_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
            for symbol, data in batch_data.items():
                if data is None or data.empty:
                    continue

                for row_date, row in ohlcv_row_mappings(data):
                    try:
                        price_dict = stock_price_row_from_ohlcv(
                            symbol=symbol,
                            row_date=row_date,
                            row=row,
                        )
                        if price_dict is None:
                            continue
                        price_rows_by_symbol.setdefault(symbol, []).append(price_dict)
                    except (KeyError, TypeError, ValueError, OverflowError) as e:
                        logger.warning(f"Error preparing row for {symbol}: {e}")

            result = persist_stock_price_mappings(db, price_rows_by_symbol)
            inserted = result["inserted"]
            updated = result["updated"]
            if inserted or updated:
                db.commit()
                self.retire_prior_volume(price_rows_by_symbol)
                logger.info(
                    "Batch persisted %d price rows for %d symbols (%d inserts, %d latest-day updates)",
                    inserted + updated,
                    len(batch_data),
                    inserted,
                    updated,
                )
            else:
                logger.debug(f"No new rows to persist for batch of {len(batch_data)} symbols")

        except Exception as e:
            logger.error(f"Error in batch database write: {e}", exc_info=True)
            db.rollback()
            # Refresh runners classify this (retrying transient DB errors) and
            # mark the batch failed; swallowing it reported lost writes as done.
            raise

        finally:
            db.close()

    @staticmethod
    def _market_for_symbol(
        symbol: str,
        *,
        market: str | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
    ) -> str | None:
        if market_by_symbol is not None and symbol in market_by_symbol:
            return market_by_symbol[symbol]
        return market

    def _calendar(self) -> "MarketCalendarService":
        if self._market_calendar is None:
            from ..wiring.bootstrap import get_market_calendar_service

            try:
                self._market_calendar = get_market_calendar_service()
            except RuntimeError:
                # Scripts that never initialized runtime services.
                from .market_calendar_service import MarketCalendarService

                self._market_calendar = MarketCalendarService()
        return self._market_calendar

    def _calendar_markets(
        self,
        symbols: list[str],
        *,
        market: str | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
        fallback_by_symbol: Mapping[str, str] | None = None,
        active_markets: Mapping[str, str | None] | None = None,
    ) -> dict[str, str]:
        """Market whose calendar judges each symbol's freshness.

        The symbol's own market: explicit caller market, else its active
        universe market (``active_markets`` when the caller already looked it
        up), else ``fallback_by_symbol``, else US.
        """
        resolved: dict[str, str] = {}
        unresolved: list[str] = []
        for symbol in symbols:
            explicit = self._market_for_symbol(
                symbol, market=market, market_by_symbol=market_by_symbol
            )
            if explicit:
                resolved[symbol] = str(explicit).upper()
            else:
                unresolved.append(symbol)
        if unresolved:
            # ponytail: one indexed universe lookup per call; memoize per process
            # if per-symbol get_historical_data loops show up in profiles.
            universe = self._lookup_active_markets(unresolved) if active_markets is None else active_markets
            registered = _registered_instrument_markets()
            fallback = fallback_by_symbol or {}
            for symbol in unresolved:
                resolved[symbol] = str(
                    universe.get(symbol)
                    or registered.get(str(symbol).upper())
                    or fallback.get(symbol)
                    or "US"
                ).upper()
        return resolved

    def _lookup_active_markets(self, symbols: list[str]) -> dict[str, str | None]:
        """Every symbol's active universe market (None when it has none); {} when the lookup fails."""
        if not symbols:
            return {}
        try:
            found = self._active_market_by_symbol(symbols)
        except Exception:
            logger.debug("Universe market lookup failed; using fallback markets", exc_info=True)
            return {}
        return {symbol: found.get(symbol) for symbol in symbols}

    def _active_market_by_symbol(self, symbols: list[str]) -> dict[str, str | None]:
        if not symbols:
            return {}
        db = self._session_factory()
        try:
            return {
                row[0]: row[1]
                for row in db.query(StockUniverse.symbol, StockUniverse.market).filter(
                    StockUniverse.symbol.in_(symbols),
                    StockUniverse.active_filter(),
                ).all()
            }
        finally:
            db.close()

    def _store_batch_in_cache_for_market(
        self,
        batch_data: Dict[str, pd.DataFrame],
        *,
        also_store_db: bool,
        market: str | None,
        period: str | None = None,
    ) -> int:
        # Only a sub-2y fetch needs its period recorded; omitting the keyword
        # otherwise keeps test doubles without a ``period`` parameter working.
        kwargs: Dict[str, Any] = {"also_store_db": also_store_db}
        if PERIOD_DAYS.get(period, DEFAULT_PERIOD_DAYS) < DEFAULT_PERIOD_DAYS:
            kwargs["period"] = period
        return self.store_batch_in_cache(batch_data, market=market, **kwargs)

    @classmethod
    def _trim_to_period(cls, df: pd.DataFrame, period: str) -> pd.DataFrame:
        """Cut a Redis frame (up to RECENT_DAYS) to the window the DB tier returns.

        Relies on the ascending index the freshness check (``df.index[-1]``)
        already assumes; a binary search is several times cheaper than a mask.
        """
        days = _period_days(period)
        if days >= cls.RECENT_DAYS:
            return df
        cutoff = pd.Timestamp(
            datetime.now().date() - timedelta(days=days),
            tz=getattr(df.index, "tz", None),
        )
        start = df.index.searchsorted(cutoff)
        if start == 0:
            return df
        # .copy() releases the full block and keeps later column writes warning-free.
        trimmed = df.iloc[start:].copy()
        # The cut frame covers only this window, whatever the frame it came from claimed.
        trimmed.attrs = {**trimmed.attrs, _COVERAGE_ATTR: days}
        return trimmed

    @classmethod
    def _mark_coverage(
        cls,
        frame: pd.DataFrame,
        period: str | None,
        *,
        from_database: bool = False,
    ) -> pd.DataFrame:
        """Stamp a frame about to be cached with the window it was cut from.

        A database read vouches for its whole window. A provider fetch can return
        less than it was asked for, so it may lower the claim below the 2y that
        unstamped frames get (a 1y fetch) but never raise it (a 5y fetch).
        A stamp the frame already carries (it was read from the cache) is never
        raised either, so storing it again cannot widen what it claims.
        """
        claims = [frame.attrs.get(_COVERAGE_ATTR)]
        if period in PERIOD_DAYS:
            limit = cls.RECENT_DAYS if from_database else DEFAULT_PERIOD_DAYS
            claims.append(min(PERIOD_DAYS[period], limit))
        known = [days for days in claims if days is not None]
        if known:
            frame.attrs = {**frame.attrs, _COVERAGE_ATTR: min(known)}
        return frame

    @staticmethod
    def _covers_period(df: pd.DataFrame, period: str) -> bool:
        """Whether a Redis frame was cut from a window at least as long as ``period``."""
        # Unstamped frames (writers that do not know their period, and frames
        # stored before stamping existed) are trusted up to 2y, as before.
        return df.attrs.get(_COVERAGE_ATTR, DEFAULT_PERIOD_DAYS) >= _period_days(period)

    def get_many(
        self,
        symbols: list[str],
        period: str = "2y",
        market: str | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
        *,
        cache_only: bool = False,
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Get cached price data for multiple symbols using Redis pipeline.

        Uses chunked Redis pipeline operations (default 500 symbols/chunk)
        with a dedicated bulk connection pool (longer timeout) to avoid
        timeouts on large fetches. Per-chunk error handling ensures partial
        Redis failures degrade to DB fallback instead of total failure.

        IMPORTANT: Falls back to database for full historical data if Redis
        only has recent data (30 days) but caller needs more (e.g., 2y for Minervini).

        Args:
            symbols: List of stock ticker symbols
            period: Time period needed ("1y", "2y", "5y") - Redis hits are trimmed
                to it and the database fallback queries it, so both tiers return
                the same window
            market: Optional market for homogeneous batches.
            market_by_symbol: Optional per-symbol market map for mixed batches.
            cache_only: Never call a price provider. Symbols Redis cannot serve
                get whatever the database holds, however short or stale, or
                None. Manual scans set this; freshness is decided before the
                scan starts (``services/market_data_freshness.py``).

        Returns:
            Dict mapping symbols to their cached DataFrames (or None if not cached)
        """
        if not symbols:
            return {}

        now_et = get_eastern_now()
        # One universe lookup serves the calendar and the fallback's fetch gate.
        active_markets = self._lookup_active_markets([
            symbol for symbol in symbols
            if not self._market_for_symbol(symbol, market=market, market_by_symbol=market_by_symbol)
        ])
        calendar_markets = self._calendar_markets(
            symbols, market=market, market_by_symbol=market_by_symbol, active_markets=active_markets
        )
        expected_by_market = {
            calendar_market: self._get_expected_data_date(calendar_market)
            for calendar_market in set(calendar_markets.values())
        }

        if not self._redis_client:
            logger.info("Redis unavailable for bulk get - using database and batch-fetch fallback")
            return self._resolve_bulk_fallback(
                symbols,
                period=period,
                calendar_markets=calendar_markets,
                expected_by_market=expected_by_market,
                now_et=now_et,
                market=market,
                market_by_symbol=market_by_symbol,
                active_markets=active_markets,
                cache_only=cache_only,
            )

        try:
            # Use bulk Redis client with longer timeout for large pipeline operations
            bulk_client = get_bulk_redis_client() or self._redis_client
            chunk_size = getattr(settings, 'redis_pipeline_chunk_size', 500)

            # Parse results
            cached_data = {}
            redis_hits = []
            redis_misses = []
            insufficient_data = []
            stale_data = []
            stale_intraday_data = []
            fetch_meta_by_symbol: Dict[str, Optional[Dict]] = {}
            expected_redis_state: Dict[str, tuple[Any, Any]] = {}

            # Chunked pipeline: process symbols in batches to avoid timeout on huge responses
            total_chunks = (len(symbols) + chunk_size - 1) // chunk_size
            for chunk_idx in range(0, len(symbols), chunk_size):
                chunk_symbols = symbols[chunk_idx:chunk_idx + chunk_size]
                chunk_num = (chunk_idx // chunk_size) + 1

                key_counts: list[int] = []
                try:
                    pipeline = bulk_client.pipeline()
                    for symbol in chunk_symbols:
                        # Queue recent frame, canonical fetch_meta, and legacy cutover
                        # fetch_meta keys in one transactional pipeline so the frame
                        # and its freshness marker always come from the same snapshot
                        # without downloading DB-warmed frames twice.
                        keys = (
                            self._redis_recent_key(symbol),
                            self._redis_fetch_meta_key(symbol),
                            *self._legacy_fetch_meta_keys(symbol, calendar_markets[symbol]),
                        )
                        key_counts.append(len(keys))
                        for key in keys:
                            pipeline.get(key)
                    # One corrupted key (e.g. WRONGTYPE) must only miss its own symbol.
                    chunk_results = pipeline.execute(raise_on_error=False)
                except (redis.exceptions.TimeoutError, redis.exceptions.ConnectionError, OSError) as pipe_err:
                    logger.warning(
                        f"Redis pipeline chunk {chunk_num}/{total_chunks} failed ({len(chunk_symbols)} symbols): {pipe_err}"
                    )
                    # Mark all chunk symbols as cache miss — they'll flow into DB fallback
                    for symbol in chunk_symbols:
                        cached_data[symbol] = None
                        redis_misses.append(symbol)
                    continue

                chunk_hits = 0
                offset = 0
                partial_bars = self._partial_bar_markers(chunk_symbols)
                for symbol, count in zip(chunk_symbols, key_counts):
                    sym_raws = chunk_results[offset:offset + count]
                    offset += count
                    raw_recent = sym_raws[0] if sym_raws else None
                    raw_meta = sym_raws[1] if len(sym_raws) > 1 else None
                    if not isinstance(raw_recent, Exception) and not isinstance(raw_meta, Exception):
                        expected_redis_state[symbol] = (raw_recent, raw_meta)
                    raw_data = None if isinstance(raw_recent, Exception) else raw_recent
                    meta = self._fetch_metadata_from_raws(sym_raws[1:]) or partial_bars.get(symbol)
                    fetch_meta_by_symbol[symbol] = meta
                    if raw_data and not self._frame_matches_metadata(raw_data, meta):
                        raw_data = None  # frame and metadata came from different writes: fall back to DB
                    if raw_data:
                        try:
                            # A legacy (pickled) payload decodes to None: a miss.
                            df = normalize_price_frame(decode_frame(raw_data))
                            if df is None:
                                cached_data[symbol] = None
                                redis_misses.append(symbol)
                                continue

                            # Check if Redis data is sufficient for requested period:
                            # at least 200 days, cut from a window no shorter than the request
                            if len(df) >= _REDIS_FRAME_MIN_ROWS and self._covers_period(df, period):
                                # Check freshness using the pre-computed per-market expected session (B2 optimization)
                                last_date = df.index[-1]
                                if hasattr(last_date, 'date'):
                                    last_date = last_date.date()

                                calendar_market = calendar_markets[symbol]
                                expected_date = expected_by_market[calendar_market]
                                is_fresh = last_date >= expected_date if expected_date else False
                                meta_is_stale = self._is_fetch_metadata_stale(
                                    meta, market=calendar_market, now=now_et
                                )
                                if meta_is_stale:
                                    is_fresh = False
                                if is_fresh:
                                    cached_data[symbol] = self._trim_to_period(df, period)
                                    redis_hits.append(symbol)
                                    chunk_hits += 1
                                    logger.debug(f"Bulk cache HIT for {symbol} (Redis, {len(df)} days, fresh)")
                                else:
                                    cached_data[symbol] = None
                                    if meta_is_stale:
                                        stale_intraday_data.append(symbol)
                                        logger.debug(
                                            "Bulk cache HIT but STALE_INTRADAY for %s (Redis, last: %s)",
                                            symbol,
                                            last_date,
                                        )
                                    else:
                                        stale_data.append(symbol)
                                        logger.debug(
                                            f"Bulk cache HIT but STALE for {symbol} (Redis, last: {last_date})"
                                        )
                            else:
                                cached_data[symbol] = None
                                insufficient_data.append(symbol)
                                logger.debug(
                                    f"Bulk cache HIT but INSUFFICIENT for {symbol} "
                                    f"(Redis has {len(df)} days, need 200+ covering {period})"
                                )
                        except Exception as e:
                            logger.warning(f"Error deserializing {symbol}: {e}")
                            cached_data[symbol] = None
                            redis_misses.append(symbol)
                    else:
                        cached_data[symbol] = None
                        redis_misses.append(symbol)
                        logger.debug(f"Bulk cache MISS for {symbol} (Redis)")

                logger.info(
                    f"Redis pipeline chunk {chunk_num}/{total_chunks}: "
                    f"{chunk_hits} hits, {len(chunk_symbols) - chunk_hits} misses"
                )

            # Fallback to database for misses, insufficient data, and stale data
            needs_db_fallback = redis_misses + insufficient_data + stale_data + stale_intraday_data
            if needs_db_fallback:
                logger.info(
                    "Fetching %d symbols from database (Redis misses: %d, insufficient: %d, stale: %d, stale intraday: %d)",
                    len(needs_db_fallback),
                    len(redis_misses),
                    len(insufficient_data),
                    len(stale_data),
                    len(stale_intraday_data),
                )
                cached_data.update(
                    self._resolve_bulk_fallback(
                        needs_db_fallback,
                        period=period,
                        calendar_markets=calendar_markets,
                        expected_by_market=expected_by_market,
                        now_et=now_et,
                        fetch_meta_by_symbol=fetch_meta_by_symbol,
                        expected_redis_state=expected_redis_state,
                        market=market,
                        market_by_symbol=market_by_symbol,
                        active_markets=active_markets,
                        cache_only=cache_only,
                    )
                )

            logger.info(
                "Bulk fetched %d symbols: %d Redis hits, %d stale, %d stale intraday, %d insufficient, %d misses",
                len(symbols),
                len(redis_hits),
                len(stale_data),
                len(stale_intraday_data),
                len(insufficient_data),
                len(redis_misses),
            )

            return cached_data

        except Exception as e:
            logger.error(f"Error in bulk get: {e}", exc_info=True)
            return {symbol: None for symbol in symbols}

    def _resolve_bulk_fallback(
        self,
        symbols: list[str],
        *,
        period: str,
        calendar_markets: Dict[str, str],
        expected_by_market: Dict[str, Optional[date]],
        now_et: datetime,
        fetch_meta_by_symbol: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
        expected_redis_state: Optional[Mapping[str, tuple[Any, Any]]] = None,
        market: str | None = None,
        market_by_symbol: Dict[str, str | None] | None = None,
        active_markets: Mapping[str, str | None] | None = None,
        cache_only: bool = False,
    ) -> Dict[str, Optional[pd.DataFrame]]:
        """
        Resolve a multi-symbol cache miss via one DB query and one optional batch fetch.

        This keeps the non-Redis path efficient and reuses the same freshness logic
        as the Redis-assisted bulk path. With ``cache_only`` there is no fetch:
        see ``get_many``. ``active_markets`` holds symbols whose universe market
        ``get_many`` already looked up; only the others are queried.
        """
        if not symbols:
            return {}

        fetch_meta_by_symbol = dict(fetch_meta_by_symbol or {})
        # Symbols get_many never read from Redis: no cache client, or a failed chunk.
        fetch_meta_by_symbol.update(
            self._partial_bar_markers(s for s in symbols if s not in fetch_meta_by_symbol)
        )
        cached_data: Dict[str, Optional[pd.DataFrame]] = {}

        if cache_only:
            # A new listing has fewer than the loader's default 50 bars; the
            # scanner decides what is enough history, not the cache.
            db_results = self._get_many_from_database(symbols, period, minimum_rows=1)
        else:
            db_results = self._get_many_from_database(symbols, period)
        db_hits: Dict[str, pd.DataFrame] = {}
        yfinance_needed = []

        for symbol in symbols:
            df, last_date = db_results.get(symbol, (None, None))
            calendar_market = calendar_markets[symbol]
            expected_date = expected_by_market[calendar_market]
            is_fresh = (last_date >= expected_date) if (last_date and expected_date) else False
            if self._is_fetch_metadata_stale(
                fetch_meta_by_symbol.get(symbol), market=calendar_market, now=now_et
            ):
                is_fresh = False
            if df is not None and not df.empty and is_fresh:
                cached_data[symbol] = db_hits[symbol] = df
            else:
                yfinance_needed.append(symbol)

        logger.info("Database query: %d hits, %d need yfinance", len(db_hits), len(yfinance_needed))
        if db_hits and self._redis_client:
            # A warm copy of committed rows, not a provider fetch: no fetch metadata.
            # A read path, so a failed warm only costs the next read a DB query.
            try:
                if expected_redis_state is not None:
                    self._warm_frames_if_unchanged(
                        db_hits, period=period, expected_redis_state=expected_redis_state
                    )
                else:
                    self._pipeline_frames(db_hits, period=period, from_database=True)
            except Exception as exc:
                logger.error("Could not warm Redis with %d database hits: %s", len(db_hits), exc)

        if cache_only:
            for symbol in yfinance_needed:
                cached_data[symbol] = db_results.get(symbol, (None, None))[0]
            return cached_data

        if not yfinance_needed:
            return cached_data

        from .bulk_data_fetcher import BulkDataFetcher

        active_market_by_symbol = dict(active_markets or {})
        unknown = [symbol for symbol in yfinance_needed if symbol not in active_market_by_symbol]
        if unknown:
            found = self._active_market_by_symbol(unknown)
            active_market_by_symbol.update({symbol: found.get(symbol) for symbol in unknown})
        # Key-market instruments (e.g. ^HSI) are refreshed outside stock_universe;
        # without this a stale row for them would be served instead of refetched.
        registered = _registered_instrument_markets()
        for symbol in yfinance_needed:
            if not active_market_by_symbol.get(symbol):
                active_market_by_symbol[symbol] = registered.get(str(symbol).upper())

        inactive_symbols = [symbol for symbol in yfinance_needed if not active_market_by_symbol[symbol]]
        active_yfinance_needed = [symbol for symbol in yfinance_needed if active_market_by_symbol[symbol]]

        logger.info(
            "Batch fetching %d active symbols from market price providers (%d inactive skipped)",
            len(active_yfinance_needed),
            len(inactive_symbols),
        )

        if inactive_symbols:
            for symbol in inactive_symbols:
                df, _ = db_results.get(symbol, (None, None))
                cached_data[symbol] = df

        yfinance_success = 0
        yfinance_failed = 0

        if active_yfinance_needed:
            bulk_fetcher = BulkDataFetcher()
            bulk_results = {}
            market_groups: dict[str | None, list[str]] = {}
            for symbol in active_yfinance_needed:
                symbol_market = self._market_for_symbol(
                    symbol,
                    market=market,
                    market_by_symbol=market_by_symbol,
                )
                if symbol_market is None:
                    symbol_market = active_market_by_symbol.get(symbol)
                market_groups.setdefault(symbol_market, []).append(symbol)
            for group_market, market_symbols in market_groups.items():
                fetch_kwargs = {"period": period}
                if group_market is None:
                    fetch_kwargs["start_batch_size"] = getattr(
                        settings,
                        'price_cache_yfinance_batch_size',
                        100,
                    )
                else:
                    fetch_kwargs["market"] = group_market
                provider_results = bulk_fetcher.fetch_prices_in_batches(
                    market_symbols,
                    **fetch_kwargs,
                )
                bulk_results.update(provider_results)
            batch_to_store_by_market: dict[str | None, Dict[str, pd.DataFrame]] = {}
            for symbol, data in bulk_results.items():
                if not data.get('has_error') and data.get('price_data') is not None:
                    price_df = data['price_data']
                    cached_data[symbol] = price_df
                    yfinance_success += 1
                    symbol_market = self._market_for_symbol(
                        symbol,
                        market=market,
                        market_by_symbol=market_by_symbol,
                    )
                    if symbol_market is None:
                        symbol_market = active_market_by_symbol.get(symbol)
                    batch_to_store_by_market.setdefault(symbol_market, {})[symbol] = price_df
                else:
                    cached_data[symbol] = None
                    yfinance_failed += 1
            for group_market, batch_to_store in batch_to_store_by_market.items():
                # A read path: the fetched frames are already in cached_data, so
                # a failed write only means they are not cached for next time.
                try:
                    self._store_batch_in_cache_for_market(
                        batch_to_store,
                        also_store_db=True,
                        market=group_market,
                        period=period,
                    )
                except Exception as exc:
                    logger.error(
                        "Could not persist %d fetched price frames (%s): %s",
                        len(batch_to_store),
                        group_market or "US",
                        exc,
                    )

        logger.info("yfinance batch fetch complete: %d success, %d failed", yfinance_success, yfinance_failed)
        return cached_data

    # The invalidation methods accept ``market`` from callers written for
    # market-scoped keys; keys are per symbol, so it selects nothing.
    def invalidate_cache(self, symbol: str, market: str | None = None) -> None:
        """Invalidate cached price frame for one symbol while preserving ``fetch_meta``."""
        self.invalidate_symbols([symbol], include_fetch_meta=False)

    _LUA_DELETE_SYMBOLS_IF_UNCHANGED = """
    local per_symbol = tonumber(ARGV[1])
    local nil_sentinel = ARGV[2]
    local arg_stride = per_symbol + 1
    local cleared = 0
    local sym_idx = 0
    for i = 1, #KEYS, per_symbol do
        local arg_base = 2 + sym_idx * arg_stride
        local unchanged = true
        for j = 0, per_symbol - 1 do
            local cur = redis.call('GET', KEYS[i + j])
            local exp = ARGV[arg_base + 1 + j]
            if exp == nil_sentinel then
                if cur ~= false then
                    unchanged = false
                    break
                end
            elseif not cur or redis.sha1hex(cur) ~= exp then
                unchanged = false
                break
            end
        end
        if unchanged then
            for j = 0, per_symbol - 1 do
                redis.call('DEL', KEYS[i + j])
            end
            cleared = cleared + 1
        else
            local exp_lineage = ARGV[arg_base + per_symbol + 1]
            if exp_lineage ~= nil_sentinel then
                local cur_meta = redis.call('GET', KEYS[i + 1])
                if cur_meta ~= false then
                    local ok, parsed = pcall(cjson.decode, cur_meta)
                    if ok and type(parsed) == 'table' and parsed['delta_lineage'] == exp_lineage then
                        redis.call('DEL', KEYS[i])
                        cleared = cleared + 1
                    end
                end
            end
        end
        sym_idx = sym_idx + 1
    end
    return cleared
    """

    _LUA_DELETE_RECENT_IF_DELTA_LINEAGE = """
    local nil_sentinel = ARGV[1]
    local cleared = 0
    local sym_idx = 0
    for i = 1, #KEYS, 2 do
        local exp_recent = ARGV[2 + sym_idx * 2]
        local exp_lineage = ARGV[3 + sym_idx * 2]
        local evict = false
        local cur = redis.call('GET', KEYS[i])
        if exp_recent ~= nil_sentinel and cur and redis.sha1hex(cur) == exp_recent then
            evict = true
        elseif exp_lineage ~= nil_sentinel then
            local cur_meta = redis.call('GET', KEYS[i + 1])
            if cur_meta ~= false then
                local ok, parsed = pcall(cjson.decode, cur_meta)
                if ok and type(parsed) == 'table' and parsed['delta_lineage'] == exp_lineage then
                    evict = true
                end
            end
        end
        if evict then
            redis.call('DEL', KEYS[i])
            cleared = cleared + 1
        end
        sym_idx = sym_idx + 1
    end
    return cleared
    """

    @staticmethod
    def _meta_matches_delta_lineage(raw_meta: Any, expected_lineage: Optional[str]) -> bool:
        if not expected_lineage or not raw_meta or isinstance(raw_meta, Exception):
            return False
        try:
            decoded = raw_meta.decode("utf-8") if isinstance(raw_meta, bytes) else raw_meta
            if not isinstance(decoded, str):
                return False
            parsed = json.loads(decoded)
            return isinstance(parsed, dict) and parsed.get("delta_lineage") == expected_lineage
        except (UnicodeDecodeError, ValueError, TypeError):
            return False

    def _invalidation_keys_for_symbol(
        self, symbol: str, *, market: str | None = None
    ) -> tuple[str, ...]:
        return (
            self._redis_recent_key(symbol),
            self._redis_fetch_meta_key(symbol),
            *self._legacy_fetch_meta_keys(symbol, market),
        )

    def snapshot_symbol_keys(
        self, symbols: Iterable[str], *, market: str | None = None
    ) -> Optional[dict[str, Any]]:
        """Read current Redis values for ``symbols`` before a DB freshness check.

        Returns ``None`` when Redis is unavailable or the client does not
        support reads; raises on transient read errors so callers skip
        conditional invalidation rather than deleting blindly.
        """
        if not self._redis_client:
            return None
        if not hasattr(self._redis_client, "mget") and not hasattr(self._redis_client, "get"):
            return None
        symbols_list = list(symbols)
        if not symbols_list:
            return {}
        snapshot: dict[str, Any] = {}
        for chunk in self._pipeline_chunks(symbols_list):
            keys = [
                key
                for symbol in chunk
                for key in self._invalidation_keys_for_symbol(symbol, market=market)
            ]
            if hasattr(self._redis_client, "mget"):
                values = self._redis_client.mget(keys)
            else:
                values = [self._redis_client.get(key) for key in keys]
            for key, value in zip(keys, values):
                snapshot[key] = value
        return snapshot

    def invalidate_symbols_if_unchanged(
        self,
        symbols: Iterable[str],
        snapshot: Optional[Mapping[str, Any]],
        *,
        market: str | None = None,
    ) -> int:
        """Delete each symbol's Redis price keys only if unchanged since ``snapshot``.

        Prevents a bundle import from deleting a newer partial bar's frame or
        ``fetch_meta`` published by a concurrent full writer between the DB check
        and Redis invalidation, while still evicting ``recent``
        if a concurrent 7d delta merge recycled pre-bundle history from ``snapshot``.
        """
        if not self._redis_client:
            return 0
        if snapshot is None:
            return self.invalidate_symbols(symbols, market=market, include_fetch_meta=True)
        symbols_list = list(symbols)
        if not symbols_list:
            return 0
        per_symbol = len(self._invalidation_keys_for_symbol(symbols_list[0], market=market))
        cleared = 0
        try:
            if hasattr(self._redis_client, "register_script"):
                script = self._redis_client.register_script(self._LUA_DELETE_SYMBOLS_IF_UNCHANGED)
                for chunk in self._pipeline_chunks(symbols_list):
                    keys: list[str] = []
                    args: list[Any] = [per_symbol, _LUA_NIL]
                    for symbol in chunk:
                        sym_keys = self._invalidation_keys_for_symbol(symbol, market=market)
                        keys.extend(sym_keys)
                        for key in sym_keys:
                            val = snapshot.get(key)
                            args.append(_LUA_NIL if val is None else _redis_value_digest(val))
                        lineage = self._frame_lineage_token(
                            snapshot.get(sym_keys[0]), snapshot.get(sym_keys[1])
                        )
                        args.append(lineage or _LUA_NIL)
                    cleared += int(script(keys=keys, args=args) or 0)
            else:
                for symbol in symbols_list:
                    sym_keys = self._invalidation_keys_for_symbol(symbol, market=market)
                    if all(self._redis_client.get(k) == snapshot.get(k) for k in sym_keys):
                        self._redis_client.delete(*sym_keys)
                        cleared += 1
                    else:
                        lineage = self._frame_lineage_token(
                            snapshot.get(sym_keys[0]), snapshot.get(sym_keys[1])
                        )
                        if self._meta_matches_delta_lineage(
                            self._redis_client.get(sym_keys[1]), lineage
                        ):
                            self._redis_client.delete(sym_keys[0])
                            cleared += 1
        except Exception as exc:
            logger.error(
                "Conditionally invalidated %d of %d symbols' Redis price keys before a Redis error: %s",
                cleared,
                len(symbols_list),
                exc,
                exc_info=True,
            )
        return cleared

    def invalidate_delta_merged_frames_if_lineage_matches(
        self,
        symbols: Iterable[str],
        snapshot: Optional[Mapping[str, Any]],
        *,
        market: str | None = None,
    ) -> int:
        """Evict ``recent`` for pre-bundle frames on ``ahead`` symbols.

        Used for symbols that hold DB rows newer than the imported bundle:
        ``fetch_meta`` is never deleted (so any mid-session partial bar stays
        detectable as stale), while an unchanged pre-bundle ``recent`` frame or
        a delta-merged frame that recycled its pre-bundle historical prefix is
        cleared so in-flight delta CAS fails and the next read reloads repaired
        history from PostgreSQL.
        """
        if not self._redis_client or snapshot is None:
            return 0
        candidates: list[tuple[str, Any, Optional[str]]] = []
        for symbol in symbols:
            recent_key = self._redis_recent_key(symbol)
            meta_key = self._redis_fetch_meta_key(symbol)
            exp_recent = snapshot.get(recent_key)
            lineage = self._frame_lineage_token(exp_recent, snapshot.get(meta_key))
            if exp_recent is not None or lineage:
                candidates.append((symbol, exp_recent, lineage))
        if not candidates:
            return 0
        cleared = 0
        try:
            if hasattr(self._redis_client, "register_script"):
                script = self._redis_client.register_script(
                    self._LUA_DELETE_RECENT_IF_DELTA_LINEAGE
                )
                candidate_by_symbol = {
                    symbol: (exp_recent, lineage)
                    for symbol, exp_recent, lineage in candidates
                }
                for chunk in self._pipeline_chunks([s for s, _, _ in candidates]):
                    keys: list[str] = []
                    args: list[Any] = [_LUA_NIL]
                    for symbol in chunk:
                        exp_recent, lineage = candidate_by_symbol[symbol]
                        keys.extend(
                            (
                                self._redis_recent_key(symbol),
                                self._redis_fetch_meta_key(symbol),
                            )
                        )
                        args.append(
                            _LUA_NIL if exp_recent is None else _redis_value_digest(exp_recent)
                        )
                        args.append(lineage or _LUA_NIL)
                    cleared += int(script(keys=keys, args=args) or 0)
            else:
                for symbol, exp_recent, lineage in candidates:
                    recent_key = self._redis_recent_key(symbol)
                    meta_key = self._redis_fetch_meta_key(symbol)
                    if (
                        exp_recent is not None
                        and self._redis_client.get(recent_key) == exp_recent
                    ) or self._meta_matches_delta_lineage(
                        self._redis_client.get(meta_key), lineage
                    ):
                        self._redis_client.delete(recent_key)
                        cleared += 1
        except Exception as exc:
            logger.error(
                "Conditionally invalidated %d of %d delta-merged Redis price frames before a Redis error: %s",
                cleared,
                len(candidates),
                exc,
                exc_info=True,
            )
        return cleared

    def invalidate_symbols(
        self,
        symbols: Iterable[str],
        *,
        market: str | None = None,
        include_fetch_meta: bool = False,
    ) -> int:
        """Delete Redis price keys for ``symbols``.

        Ordinary invalidation keeps ``fetch_meta`` so partial intraday bars
        remain detectable as stale; pass ``include_fetch_meta=True`` only after
        verifying no newer partial row exists in the database.
        Returns the number of symbols cleared; a Redis error is logged and
        stops the remaining chunks.
        """
        symbols = list(symbols)
        self.retire_prior_volume(symbols)
        if not self._redis_client or not symbols:
            return 0
        cleared = 0
        try:
            for chunk in self._pipeline_chunks(symbols):
                keys_to_delete = []
                for symbol in chunk:
                    keys_to_delete.append(self._redis_recent_key(symbol))
                    if include_fetch_meta:
                        keys_to_delete.append(self._redis_fetch_meta_key(symbol))
                        keys_to_delete.extend(self._legacy_fetch_meta_keys(symbol, market))
                self._redis_client.delete(*keys_to_delete)
                cleared += len(chunk)
        except Exception as exc:
            logger.error(
                "Invalidated %d of %d symbols' Redis price keys before a Redis error: %s",
                cleared,
                len(symbols),
                exc,
                exc_info=True,
            )
        return cleared

    def get_cache_stats(self, symbol: str, market: str | None = None) -> Dict:
        """
        Get cache statistics for a symbol.

        Returns:
            Dict with cache info (last_update, cached_rows, etc.)
        """
        stats = {
            'symbol': symbol,
            'market': self._cache_policy.normalize_market(market),
            'redis_cached': False,
            'db_cached': False,
            'last_update': None,
            'cached_rows': 0
        }

        # Check Redis
        if self._redis_client:
            try:
                frame = decode_frame(self._redis_client.get(self._redis_recent_key(symbol)))
                if frame is not None and not frame.empty:
                    stats['redis_cached'] = True
                    stats['last_update'] = frame.index[-1].strftime('%Y-%m-%d')
            except Exception as e:
                logger.debug(f"Error checking Redis stats for {symbol}: {e}")

        # Check Database
        db = self._session_factory()
        try:
            count = db.query(StockPrice).filter(StockPrice.symbol == symbol).count()

            if count > 0:
                stats['db_cached'] = True
                stats['cached_rows'] = count

                # Get last date from DB
                last_record = db.query(StockPrice).filter(
                    StockPrice.symbol == symbol
                ).order_by(StockPrice.date.desc()).first()

                if last_record and not stats['last_update']:
                    stats['last_update'] = str(last_record.date)

        except Exception as e:
            logger.debug(f"Error checking DB stats for {symbol}: {e}")
        finally:
            db.close()

        return stats

    # Consecutive fetch failures (stock_universe.consecutive_fetch_failures)
    # before a no-data failure deactivates a symbol.
    SYMBOL_FAILURE_THRESHOLD = 5

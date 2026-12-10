"""Daily market-scoped price bundle export/import and GitHub sync helpers."""

from __future__ import annotations

import contextlib
import errno
import gzip
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from datetime import date, datetime, timedelta
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..config import settings
from ..models.app_settings import AppSetting
from ..models.stock import StockPrice
from ..models.stock_universe import StockUniverse
from .daily_price_bundle_contract import (
    DAILY_PRICE_BAR_PERIOD as _DAILY_PRICE_BAR_PERIOD,
    DAILY_PRICE_BUNDLE_SCHEMA_VERSION as _DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
    DAILY_PRICE_MANIFEST_SCHEMA_VERSION as _DAILY_PRICE_MANIFEST_SCHEMA_VERSION,
    DAILY_PRICE_RELEASE_TAG as _DAILY_PRICE_RELEASE_TAG,
    DAILY_PRICE_SUPPORTED_MARKETS as _DAILY_PRICE_SUPPORTED_MARKETS,
    REQUIRED_DAILY_PRICE_BUNDLE_KEYS,
    REQUIRED_DAILY_PRICE_MANIFEST_KEYS,
    DailyPriceBundleMetadata,
    bundle_metadata_from_payload,
    daily_price_sync_state_key,
    expected_bundle_metadata_from_manifest,
    latest_daily_price_manifest_name,
    normalize_daily_price_market,
)
from .daily_price_bundle_reader import (
    iter_daily_price_bundle_rows,
    read_daily_price_bundle_metadata,
)
from .github_release_sync_service import GitHubReleaseSyncService
from .market_calendar_service import MarketCalendarService
from .price_row_normalization import stock_price_row_from_ohlcv
from .static_market_coverage_policy import MAX_NEVER_PRICED_COVERAGE_SHARE
from .stock_price_persistence import persist_stock_price_mappings

if TYPE_CHECKING:
    from .price_cache_service import PriceCacheService

logger = logging.getLogger(__name__)


class _Sha256Writer:
    """Binary sink that hashes every byte on its way to ``raw``."""

    def __init__(self, raw: BinaryIO) -> None:
        self.raw = raw
        self.digest = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self.digest.update(data)
        return self.raw.write(data)

    def flush(self) -> None:
        self.raw.flush()


class DailyPriceBundleService:
    """Export, import, and sync durable market-scoped daily price bundles."""

    DAILY_PRICE_BUNDLE_SCHEMA_VERSION = _DAILY_PRICE_BUNDLE_SCHEMA_VERSION
    DAILY_PRICE_MANIFEST_SCHEMA_VERSION = _DAILY_PRICE_MANIFEST_SCHEMA_VERSION
    DAILY_PRICE_RELEASE_TAG = _DAILY_PRICE_RELEASE_TAG
    DAILY_PRICE_BAR_PERIOD = _DAILY_PRICE_BAR_PERIOD
    DAILY_PRICE_SUPPORTED_MARKETS: tuple[str, ...] = _DAILY_PRICE_SUPPORTED_MARKETS
    DAILY_PRICE_IMPORT_CHUNK_SIZE = 100
    DAILY_PRICE_EXPORT_CHUNK_SIZE = 500
    SYNC_STATE_CATEGORY = "github_sync"

    def __init__(
        self,
        *,
        market_calendar: MarketCalendarService | None = None,
    ) -> None:
        self.market_calendar = market_calendar or MarketCalendarService()

    @classmethod
    def normalize_market(cls, market: str) -> str:
        return normalize_daily_price_market(market)

    @classmethod
    def latest_manifest_name_for_market(cls, market: str) -> str:
        return latest_daily_price_manifest_name(market)

    @classmethod
    def sync_state_key(cls, market: str) -> str:
        return daily_price_sync_state_key(market)

    @staticmethod
    def _write_bundle_atomically(
        path: Path, header: dict[str, Any], rows_json: Iterable[str]
    ) -> str:
        """Write ``header`` keys, then ``"rows"``, through a sibling temp file.

        The temp file is fsynced and swapped in with ``os.replace``, so ``path``
        holds either its previous bytes or the whole new bundle. Returns the
        SHA-256 of the written bytes.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temp_path.open("xb") as raw:
                sink = _Sha256Writer(raw)
                compressor = (
                    gzip.GzipFile(fileobj=sink, mode="wb")
                    if path.suffix == ".gz"
                    else contextlib.nullcontext(sink)
                )
                with compressor as stream:
                    stream.write(
                        (json.dumps(header, sort_keys=True)[:-1] + ', "rows": [').encode()
                    )
                    for index, row_json in enumerate(rows_json):
                        stream.write(((", " if index else "") + row_json).encode())
                    stream.write(b"]}")
                raw.flush()
                os.fsync(raw.fileno())
            os.replace(temp_path, path)
            unsupported_dir_fsync_errnos = {
                errno.EINVAL,
                errno.EBADF,
                errno.EROFS,
                errno.EACCES,
                errno.EPERM,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
            }
            try:
                dir_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError as exc:
                if exc.errno not in unsupported_dir_fsync_errnos:
                    raise
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
        return sink.digest.hexdigest()

    @staticmethod
    def _read_bundle_payload(path: Path) -> dict[str, Any]:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                return json.load(handle)
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _read_bundle_metadata(path: Path) -> dict[str, Any]:
        return read_daily_price_bundle_metadata(path)

    @staticmethod
    def _iter_bundle_rows(path: Path, *, metadata_out: dict[str, Any] | None = None):
        return iter_daily_price_bundle_rows(path, metadata_out=metadata_out)

    @staticmethod
    def _parse_as_of_date(value: str | None) -> date:
        if not value:
            raise ValueError("Daily price bundle manifest is missing as_of_date")
        return date.fromisoformat(str(value))

    def _validate_manifest_freshness(self, manifest: dict[str, Any]) -> tuple[bool, str | None]:
        market = self.normalize_market(str(manifest.get("market") or ""))
        as_of_date = self._parse_as_of_date(str(manifest.get("as_of_date") or ""))
        expected_session = self.market_calendar.last_completed_trading_day(market)
        if str(manifest.get("bar_period") or "") != self.DAILY_PRICE_BAR_PERIOD:
            raise ValueError(
                f"Daily price manifest bar_period must be {self.DAILY_PRICE_BAR_PERIOD!r}"
            )
        if as_of_date != expected_session:
            return (
                True,
                f"Daily price bundle as_of_date {as_of_date.isoformat()} is behind expected "
                f"session {expected_session.isoformat()}",
            )
        max_age_days = max(int(settings.github_daily_price_max_age_days or 0), 0)
        if max_age_days and (date.today() - as_of_date).days > max_age_days:
            return (
                True,
                f"Daily price bundle is older than the configured max age of {max_age_days} day(s)",
            )
        return False, None

    @classmethod
    def bundle_metadata_from_payload(
        cls,
        payload: dict[str, Any],
    ) -> DailyPriceBundleMetadata:
        return bundle_metadata_from_payload(payload)

    @classmethod
    def expected_bundle_metadata_from_manifest(
        cls,
        manifest: dict[str, Any],
    ) -> DailyPriceBundleMetadata:
        return expected_bundle_metadata_from_manifest(manifest)

    @staticmethod
    def _bundle_price_mapping(price: dict[str, Any]) -> dict[str, Any]:
        return {
            "Open": price.get("open"),
            "High": price.get("high"),
            "Low": price.get("low"),
            "Close": price.get("close"),
            "Adj Close": price.get("adj_close"),
            "Volume": price.get("volume"),
        }

    def get_import_state(self, db: Session, market: str) -> dict[str, Any] | None:
        setting = (
            db.query(AppSetting)
            .filter(AppSetting.key == self.sync_state_key(market))
            .first()
        )
        if setting is None:
            return None
        try:
            return json.loads(setting.value)
        except json.JSONDecodeError:
            return None

    def _upsert_import_state(
        self,
        db: Session,
        *,
        market: str,
        source_revision: str,
        as_of_date: str,
        symbol_count: int,
        bar_period: str,
        commit: bool = True,
    ) -> dict[str, Any]:
        payload = {
            "market": self.normalize_market(market),
            "source_revision": source_revision,
            "as_of_date": as_of_date,
            "symbol_count": int(symbol_count),
            "bar_period": bar_period,
            "imported_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        }
        setting = (
            db.query(AppSetting)
            .filter(AppSetting.key == self.sync_state_key(market))
            .first()
        )
        if setting is None:
            setting = AppSetting(
                key=self.sync_state_key(market),
                category=self.SYNC_STATE_CATEGORY,
                description="Latest imported GitHub daily price bundle metadata",
                value=json.dumps(payload, sort_keys=True),
            )
            db.add(setting)
        else:
            setting.value = json.dumps(payload, sort_keys=True)
            setting.category = self.SYNC_STATE_CATEGORY
            setting.description = "Latest imported GitHub daily price bundle metadata"
        if commit:
            db.commit()
        else:
            db.flush()
        return payload

    def _persist_bundle_price_batch(
        self,
        db: Session,
        batch_rows: dict[str, list[dict[str, Any]]],
    ) -> dict[str, int]:
        if not batch_rows:
            return {"inserted": 0, "updated": 0}

        price_rows_by_symbol: dict[str, list[dict[str, Any]]] = {}

        for symbol, prices in batch_rows.items():
            normalized_rows: list[dict[str, Any]] = []
            for price_index, price in enumerate(prices, start=1):
                if not isinstance(price, dict):
                    raise ValueError(
                        f"Daily price bundle prices for {symbol} must contain objects "
                        f"(row {price_index})"
                    )
                row_date = date.fromisoformat(str(price.get("date") or ""))
                price_row = stock_price_row_from_ohlcv(
                    symbol=symbol,
                    row_date=row_date,
                    row=self._bundle_price_mapping(price),
                )
                if price_row is None:
                    raise ValueError(
                        f"Daily price bundle prices for {symbol} contain invalid OHLCV "
                        f"(row {price_index})"
                    )
                normalized_rows.append(price_row)
            if normalized_rows:
                price_rows_by_symbol[symbol] = normalized_rows

        if not price_rows_by_symbol:
            return {"inserted": 0, "updated": 0}

        return persist_stock_price_mappings(
            db,
            price_rows_by_symbol,
            chunk_size=self.DAILY_PRICE_IMPORT_CHUNK_SIZE,
        )

    def _symbols_without_rows_after(
        self, db: Session, max_imported_by_symbol: dict[str, date]
    ) -> list[str]:
        """Symbols whose newest stored row the bundle covered.

        A stored row past a symbol's newest imported date came from a later
        fetch, possibly a mid-session partial bar whose Redis fetch metadata
        is the only sign it is partial.
        """
        ordered = sorted(max_imported_by_symbol)
        ahead: set[str] = set()
        for start in range(0, len(ordered), 500):
            chunk = ordered[start:start + 500]
            for symbol, latest_date in (
                db.query(StockPrice.symbol, func.max(StockPrice.date))
                .filter(StockPrice.symbol.in_(chunk))
                .group_by(StockPrice.symbol)
            ):
                if latest_date is not None and latest_date > max_imported_by_symbol[symbol]:
                    ahead.add(symbol)
        return [symbol for symbol in ordered if symbol not in ahead]

    def _export_chunks(self, symbols: list[str]) -> Iterator[list[str]]:
        size = self.DAILY_PRICE_EXPORT_CHUNK_SIZE
        for start in range(0, len(symbols), size):
            yield symbols[start:start + size]

    @staticmethod
    def _bundle_price_from_bar(bar: tuple[Any, ...]) -> dict[str, Any] | None:
        symbol, row_date, open_, high, low, close, adj_close, volume = bar
        row = stock_price_row_from_ohlcv(
            symbol=symbol,
            row_date=row_date,
            row={
                "Open": open_,
                "High": high,
                "Low": low,
                "Close": close,
                "Adj Close": adj_close,
                "Volume": volume,
            },
        )
        if row is None:
            return None
        return {
            "date": row_date.isoformat(),
            "open": row["open"],
            "high": row["high"],
            "low": row["low"],
            "close": row["close"],
            "adj_close": row["adj_close"],
            "volume": row["volume"],
        }

    def _bundle_rows_json(
        self,
        db: Session,
        row_count_by_symbol: dict[str, int],
        latest_by_symbol: dict[str, date],
        exchange_by_symbol: dict[str, str | None],
        bar_filter: tuple[Any, ...],
    ) -> Iterator[str]:
        """Yield each symbol's bundle row as JSON, one symbol chunk in memory at a time.

        Raises when a symbol's bar count or latest bar date no longer matches
        the summary the header was built from (a concurrent write), so the
        header never lies about its rows or coverage.
        """
        for chunk_symbols in self._export_chunks(sorted(row_count_by_symbol)):
            bars = (
                db.query(
                    StockPrice.symbol,
                    StockPrice.date,
                    StockPrice.open,
                    StockPrice.high,
                    StockPrice.low,
                    StockPrice.close,
                    StockPrice.adj_close,
                    StockPrice.volume,
                )
                .filter(StockPrice.symbol.in_(chunk_symbols), *bar_filter)
                .order_by(StockPrice.symbol.asc(), StockPrice.date.asc())
            )
            row_json_by_symbol: dict[str, str] = {}
            summary_by_symbol: dict[str, tuple[int, str | None]] = {}
            for symbol, symbol_bars in groupby(bars, key=itemgetter(0)):
                prices = [
                    price
                    for price in map(self._bundle_price_from_bar, symbol_bars)
                    if price is not None
                ]
                summary_by_symbol[symbol] = (
                    len(prices),
                    prices[-1]["date"] if prices else None,
                )
                row_json_by_symbol[symbol] = json.dumps(
                    {"exchange": exchange_by_symbol[symbol], "prices": prices, "symbol": symbol},
                    sort_keys=True,
                )
            if summary_by_symbol != {
                symbol: (row_count_by_symbol[symbol], latest_by_symbol[symbol].isoformat())
                for symbol in chunk_symbols
            }:
                raise ValueError(
                    "stock_prices changed while exporting the daily price bundle; "
                    "rerun the export"
                )
            for symbol in chunk_symbols:
                yield row_json_by_symbol[symbol]

    def export_daily_price_bundle(
        self,
        db: Session,
        *,
        market: str,
        output_path: Path,
        bundle_asset_name: str,
        latest_manifest_path: Path | None = None,
        as_of_date: date | None = None,
        symbols: list[str] | tuple[str, ...] | None = None,
        require_complete: bool = False,
        allow_stale_complete: bool = False,
        min_symbol_coverage: float | None = None,
    ) -> dict[str, Any]:
        bundle_market = self.normalize_market(market)
        bundle_as_of_date = as_of_date or self.market_calendar.last_completed_trading_day(bundle_market)
        start_date = bundle_as_of_date - timedelta(days=730)
        coverage_floor = 1.0 if min_symbol_coverage is None else float(min_symbol_coverage)
        if not math.isfinite(coverage_floor) or coverage_floor < 0 or coverage_floor > 1:
            raise ValueError("min_symbol_coverage must be between 0 and 1")
        selected_symbols = None
        if symbols is not None:
            selected_symbols = sorted({str(symbol or "").strip().upper() for symbol in symbols if str(symbol or "").strip()})
            if not selected_symbols:
                raise ValueError("symbols must contain at least one symbol when provided")

        active_query = (
            db.query(StockUniverse.symbol, StockUniverse.exchange)
            .filter(
                StockUniverse.active_filter(),
                StockUniverse.market == bundle_market,
            )
        )
        if selected_symbols is not None:
            active_query = active_query.filter(StockUniverse.symbol.in_(selected_symbols))
        exchange_by_symbol = dict(active_query.order_by(StockUniverse.symbol.asc()).all())
        if not exchange_by_symbol:
            raise ValueError(f"No active universe rows found for market {bundle_market}")

        all_symbols = list(exchange_by_symbol)
        bar_filter = (
            StockPrice.date >= start_date,
            StockPrice.date <= bundle_as_of_date,
            # x - x = 0 fails for NULL, NaN and infinity, the OHLC rows
            # stock_price_row_from_ohlcv drops.
            *(
                column - column == 0
                for column in (StockPrice.open, StockPrice.high, StockPrice.low, StockPrice.close)
            ),
        )
        row_count_by_symbol: dict[str, int] = {}
        latest_by_symbol: dict[str, date] = {}
        for chunk_symbols in self._export_chunks(all_symbols):
            for symbol, row_count, latest_date in (
                db.query(StockPrice.symbol, func.count(), func.max(StockPrice.date))
                .filter(StockPrice.symbol.in_(chunk_symbols), *bar_filter)
                .group_by(StockPrice.symbol)
            ):
                row_count_by_symbol[symbol] = row_count
                latest_by_symbol[symbol] = latest_date

        missing_price_symbols = [
            symbol for symbol in all_symbols if symbol not in latest_by_symbol
        ]
        stale_symbols = [
            symbol for symbol in all_symbols
            if symbol in latest_by_symbol and latest_by_symbol[symbol] < bundle_as_of_date
        ]
        missing_symbols = (
            missing_price_symbols
            if allow_stale_complete
            else [*missing_price_symbols, *stale_symbols]
        )
        covered_symbol_count = len(all_symbols) - len(missing_symbols)
        # Like the Market RS gate (which also drops dormant symbols): symbols
        # with no stored rows at all through the as-of date (CN's long-delisted
        # codes) leave the denominator while they stay under the cap. Rows that
        # are invalid or older than the export window still count as priced.
        stored_symbols: set[str] = set()
        for chunk_symbols in self._export_chunks(missing_price_symbols):
            stored_symbols.update(
                symbol
                for (symbol,) in db.query(StockPrice.symbol)
                .filter(
                    StockPrice.symbol.in_(chunk_symbols),
                    StockPrice.date <= bundle_as_of_date,
                )
                .distinct()
            )
        never_priced_symbols = [
            symbol for symbol in missing_price_symbols if symbol not in stored_symbols
        ]
        never_priced_excluded = (
            len(never_priced_symbols)
            <= MAX_NEVER_PRICED_COVERAGE_SHARE * len(all_symbols)
        )
        coverage_symbol_count = len(all_symbols) - (
            len(never_priced_symbols) if never_priced_excluded else 0
        )
        symbol_coverage = (
            covered_symbol_count / coverage_symbol_count
            if coverage_symbol_count
            else 1.0
        )
        if require_complete and missing_symbols:
            if min_symbol_coverage is None or coverage_floor >= 1.0:
                preview = ", ".join(missing_symbols[:10])
                raise ValueError(
                    f"Missing {len(missing_symbols)} {bundle_market} symbols from daily price bundle "
                    f"as of {bundle_as_of_date.isoformat()}: {preview}"
                )
            if symbol_coverage < coverage_floor:
                preview = ", ".join(missing_symbols[:10])
                raise ValueError(
                    f"Daily price bundle coverage {symbol_coverage:.2%} is below required "
                    f"{coverage_floor:.2%} for {bundle_market} as of "
                    f"{bundle_as_of_date.isoformat()}; missing {len(missing_symbols)} "
                    f"symbols: {preview}"
                )
        if not row_count_by_symbol:
            raise ValueError(f"No {bundle_market} stock_prices rows were available to export")

        source_revision = f"daily_prices_{bundle_market.lower()}:{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
        coverage_summary = {
            "symbol_universe_count": len(all_symbols),
            "covered_symbol_count": covered_symbol_count,
            "symbol_coverage": round(symbol_coverage, 6),
            "min_symbol_coverage": coverage_floor if min_symbol_coverage is not None else None,
            "never_priced_symbol_count": len(never_priced_symbols),
        }
        header = {
            "schema_version": self.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
            "market": bundle_market,
            "generated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
            "as_of_date": bundle_as_of_date.isoformat(),
            "source_revision": source_revision,
            "bar_period": self.DAILY_PRICE_BAR_PERIOD,
            "symbol_count": len(row_count_by_symbol),
            "missing_symbol_count": len(missing_price_symbols),
            "stale_symbol_count": len(stale_symbols),
            "allow_stale_complete": bool(allow_stale_complete),
            **coverage_summary,
        }
        sha256 = self._write_bundle_atomically(
            output_path,
            header,
            self._bundle_rows_json(
                db,
                row_count_by_symbol,
                latest_by_symbol,
                exchange_by_symbol,
                bar_filter,
            ),
        )
        manifest = {
            "schema_version": self.DAILY_PRICE_MANIFEST_SCHEMA_VERSION,
            "market": bundle_market,
            "generated_at": header["generated_at"],
            "as_of_date": header["as_of_date"],
            "source_revision": source_revision,
            "bundle_asset_name": bundle_asset_name,
            "sha256": sha256,
            "bar_period": self.DAILY_PRICE_BAR_PERIOD,
            "symbol_count": len(row_count_by_symbol),
            "missing_symbol_count": len(missing_price_symbols),
            "stale_symbol_count": len(stale_symbols),
            "allow_stale_complete": bool(allow_stale_complete),
            **coverage_summary,
        }
        if latest_manifest_path is not None:
            latest_manifest_path.write_text(
                json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

        return {
            "bundle_path": str(output_path),
            "manifest_path": str(latest_manifest_path) if latest_manifest_path is not None else None,
            "bundle_asset_name": bundle_asset_name,
            "sha256": sha256,
            "source_revision": source_revision,
            "market": bundle_market,
            "as_of_date": header["as_of_date"],
            "bar_period": self.DAILY_PRICE_BAR_PERIOD,
            "symbol_count": len(row_count_by_symbol),
            "missing_symbol_count": len(missing_price_symbols),
            "stale_symbol_count": len(stale_symbols),
            "allow_stale_complete": bool(allow_stale_complete),
            **coverage_summary,
            "rows": sum(row_count_by_symbol.values()),
        }

    def import_daily_price_bundle(
        self,
        db: Session,
        *,
        input_path: Path,
        warm_redis_symbols: int | None = None,
        expected_metadata: DailyPriceBundleMetadata | None = None,
        checkpoint: bool = False,
        price_cache: PriceCacheService | None = None,
    ) -> dict[str, Any]:
        """Import a bundle's rows in one transaction.

        ``checkpoint`` imports a static price checkpoint: each symbol's stored
        rows from its first bundle date onward are replaced (the latest-row
        update policy would keep superseded split-adjusted history), and the
        completed daily-import state is left untouched.

        After the commit, ``price_cache`` drops the imported symbols' Redis
        frames and fetch metadata. Otherwise readers keep serving the prior
        frame, and an intraday fetch metadata from a mid-session fetch makes
        them reject the committed closes too.
        """
        _ = warm_redis_symbols
        payload: dict[str, Any] = {}
        batch_rows: dict[str, list[dict[str, Any]]] = {}
        seen_symbols: set[str] = set()
        max_imported_date_by_symbol: dict[str, date] = {}
        imported_symbols = 0
        imported_rows = 0

        def validated_metadata() -> DailyPriceBundleMetadata:
            metadata = self.bundle_metadata_from_payload(payload)
            metadata.assert_matches_manifest(expected_metadata)
            return metadata

        def flush_batch() -> None:
            if not batch_rows:
                return
            if checkpoint:
                for symbol, prices in batch_rows.items():
                    first_date = min(
                        date.fromisoformat(str(price.get("date") or ""))
                        for price in prices
                        if isinstance(price, dict)
                    )
                    db.query(StockPrice).filter(
                        StockPrice.symbol == symbol,
                        StockPrice.date >= first_date,
                    ).delete(synchronize_session=False)
            self._persist_bundle_price_batch(db, dict(batch_rows))
            for symbol, prices in batch_rows.items():
                max_imported_date_by_symbol[symbol] = max(
                    date.fromisoformat(str(price.get("date") or ""))
                    for price in prices
                    if isinstance(price, dict)
                )
            batch_rows.clear()

        try:
            for row in self._iter_bundle_rows(input_path, metadata_out=payload):
                # Header-first bundles fail on bad metadata before any row is written;
                # legacy bundles with keys after "rows" validate once fully read.
                if not seen_symbols and payload.keys() >= REQUIRED_DAILY_PRICE_BUNDLE_KEYS:
                    validated_metadata()
                symbol = str(row.get("symbol") or "").strip().upper()
                prices = row.get("prices")
                if not symbol:
                    raise ValueError("Daily price bundle row is missing symbol")
                if not isinstance(prices, list):
                    raise ValueError(
                        f"Daily price bundle prices for {symbol or '<unknown>'} must be a list"
                    )
                if not prices:
                    raise ValueError(f"Daily price bundle prices for {symbol} must not be empty")
                if symbol in seen_symbols:
                    raise ValueError(f"Daily price bundle contains duplicate symbol {symbol}")
                seen_symbols.add(symbol)
                batch_rows[symbol] = prices
                imported_symbols += 1
                imported_rows += len(prices)
                if len(batch_rows) >= self.DAILY_PRICE_IMPORT_CHUNK_SIZE:
                    flush_batch()
            flush_batch()
            bundle_metadata = validated_metadata()
            if imported_symbols != bundle_metadata.symbol_count:
                raise ValueError(
                    "Daily price bundle imported symbol count "
                    f"{imported_symbols} does not match manifest symbol_count "
                    f"{bundle_metadata.symbol_count}"
                )

            if not checkpoint:
                self._upsert_import_state(
                    db,
                    market=bundle_metadata.market,
                    source_revision=bundle_metadata.source_revision,
                    as_of_date=bundle_metadata.as_of_date.isoformat(),
                    symbol_count=bundle_metadata.symbol_count,
                    bar_period=bundle_metadata.bar_period,
                    commit=False,
                )
            # Snapshot Redis keys BEFORE commit so any concurrent live price
            # writer that commits a same-date partial bar and updates Redis
            # after our commit will differ from the snapshot and stay intact.
            redis_snapshot: dict[str, Any] | None = None
            snapshot_failed = False
            if price_cache is not None:
                try:
                    redis_snapshot = price_cache.snapshot_symbol_keys(
                        max_imported_date_by_symbol,
                        market=bundle_metadata.market,
                    )
                except Exception as exc:
                    snapshot_failed = True
                    logger.warning(
                        "Pre-commit Redis snapshot failed for %s bundle; skipping invalidation: %s",
                        bundle_metadata.market,
                        exc,
                    )
            db.commit()
        except Exception:
            db.rollback()
            raise

        if price_cache is not None:
            # Unlike the frames, prior volume needs no snapshot: a new version
            # only costs the next scan a database read.
            try:
                price_cache.retire_prior_volume(max_imported_date_by_symbol)
            except Exception as exc:
                logger.warning(
                    "Post-commit prior-volume retire failed for %s bundle: %s",
                    bundle_metadata.market,
                    exc,
                )

        if price_cache is not None and not snapshot_failed:
            try:
                eligible = self._symbols_without_rows_after(db, max_imported_date_by_symbol)
                eligible_set = set(eligible)
                ahead = [
                    symbol
                    for symbol in sorted(max_imported_date_by_symbol)
                    if symbol not in eligible_set
                ]
                # Close the read-only guard transaction before Redis I/O so the
                # caller's session is neither aborted nor held idle in transaction.
                db.rollback()
                price_cache.invalidate_symbols_if_unchanged(
                    eligible,
                    redis_snapshot,
                    market=bundle_metadata.market,
                )
                if (
                    ahead
                    and redis_snapshot is not None
                    and hasattr(price_cache, "invalidate_delta_merged_frames_if_lineage_matches")
                ):
                    price_cache.invalidate_delta_merged_frames_if_lineage_matches(
                        ahead,
                        redis_snapshot,
                        market=bundle_metadata.market,
                    )
            except Exception as exc:
                try:
                    db.rollback()
                except Exception:
                    pass
                logger.warning(
                    "Post-commit Redis price cache invalidation failed for %s bundle: %s",
                    bundle_metadata.market,
                    exc,
                )

        # Bundles currently ship 2y bars. Avoid overwriting the standard 5y Redis
        # cache entries with truncated history during import.
        redis_warmed_symbols = 0

        return {
            "market": bundle_metadata.market,
            "as_of_date": bundle_metadata.as_of_date.isoformat(),
            "source_revision": bundle_metadata.source_revision,
            "bar_period": bundle_metadata.bar_period,
            "symbol_count": bundle_metadata.symbol_count,
            "imported_symbols": imported_symbols,
            "imported_rows": imported_rows,
            "redis_warmed_symbols": redis_warmed_symbols,
        }

    def sync_from_github(
        self,
        db: Session,
        *,
        market: str,
        warm_redis_symbols: int | None = None,
        allow_stale: bool = False,
        reimport: bool = False,
        github_sync_service: GitHubReleaseSyncService | None = None,
        price_cache: PriceCacheService | None = None,
    ) -> dict[str, Any]:
        """Import the latest daily bundle unless its revision is already imported.

        The import state is written in the same transaction as the rows, so a
        matching revision means a completed import and is skipped even when
        the bundle is stale. ``reimport`` bypasses only that skip, to repair
        missing or invalid local rows; manifest and bundle validation still run.
        """
        normalized_market = str(market or "").strip().upper()
        if normalized_market not in self.DAILY_PRICE_SUPPORTED_MARKETS:
            return {
                "status": "unsupported_market",
                "market": normalized_market,
                "source": "github",
            }

        sync_service = github_sync_service or GitHubReleaseSyncService(
            api_base=settings.github_data_api_base
        )
        import_state = self.get_import_state(db, normalized_market) or {}
        download_dir = Path(tempfile.mkdtemp(prefix=f"daily-price-{normalized_market.lower()}-"))
        sync_result = sync_service.fetch_latest_bundle(
            repository_full_name=settings.github_data_repository,
            release_tag=settings.github_daily_price_release_tag or self.DAILY_PRICE_RELEASE_TAG,
            manifest_asset_name=self.latest_manifest_name_for_market(normalized_market),
            source_mode=settings.market_data_source_mode,
            current_revision=None if reimport else import_state.get("source_revision"),
            expected_manifest_schema=self.DAILY_PRICE_MANIFEST_SCHEMA_VERSION,
            required_manifest_keys=REQUIRED_DAILY_PRICE_MANIFEST_KEYS,
            stale_validator=self._validate_manifest_freshness,
            allow_stale=allow_stale,
            reuse_completed_stale_revision=True,
            github_token=settings.github_data_token,
            request_timeout_seconds=settings.github_data_timeout_seconds,
            output_dir=download_dir,
        )
        sync_result["source"] = "github"
        sync_result["market"] = normalized_market
        bundle_path = sync_result.get("bundle_path")
        manifest = sync_result.get("manifest")
        if isinstance(manifest, dict):
            manifest_market_raw = str(manifest.get("market") or "").strip()
            try:
                manifest_market = self.normalize_market(manifest_market_raw)
            except ValueError as exc:
                if bundle_path:
                    Path(str(bundle_path)).unlink(missing_ok=True)
                shutil.rmtree(download_dir, ignore_errors=True)
                return {
                    **sync_result,
                    "status": "invalid_manifest",
                    "error": str(exc),
                }
            if manifest_market != normalized_market:
                if bundle_path:
                    Path(str(bundle_path)).unlink(missing_ok=True)
                shutil.rmtree(download_dir, ignore_errors=True)
                return {
                    **sync_result,
                    "status": "invalid_manifest",
                    "error": (
                        f"Daily price manifest market {manifest_market!r} "
                        f"does not match requested market {normalized_market!r}"
                    ),
                }
            sync_result.setdefault("as_of_date", manifest.get("as_of_date"))
            sync_result.setdefault("bar_period", manifest.get("bar_period"))
            sync_result.setdefault("symbol_count", manifest.get("symbol_count"))

        if sync_result.get("status") != "success":
            shutil.rmtree(download_dir, ignore_errors=True)
            return sync_result

        try:
            import_stats = self.import_daily_price_bundle(
                db,
                input_path=Path(str(bundle_path)),
                warm_redis_symbols=warm_redis_symbols,
                expected_metadata=(
                    self.expected_bundle_metadata_from_manifest(manifest)
                    if isinstance(manifest, dict)
                    else None
                ),
                price_cache=price_cache,
            )
        finally:
            if bundle_path:
                Path(str(bundle_path)).unlink(missing_ok=True)
            shutil.rmtree(download_dir, ignore_errors=True)

        return {
            **sync_result,
            **import_stats,
        }

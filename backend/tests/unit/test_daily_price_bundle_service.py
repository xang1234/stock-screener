from __future__ import annotations

import gzip
import hashlib
import json
from datetime import date
from unittest.mock import MagicMock

import pytest
import redis
from sqlalchemy import event

from app.models.app_settings import AppSetting
from app.models.stock import StockPrice
from app.services.daily_price_bundle_reader import read_daily_price_bundle_metadata
from app.services.daily_price_bundle_service import DailyPriceBundleService
from app.services.price_cache_service import PriceCacheService

from .daily_price_bundle_test_helpers import (
    bundle_price as _bundle_price,
    make_session as _make_session,
    price_row as _price_row,
    stock_row as _stock_row,
)


def _make_service(session_factory):
    _ = session_factory
    return DailyPriceBundleService()


def test_daily_price_bundle_round_trips_and_preserves_other_market_rows(tmp_path):
    export_session_factory = _make_session()
    export_db = export_session_factory()
    export_db.add_all(
        [
            _stock_row("AAPL", "US", "NASDAQ", 1000.0),
            _stock_row("MSFT", "US", "NASDAQ", 900.0),
            _stock_row("0700.HK", "HK", "XHKG", 800.0),
            _price_row("AAPL", date(2026, 4, 17), 100.0),
            _price_row("AAPL", date(2026, 4, 18), 101.0),
            _price_row("MSFT", date(2026, 4, 18), 202.0),
            _price_row("0700.HK", date(2026, 4, 18), 300.0),
        ]
    )
    export_db.commit()

    service = _make_service(export_session_factory)
    bundle_path = tmp_path / "daily-price-us-20260418.json.gz"
    manifest_path = tmp_path / "daily-price-latest-us.json"

    export_stats = service.export_daily_price_bundle(
        export_db,
        market="US",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=manifest_path,
        as_of_date=date(2026, 4, 18),
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert export_stats["market"] == "US"
    assert export_stats["bar_period"] == "2y"
    assert export_stats["symbol_count"] == 2
    assert manifest["market"] == "US"
    assert manifest["bar_period"] == "2y"
    assert manifest["symbol_count"] == 2

    import_session_factory = _make_session()
    import_db = import_session_factory()
    import_db.add_all(
        [
            _stock_row("AAPL", "US", "NASDAQ", 1000.0),
            _stock_row("MSFT", "US", "NASDAQ", 900.0),
            _stock_row("0700.HK", "HK", "XHKG", 800.0),
            _price_row("0700.HK", date(2026, 4, 18), 300.0),
        ]
    )
    import_db.commit()

    import_service = _make_service(import_session_factory)
    import_stats = import_service.import_daily_price_bundle(
        import_db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )

    assert import_stats["market"] == "US"
    assert import_stats["imported_symbols"] == 2
    assert import_stats["imported_rows"] == 3
    assert import_db.query(StockPrice).filter(StockPrice.symbol == "0700.HK").count() == 1
    assert import_db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 2
    assert import_db.query(StockPrice).filter(StockPrice.symbol == "MSFT").count() == 1

    sync_state = import_db.query(AppSetting).filter(
        AppSetting.key == import_service.sync_state_key("US")
    ).one()
    sync_payload = json.loads(sync_state.value)
    assert sync_payload["market"] == "US"
    assert sync_payload["as_of_date"] == "2026-04-18"
    assert sync_payload["bar_period"] == "2y"

    row_count_before = import_db.query(StockPrice).count()
    import_service.import_daily_price_bundle(
        import_db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )
    assert import_db.query(StockPrice).count() == row_count_before

    export_db.close()
    import_db.close()


def test_export_daily_price_bundle_filters_legacy_invalid_ohlc_rows(tmp_path):
    export_session_factory = _make_session()
    export_db = export_session_factory()
    export_db.add_all(
        [
            _stock_row("AAPL", "US", "NASDAQ", 1000.0),
            StockPrice(
                symbol="AAPL",
                date=date(2026, 4, 17),
                open=None,
                high=101.0,
                low=99.0,
                close=100.0,
                adj_close=100.0,
                volume=1_000_000,
            ),
            _price_row("AAPL", date(2026, 4, 18), 101.0),
        ]
    )
    export_db.commit()

    service = _make_service(export_session_factory)
    bundle_path = tmp_path / "daily-price-us-20260418.json.gz"

    stats = service.export_daily_price_bundle(
        export_db,
        market="US",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        as_of_date=date(2026, 4, 18),
    )
    payload = service._read_bundle_payload(bundle_path)

    assert stats["symbol_count"] == 1
    assert stats["rows"] == 1
    assert [price["date"] for price in payload["rows"][0]["prices"]] == [
        "2026-04-18"
    ]

    import_session_factory = _make_session()
    import_db = import_session_factory()
    import_db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    import_db.commit()

    import_stats = service.import_daily_price_bundle(import_db, input_path=bundle_path)

    assert import_stats["imported_symbols"] == 1
    assert import_stats["imported_rows"] == 1
    export_db.close()
    import_db.close()


def test_export_daily_price_bundle_can_filter_to_shard_symbols(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add_all(
        [
            _stock_row("000001.SZ", "CN", "SZSE", 1000.0),
            _stock_row("000002.SZ", "CN", "SZSE", 900.0),
            _stock_row("600000.SS", "CN", "SSE", 800.0),
            _price_row("000001.SZ", date(2026, 5, 8), 10.0),
            _price_row("000002.SZ", date(2026, 5, 8), 20.0),
            _price_row("600000.SS", date(2026, 5, 8), 30.0),
        ]
    )
    db.commit()

    service = _make_service(session_factory)
    bundle_path = tmp_path / "daily-price-cn-20260508-shard-2-of-2.json.gz"
    manifest_path = tmp_path / "daily-price-cn-20260508-shard-2-of-2.manifest.json"

    stats = service.export_daily_price_bundle(
        db,
        market="CN",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=manifest_path,
        as_of_date=date(2026, 5, 8),
        symbols=["000002.SZ", "600000.SS"],
    )

    payload = service._read_bundle_payload(bundle_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert stats["market"] == "CN"
    assert stats["symbol_count"] == 2
    assert [row["symbol"] for row in payload["rows"]] == ["000002.SZ", "600000.SS"]
    assert manifest["symbol_count"] == 2

    db.close()


def test_export_daily_price_bundle_can_require_complete_symbol_coverage(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add_all(
        [
            _stock_row("000001.SZ", "CN", "SZSE", 1000.0),
            _stock_row("000002.SZ", "CN", "SZSE", 900.0),
            _price_row("000001.SZ", date(2026, 5, 8), 10.0),
            _price_row("000002.SZ", date(2026, 5, 7), 20.0),
        ]
    )
    db.commit()

    service = _make_service(session_factory)

    with pytest.raises(ValueError, match="Missing 1 CN symbols"):
        service.export_daily_price_bundle(
            db,
            market="CN",
            output_path=tmp_path / "daily-price-cn-20260508.json.gz",
            bundle_asset_name="daily-price-cn-20260508.json.gz",
            latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
            as_of_date=date(2026, 5, 8),
            require_complete=True,
        )

    db.close()


def test_export_daily_price_bundle_can_allow_stale_rows_when_complete_required(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add_all(
        [
            _stock_row("000001.SZ", "CN", "SZSE", 1000.0),
            _stock_row("000004.SZ", "CN", "SZSE", 900.0),
            _price_row("000001.SZ", date(2026, 5, 8), 10.0),
            _price_row("000004.SZ", date(2026, 4, 27), 20.0),
        ]
    )
    db.commit()

    service = _make_service(session_factory)
    bundle_path = tmp_path / "daily-price-cn-20260508.json.gz"

    stats = service.export_daily_price_bundle(
        db,
        market="CN",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
        as_of_date=date(2026, 5, 8),
        require_complete=True,
        allow_stale_complete=True,
    )

    payload = service._read_bundle_payload(bundle_path)

    assert stats["symbol_count"] == 2
    assert stats["stale_symbol_count"] == 1
    assert [row["symbol"] for row in payload["rows"]] == ["000001.SZ", "000004.SZ"]

    db.close()


def test_export_daily_price_bundle_allows_missing_rows_at_coverage_threshold(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    symbols = [f"00000{index}.SZ" for index in range(10)]
    db.add_all(
        [_stock_row(symbol, "CN", "SZSE", 1000.0 - index) for index, symbol in enumerate(symbols)]
        + [
            _price_row(symbol, date(2026, 5, 8), 10.0 + index)
            for index, symbol in enumerate(symbols[:-1])
        ]
        + [_price_row(symbols[-1], date(2026, 5, 7), 10.0)]
    )
    db.commit()

    service = _make_service(session_factory)
    bundle_path = tmp_path / "daily-price-cn-20260508.json.gz"
    manifest_path = tmp_path / "daily-price-latest-cn.json"

    stats = service.export_daily_price_bundle(
        db,
        market="CN",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=manifest_path,
        as_of_date=date(2026, 5, 8),
        require_complete=True,
        min_symbol_coverage=0.9,
    )

    payload = service._read_bundle_payload(bundle_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert stats["symbol_universe_count"] == 10
    assert stats["covered_symbol_count"] == 9
    assert stats["symbol_coverage"] == 0.9
    assert stats["min_symbol_coverage"] == 0.9
    assert payload["symbol_coverage"] == 0.9
    assert manifest["symbol_coverage"] == 0.9

    db.close()


def test_export_daily_price_bundle_leaves_never_priced_symbols_out_of_coverage(tmp_path):
    # CN lists long-delisted codes that never get a price row (~5% on
    # 2026-12-04); they must not push a 93%-current market under 90%.
    session_factory = _make_session()
    db = session_factory()
    symbols = [f"{index:06d}.SZ" for index in range(100)]
    db.add_all(
        [_stock_row(symbol, "CN", "SZSE", 1000.0 - index) for index, symbol in enumerate(symbols)]
        + [_price_row(symbol, date(2026, 5, 8), 10.0) for symbol in symbols[:86]]
        + [_price_row(symbol, date(2026, 5, 7), 10.0) for symbol in symbols[86:94]]
    )
    db.commit()

    service = _make_service(session_factory)
    bundle_path = tmp_path / "daily-price-cn-20260508.json.gz"

    stats = service.export_daily_price_bundle(
        db,
        market="CN",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
        as_of_date=date(2026, 5, 8),
        require_complete=True,
        min_symbol_coverage=0.9,
    )

    # 86 of 94 priced symbols, not 86 of 100.
    assert stats["symbol_coverage"] == round(86 / 94, 6)
    assert stats["never_priced_symbol_count"] == 6

    db.close()


def test_export_daily_price_bundle_counts_symbols_with_history_outside_the_window(
    tmp_path,
):
    # Rows older than the 730-day export window still mean the symbol was
    # priced: it stays in the denominator as missing.
    session_factory = _make_session()
    db = session_factory()
    symbols = [f"{index:06d}.SZ" for index in range(100)]
    db.add_all(
        [_stock_row(symbol, "CN", "SZSE", 1000.0 - index) for index, symbol in enumerate(symbols)]
        + [_price_row(symbol, date(2026, 5, 8), 10.0) for symbol in symbols[:86]]
        + [_price_row(symbol, date(2026, 5, 7), 10.0) for symbol in symbols[86:94]]
        + [_price_row(symbol, date(2023, 1, 9), 10.0) for symbol in symbols[94:]]
    )
    db.commit()

    service = _make_service(session_factory)

    with pytest.raises(ValueError, match="coverage 86.00% is below required 90.00%"):
        service.export_daily_price_bundle(
            db,
            market="CN",
            output_path=tmp_path / "daily-price-cn-20260508.json.gz",
            bundle_asset_name="daily-price-cn-20260508.json.gz",
            latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
            as_of_date=date(2026, 5, 8),
            require_complete=True,
            min_symbol_coverage=0.9,
        )

    db.close()


def test_export_daily_price_bundle_fails_below_coverage_threshold(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    symbols = [f"00000{index}.SZ" for index in range(10)]
    db.add_all(
        [_stock_row(symbol, "CN", "SZSE", 1000.0 - index) for index, symbol in enumerate(symbols)]
        + [
            _price_row(symbol, date(2026, 5, 8), 10.0 + index)
            for index, symbol in enumerate(symbols[:8])
        ]
    )
    db.commit()

    service = _make_service(session_factory)

    with pytest.raises(ValueError, match="coverage 80.00% is below required 90.00%"):
        service.export_daily_price_bundle(
            db,
            market="CN",
            output_path=tmp_path / "daily-price-cn-20260508.json.gz",
            bundle_asset_name="daily-price-cn-20260508.json.gz",
            latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
            as_of_date=date(2026, 5, 8),
            require_complete=True,
            allow_stale_complete=True,
            min_symbol_coverage=0.9,
        )

    db.close()


def test_export_daily_price_bundle_rejects_non_finite_coverage_threshold(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add_all(
        [
            _stock_row("000001.SZ", "CN", "SZSE", 1000.0),
            _price_row("000001.SZ", date(2026, 5, 8), 10.0),
        ]
    )
    db.commit()

    service = _make_service(session_factory)

    with pytest.raises(ValueError, match="min_symbol_coverage must be between 0 and 1"):
        service.export_daily_price_bundle(
            db,
            market="CN",
            output_path=tmp_path / "daily-price-cn-20260508.json.gz",
            bundle_asset_name="daily-price-cn-20260508.json.gz",
            latest_manifest_path=tmp_path / "daily-price-latest-cn.json",
            as_of_date=date(2026, 5, 8),
            min_symbol_coverage=float("nan"),
        )

    db.close()


def test_import_daily_price_bundle_skips_redis_warm_for_two_year_bundle(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.commit()

    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "generated_at": "2026-04-18T12:00:00Z",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [
                    {
                        "symbol": "AAPL",
                        "prices": [
                            {
                                "date": "2026-04-18",
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 100.5,
                                "adj_close": 100.0,
                                "volume": 1_000_000,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = service.import_daily_price_bundle(
        db,
        input_path=bundle_path,
        warm_redis_symbols=1,
    )

    assert result["redis_warmed_symbols"] == 0
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 1
    db.close()


class _DictRedis:
    def __init__(self, values):
        self.values = dict(values)

    def get(self, key):
        return self.values.get(key)

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)


class _DownRedis:
    def delete(self, *_keys):
        raise redis.exceptions.ConnectionError("redis down")


def _write_hk_bundle(service, path):
    path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "HK",
                "generated_at": "2026-04-17T12:00:00Z",
                "as_of_date": "2026-04-17",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_hk:20260417120000",
                "symbol_count": 1,
                "rows": [{"symbol": "0700.HK", "prices": [_bundle_price(day="2026-04-17")]}],
            }
        ),
        encoding="utf-8",
    )


def test_import_daily_price_bundle_drops_stale_redis_keys_of_imported_symbols(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    # A mid-session fetch left an intraday fetch_meta and the prior frame.
    stale = {
        f"price:{symbol}:{part}": b"stale"
        for symbol in ("0700.HK", "0005.HK")
        for part in ("recent", "last_update", "fetch_meta")
    }
    redis_client = _DictRedis(stale)
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    # Readers now fall through to the committed closes; 0005.HK was not imported.
    assert sorted(redis_client.values) == sorted(key for key in stale if ":0005.HK:" in key)
    db.close()


def test_import_daily_price_bundle_keeps_keys_flagging_a_newer_partial_bar(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    # A mid-session fetch stored a partial bar for the session after the
    # bundle's as_of_date; its fetch_meta is the only sign the row is partial.
    db.add(_price_row("0700.HK", date(2026, 4, 20), 305.0))
    db.commit()
    stale = {f"price:0700.HK:{part}": b"partial" for part in ("recent", "fetch_meta")}
    redis_client = _DictRedis(stale)
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    # Pre-bundle recent frame is evicted so repaired history is reloaded from DB,
    # while fetch_meta stays intact so the newer partial bar stays detectable as stale.
    assert redis_client.values == {"price:0700.HK:fetch_meta": b"partial"}
    db.close()


def test_import_daily_price_bundle_keeps_keys_when_symbol_bars_lag_bundle_as_of_date(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    # Local DB already holds Friday's partial bar flagged by Redis fetch_meta,
    # while the Friday bundle only carries Thursday's bar for this symbol.
    db.add(_price_row("0700.HK", date(2026, 4, 17), 305.0))
    db.commit()
    stale = {f"price:0700.HK:{part}": b"partial" for part in ("recent", "fetch_meta")}
    redis_client = _DictRedis(stale)
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-hk-lagging.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "HK",
                "generated_at": "2026-04-17T12:00:00Z",
                "as_of_date": "2026-04-17",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_hk:20260417120000",
                "symbol_count": 1,
                "rows": [{"symbol": "0700.HK", "prices": [_bundle_price(day="2026-04-16")]}],
            }
        ),
        encoding="utf-8",
    )

    service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    assert redis_client.values == {"price:0700.HK:fetch_meta": b"partial"}
    db.close()


def test_import_daily_price_bundle_survives_post_commit_invalidation_error(monkeypatch, tmp_path):
    session_factory = _make_session()
    db = session_factory()
    price_cache = PriceCacheService(redis_client=_DictRedis({}), session_factory=session_factory)
    service = DailyPriceBundleService()
    monkeypatch.setattr(
        service,
        "_symbols_without_rows_after",
        MagicMock(side_effect=RuntimeError("db connection dropped")),
    )
    rollback_spy = MagicMock(wraps=db.rollback)
    monkeypatch.setattr(db, "rollback", rollback_spy)
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    result = service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    assert result["imported_symbols"] == 1
    assert rollback_spy.call_count >= 1
    assert db.query(StockPrice).filter(StockPrice.symbol == "0700.HK").count() == 1
    db.close()


def test_import_daily_price_bundle_skips_invalidation_when_concurrent_writer_updates_redis(
    monkeypatch, tmp_path
):
    session_factory = _make_session()
    db = session_factory()
    old_keys = {f"price:0700.HK:{part}": b"old" for part in ("recent", "fetch_meta")}
    redis_client = _DictRedis(old_keys)
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    service = DailyPriceBundleService()
    original_guard = service._symbols_without_rows_after

    def guard_with_concurrent_writer(session, max_imported_by_symbol):
        eligible = original_guard(session, max_imported_by_symbol)
        # Concurrent intraday writer publishes a newer partial bar marker after the DB check.
        redis_client.values["price:0700.HK:recent"] = b"new-partial-frame"
        redis_client.values["price:0700.HK:fetch_meta"] = b"new-partial-meta"
        return eligible

    monkeypatch.setattr(service, "_symbols_without_rows_after", guard_with_concurrent_writer)
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    assert redis_client.values == {
        "price:0700.HK:recent": b"new-partial-frame",
        "price:0700.HK:fetch_meta": b"new-partial-meta",
    }
    db.close()


def test_import_daily_price_bundle_preserves_same_date_partial_written_right_after_commit(
    monkeypatch, tmp_path
):
    session_factory = _make_session()
    db = session_factory()
    old_keys = {f"price:0700.HK:{part}": b"pre-commit-meta" for part in ("recent", "fetch_meta")}
    redis_client = _DictRedis(old_keys)
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=session_factory)
    service = DailyPriceBundleService()
    original_commit = db.commit

    def commit_then_concurrent_same_date_write():
        original_commit()
        # Concurrent live writer commits a same-date partial bar and updates Redis right after db.commit().
        redis_client.values["price:0700.HK:recent"] = b"post-commit-partial-frame"
        redis_client.values["price:0700.HK:fetch_meta"] = b"post-commit-partial-meta"

    monkeypatch.setattr(db, "commit", commit_then_concurrent_same_date_write)
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    assert redis_client.values == {
        "price:0700.HK:recent": b"post-commit-partial-frame",
        "price:0700.HK:fetch_meta": b"post-commit-partial-meta",
    }
    db.close()


def test_invalidate_cache_preserves_fetch_meta():
    redis_client = _DictRedis({
        "price:AAPL:recent": b"frame",
        "price:AAPL:last_update": b"2026-04-17",
        "price:AAPL:fetch_meta": b"partial-meta",
    })
    price_cache = PriceCacheService(redis_client=redis_client, session_factory=_make_session())

    price_cache.invalidate_cache("AAPL", market="US")

    assert redis_client.values == {"price:AAPL:fetch_meta": b"partial-meta"}


def test_price_cache_conditional_invalidation_lua_on_real_redis():
    import os
    import shutil
    import subprocess
    import tempfile
    import time

    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")
    with tempfile.TemporaryDirectory(prefix="redis-", dir="/tmp") as socket_dir:
        socket_path = os.path.join(socket_dir, "r.sock")
        server = subprocess.Popen(
            [
                "redis-server",
                "--port", "0",
                "--unixsocket", socket_path,
                "--unixsocketperm", "700",
                "--save", "",
                "--appendonly", "no",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            conn = redis.Redis(unix_socket_path=socket_path)
            ready = False
            for _ in range(50):
                if server.poll() is not None:
                    raise RuntimeError(f"redis-server exited early with code {server.returncode}")
                try:
                    if conn.ping():
                        ready = True
                        break
                except redis.ConnectionError:
                    time.sleep(0.1)
            assert ready, "redis-server did not become ready on Unix socket"

            price_cache = PriceCacheService(redis_client=conn, session_factory=_make_session())
            # 0005.HK: stale and unchanged -> must be deleted.
            # 0700.HK: stale at snapshot, then updated concurrently -> must be preserved.
            # 0941.HK: absent at snapshot, then newly written concurrently -> must be preserved.
            conn.set("price:0005.HK:recent", b"old-frame")
            conn.set("price:0005.HK:fetch_meta", b"old-meta")
            conn.set("price:0700.HK:recent", b"old-frame")
            conn.set("price:0700.HK:fetch_meta", b"old-meta")

            snapshot = price_cache.snapshot_symbol_keys(
                ["0005.HK", "0700.HK", "0941.HK"], market="HK"
            )
            conn.set("price:0700.HK:fetch_meta", b"new-partial-meta")
            conn.set("price:0941.HK:fetch_meta", b"brand-new-partial-meta")

            cleared = price_cache.invalidate_symbols_if_unchanged(
                ["0005.HK", "0700.HK", "0941.HK"], snapshot, market="HK"
            )

            assert cleared == 1
            assert conn.get("price:0005.HK:recent") is None
            assert conn.get("price:0005.HK:fetch_meta") is None
            assert conn.get("price:0700.HK:recent") == b"old-frame"
            assert conn.get("price:0700.HK:fetch_meta") == b"new-partial-meta"
            assert conn.get("price:0941.HK:fetch_meta") == b"brand-new-partial-meta"
        finally:
            server.terminate()
            server.wait()


def test_import_daily_price_bundle_keeps_committed_rows_when_redis_is_down(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    price_cache = PriceCacheService(redis_client=_DownRedis(), session_factory=session_factory)
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-hk.json"
    _write_hk_bundle(service, bundle_path)

    result = service.import_daily_price_bundle(db, input_path=bundle_path, price_cache=price_cache)

    assert result["imported_symbols"] == 1
    db.rollback()
    assert db.query(StockPrice).filter(StockPrice.symbol == "0700.HK").count() == 1
    db.close()


def test_import_daily_price_bundle_streams_rows_without_full_payload_read(
    monkeypatch,
    tmp_path,
):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.commit()

    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "symbol": "AAPL",
                        "prices": [
                            {
                                "date": "2026-04-18",
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 100.5,
                                "adj_close": 100.0,
                                "volume": 1_000_000,
                            }
                        ],
                    }
                ],
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        service,
        "_read_bundle_payload",
        MagicMock(side_effect=AssertionError("full payload read")),
    )

    result = service.import_daily_price_bundle(
        db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )

    assert result["imported_symbols"] == 1
    assert result["imported_rows"] == 1
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 1
    service._read_bundle_payload.assert_not_called()
    db.close()


def test_import_daily_price_bundle_repairs_existing_historical_adjusted_closes(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.add(
        StockPrice(
            symbol="AAPL",
            date=date(2026, 4, 17),
            open=90.0,
            high=91.0,
            low=89.0,
            close=90.5,
            adj_close=None,
            volume=500_000,
        )
    )
    db.commit()

    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [
                    {
                        "symbol": "AAPL",
                        "prices": [
                            {
                                "date": "2026-04-17",
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 100.5,
                                "adj_close": 100.0,
                                "volume": 1_000_000,
                            },
                            {
                                "date": "2026-04-18",
                                "open": 110.0,
                                "high": 111.0,
                                "low": 109.0,
                                "close": 110.5,
                                "adj_close": 110.0,
                                "volume": 1_100_000,
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = service.import_daily_price_bundle(
        db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )

    historical = db.query(StockPrice).filter(
        StockPrice.symbol == "AAPL",
        StockPrice.date == date(2026, 4, 17),
    ).one()
    latest = db.query(StockPrice).filter(
        StockPrice.symbol == "AAPL",
        StockPrice.date == date(2026, 4, 18),
    ).one()
    assert result["imported_rows"] == 2
    assert historical.adj_close == 100.0
    assert latest.adj_close == 110.0
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 2
    db.close()


def test_import_daily_price_bundle_repairs_existing_historical_invalid_ohlc(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.add(
        StockPrice(
            symbol="AAPL",
            date=date(2026, 4, 17),
            open=None,
            high=91.0,
            low=89.0,
            close=90.5,
            adj_close=90.0,
            volume=500_000,
        )
    )
    db.commit()

    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [
                    {
                        "symbol": "AAPL",
                        "prices": [
                            {
                                "date": "2026-04-17",
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 100.5,
                                "adj_close": 100.0,
                                "volume": 1_000_000,
                            },
                            {
                                "date": "2026-04-18",
                                "open": 110.0,
                                "high": 111.0,
                                "low": 109.0,
                                "close": 110.5,
                                "adj_close": 110.0,
                                "volume": 1_100_000,
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = service.import_daily_price_bundle(
        db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )

    historical = db.query(StockPrice).filter(
        StockPrice.symbol == "AAPL",
        StockPrice.date == date(2026, 4, 17),
    ).one()
    assert result["imported_rows"] == 2
    assert historical.open == 100.0
    assert historical.high == 101.0
    assert historical.low == 99.0
    assert historical.close == 100.5
    assert historical.adj_close == 100.0
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 2
    db.close()


def test_import_daily_price_bundle_flushes_streamed_rows_in_bounded_chunks(
    monkeypatch,
    tmp_path,
):
    session_factory = _make_session()
    db = session_factory()
    symbol_count = 205
    db.add_all(
        [
            _stock_row(f"T{index:04d}", "US", "NYSE", 1000.0 - index)
            for index in range(symbol_count)
        ]
    )
    db.commit()

    service = DailyPriceBundleService()
    persist_spy = MagicMock(wraps=service._persist_bundle_price_batch)
    monkeypatch.setattr(service, "_persist_bundle_price_batch", persist_spy)
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": symbol_count,
                "rows": [
                    {
                        "symbol": f"T{index:04d}",
                        "prices": [
                            {
                                "date": "2026-04-18",
                                "open": float(index),
                                "high": float(index + 1),
                                "low": float(index - 1),
                                "close": float(index) + 0.5,
                                "adj_close": float(index),
                                "volume": 1_000_000 + index,
                            }
                        ],
                    }
                    for index in range(symbol_count)
                ],
            }
        ),
        encoding="utf-8",
    )

    result = service.import_daily_price_bundle(
        db,
        input_path=bundle_path,
        warm_redis_symbols=0,
    )

    assert result["imported_symbols"] == symbol_count
    assert result["imported_rows"] == symbol_count
    assert persist_spy.call_count == 3
    chunk_sizes = [
        len(call.args[1])
        for call in persist_spy.call_args_list
    ]
    assert chunk_sizes == [100, 100, 5]
    db.close()


@pytest.mark.parametrize(
    ("symbol_count", "rows", "chunk_size", "error_match"),
    [
        pytest.param(1, [42], None, "row 1 must be an object", id="malformed_streamed_row"),
        pytest.param(
            1,
            [
                {
                    "symbol": "AAPL",
                    "prices": [
                        {
                            "date": "2026-04-18",
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": None,
                            "adj_close": 100.0,
                            "volume": 1_000_000,
                        }
                    ],
                }
            ],
            None,
            "invalid OHLCV",
            id="invalid_ohlcv",
        ),
        pytest.param(
            2,
            [
                {"symbol": "AAPL", "prices": [_bundle_price()]},
                {"symbol": "aapl", "prices": [_bundle_price(day="2026-04-19")]},
            ],
            1,
            "duplicate symbol AAPL",
            id="duplicate_symbols",
        ),
        pytest.param(
            2,
            [{"symbol": "AAPL", "prices": [_bundle_price()]}],
            None,
            "does not match manifest symbol_count 2",
            id="symbol_count_mismatch",
        ),
    ],
)
def test_import_daily_price_bundle_rejects_invalid_bundle_and_rolls_back(
    monkeypatch, tmp_path, symbol_count, rows, chunk_size, error_match
):
    session_factory = _make_session()
    db = session_factory()
    service = DailyPriceBundleService()
    monkeypatch.setattr(service, "DAILY_PRICE_IMPORT_CHUNK_SIZE", chunk_size or service.DAILY_PRICE_IMPORT_CHUNK_SIZE)
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": symbol_count,
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=error_match):
        service.import_daily_price_bundle(
            db,
            input_path=bundle_path,
            warm_redis_symbols=0,
        )

    assert db.query(AppSetting).count() == 0
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 0
    db.close()


def test_import_daily_price_bundle_rolls_back_state_on_persist_error(
    monkeypatch,
    tmp_path,
):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.commit()

    service = DailyPriceBundleService()
    monkeypatch.setattr(
        service,
        "_persist_bundle_price_batch",
        MagicMock(side_effect=RuntimeError("db failed")),
    )
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [
                    {
                        "symbol": "AAPL",
                        "prices": [
                            {
                                "date": "2026-04-18",
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 100.5,
                                "adj_close": 100.0,
                                "volume": 1_000_000,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="db failed"):
        service.import_daily_price_bundle(
            db,
            input_path=bundle_path,
            warm_redis_symbols=0,
        )

    assert db.query(AppSetting).count() == 0
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 0
    db.close()


def _write_aapl_bundle(service, path, prices):
    path.write_text(
        json.dumps(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [{"symbol": "AAPL", "prices": prices}],
            }
        ),
        encoding="utf-8",
    )


def _seed_old_scale_aapl(db, service):
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    # 04-01 predates the checkpoint; 04-16/04-17 hold pre-split adj closes.
    for day in (date(2026, 4, 1), date(2026, 4, 16), date(2026, 4, 17)):
        db.add(_price_row("AAPL", day, 200.0))
    service._upsert_import_state(
        db,
        market="US",
        source_revision="daily_prices_us:seed",
        as_of_date="2026-04-15",
        symbol_count=1,
        bar_period=service.DAILY_PRICE_BAR_PERIOD,
    )


def test_checkpoint_import_replaces_history_without_recording_import_state(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    service = DailyPriceBundleService()
    _seed_old_scale_aapl(db, service)
    bundle_path = tmp_path / "price-checkpoint-us.json"
    _write_aapl_bundle(
        service,
        bundle_path,
        [
            _bundle_price(day="2026-04-16", close=100.0),
            _bundle_price(day="2026-04-17", close=101.0),
            _bundle_price(day="2026-04-18", close=102.0),
        ],
    )

    result = service.import_daily_price_bundle(
        db, input_path=bundle_path, checkpoint=True
    )

    closes = {
        row.date: row.adj_close
        for row in db.query(StockPrice).filter(StockPrice.symbol == "AAPL")
    }
    # The latest-row update policy alone would keep 04-16's old scale.
    assert closes == {
        date(2026, 4, 1): 199.5,
        date(2026, 4, 16): 100.0,
        date(2026, 4, 17): 101.0,
        date(2026, 4, 18): 102.0,
    }
    assert result["imported_symbols"] == 1
    assert service.get_import_state(db, "US")["source_revision"] == "daily_prices_us:seed"
    db.close()


def test_checkpoint_import_rolls_back_replaced_history_on_invalid_row(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    service = DailyPriceBundleService()
    _seed_old_scale_aapl(db, service)
    bundle_path = tmp_path / "price-checkpoint-us.json"
    _write_aapl_bundle(
        service,
        bundle_path,
        [
            _bundle_price(day="2026-04-16", close=100.0),
            {**_bundle_price(day="2026-04-17"), "close": None},
        ],
    )

    with pytest.raises(ValueError, match="invalid OHLCV"):
        service.import_daily_price_bundle(db, input_path=bundle_path, checkpoint=True)

    closes = {
        row.date: row.adj_close
        for row in db.query(StockPrice).filter(StockPrice.symbol == "AAPL")
    }
    assert closes == {
        date(2026, 4, 1): 199.5,
        date(2026, 4, 16): 199.5,
        date(2026, 4, 17): 199.5,
    }
    assert service.get_import_state(db, "US")["source_revision"] == "daily_prices_us:seed"
    db.close()


def _stock_price_writes(db):
    writes = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if "stock_prices" in statement and statement.lstrip().upper().startswith(
            ("INSERT", "UPDATE", "DELETE")
        ):
            writes.append(statement)

    event.listen(db.get_bind(), "before_cursor_execute", record)
    return writes


def _seed_export_symbols(db, count):
    symbols = [f"T{index:04d}" for index in range(count)]
    db.add_all(
        [_stock_row(symbol, "US", "NYSE", 1000.0 - index) for index, symbol in enumerate(symbols)]
        + [
            _price_row(symbol, day, 10.0 + index)
            for index, symbol in enumerate(symbols)
            for day in (date(2026, 4, 17), date(2026, 4, 18))
        ]
    )
    db.commit()
    return symbols


def _export_us(service, db, bundle_path, manifest_path=None):
    return service.export_daily_price_bundle(
        db,
        market="US",
        output_path=bundle_path,
        bundle_asset_name=bundle_path.name,
        latest_manifest_path=manifest_path,
        as_of_date=date(2026, 4, 18),
    )


def test_export_writes_every_metadata_key_before_rows(tmp_path):
    db = _make_session()()
    _seed_export_symbols(db, 3)
    bundle_path = tmp_path / "daily-price-us.json.gz"

    stats = _export_us(DailyPriceBundleService(), db, bundle_path)

    with gzip.open(bundle_path, "rt", encoding="utf-8") as handle:
        pairs = json.load(handle, object_pairs_hook=lambda items: items)
    keys = [key for key, _ in pairs]
    header = dict(pairs[:-1])
    assert keys[-1] == "rows"
    assert keys[:-1] == sorted(keys[:-1])
    assert header["symbol_count"] == stats["symbol_count"] == 3
    assert read_daily_price_bundle_metadata(bundle_path) == header
    db.close()


def test_multi_chunk_export_round_trips_and_hashes_the_written_bytes(monkeypatch, tmp_path):
    export_db = _make_session()()
    symbols = _seed_export_symbols(export_db, 5)
    export_db.add(
        StockPrice(
            symbol="T0002", date=date(2026, 4, 16), open=None, high=1.0, low=1.0, close=1.0
        )
    )
    export_db.commit()
    service = DailyPriceBundleService()
    monkeypatch.setattr(service, "DAILY_PRICE_EXPORT_CHUNK_SIZE", 2)
    bundle_path = tmp_path / "daily-price-us.json.gz"
    manifest_path = tmp_path / "daily-price-latest-us.json"

    stats = _export_us(service, export_db, bundle_path, manifest_path)

    file_sha256 = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert stats["sha256"] == manifest["sha256"] == file_sha256
    assert stats["symbol_count"] == 5
    assert stats["rows"] == 10

    import_db = _make_session()()
    import_db.add_all([_stock_row(symbol, "US", "NYSE", 1.0) for symbol in symbols])
    import_db.commit()
    service.import_daily_price_bundle(
        import_db,
        input_path=bundle_path,
        expected_metadata=service.expected_bundle_metadata_from_manifest(manifest),
    )

    def bars(db):
        return sorted(
            (row.symbol, row.date, row.open, row.high, row.low, row.close, row.adj_close, row.volume)
            for row in db.query(StockPrice).filter(StockPrice.open.isnot(None))
        )

    assert bars(import_db) == bars(export_db)
    export_db.close()
    import_db.close()


def test_failed_export_keeps_the_previous_bundle_and_leaves_no_temp_file(
    monkeypatch, tmp_path
):
    db = _make_session()()
    _seed_export_symbols(db, 2)
    service = DailyPriceBundleService()
    monkeypatch.setattr(service, "DAILY_PRICE_EXPORT_CHUNK_SIZE", 1, raising=False)
    bundle_path = tmp_path / "daily-price-us.json.gz"
    bundle_path.write_bytes(b"previous bundle")
    manifest_path = tmp_path / "daily-price-latest-us.json"
    real_write = gzip.GzipFile.write

    def disk_full_on_second_symbol(self, data):
        if b"T0001" in bytes(data):
            raise OSError(28, "No space left on device")
        return real_write(self, data)

    monkeypatch.setattr(gzip.GzipFile, "write", disk_full_on_second_symbol)

    with pytest.raises(OSError, match="No space left"):
        _export_us(service, db, bundle_path, manifest_path)

    assert bundle_path.read_bytes() == b"previous bundle"
    assert sorted(tmp_path.iterdir()) == [bundle_path]
    db.close()


def test_import_validates_header_first_metadata_before_writing_rows(tmp_path):
    db = _make_session()()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.commit()
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json"
    bundle_path.write_text(
        json.dumps(
            {
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "market": "US",
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [{"symbol": "AAPL", "prices": [_bundle_price()]}],
            }
        ),
        encoding="utf-8",
    )
    expected = service.expected_bundle_metadata_from_manifest(
        {
            "market": "US",
            "as_of_date": "2026-04-18",
            "source_revision": "daily_prices_us:other",
            "bar_period": service.DAILY_PRICE_BAR_PERIOD,
            "symbol_count": 1,
        }
    )
    writes = _stock_price_writes(db)

    with pytest.raises(ValueError, match="source_revision"):
        service.import_daily_price_bundle(db, input_path=bundle_path, expected_metadata=expected)

    assert writes == []
    db.close()


def test_import_accepts_legacy_sorted_bundle_with_metadata_after_rows(tmp_path):
    db = _make_session()()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.commit()
    service = DailyPriceBundleService()
    bundle_path = tmp_path / "daily-price-us.json.gz"
    with gzip.open(bundle_path, "wt", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": service.DAILY_PRICE_BUNDLE_SCHEMA_VERSION,
                "market": "US",
                "as_of_date": "2026-04-18",
                "bar_period": service.DAILY_PRICE_BAR_PERIOD,
                "source_revision": "daily_prices_us:20260418120000",
                "symbol_count": 1,
                "rows": [{"symbol": "AAPL", "prices": [_bundle_price()]}],
            },
            handle,
            sort_keys=True,
        )

    result = service.import_daily_price_bundle(db, input_path=bundle_path)

    assert result["imported_rows"] == 1
    assert db.query(StockPrice).filter(StockPrice.symbol == "AAPL").count() == 1
    db.close()


def test_export_rejects_bar_date_move_between_summary_and_stream(tmp_path):
    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.add(
        StockPrice(
            symbol="AAPL",
            date=date(2026, 4, 18),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.5,
            adj_close=100.5,
            volume=1000,
        )
    )
    db.commit()

    service = DailyPriceBundleService()
    original_rows_json = service._bundle_rows_json

    def _move_date_then_stream(*args, **kwargs):
        with session_factory() as other:
            other.query(StockPrice).filter_by(symbol="AAPL", date=date(2026, 4, 18)).update(
                {"date": date(2026, 4, 17)}
            )
            other.commit()
        db.expire_all()
        yield from original_rows_json(*args, **kwargs)

    service._bundle_rows_json = _move_date_then_stream
    output_path = tmp_path / "daily-price-us.json.gz"

    with pytest.raises(ValueError, match="stock_prices changed"):
        service.export_daily_price_bundle(
            db,
            market="US",
            output_path=output_path,
            bundle_asset_name=output_path.name,
            as_of_date=date(2026, 4, 18),
            require_complete=True,
        )

    assert not output_path.exists()
    db.close()


def test_export_propagates_directory_fsync_eio_and_tolerates_einval(monkeypatch, tmp_path):
    import errno
    import os

    session_factory = _make_session()
    db = session_factory()
    db.add(_stock_row("AAPL", "US", "NASDAQ", 1000.0))
    db.add(_price_row("AAPL", date(2026, 4, 18), 100.5))
    db.commit()

    service = DailyPriceBundleService()
    real_fsync = os.fsync
    call_count = {"n": 0}

    def _fsync_eio_on_dir(fd):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OSError(errno.EIO, "directory io failure")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fsync_eio_on_dir)
    with pytest.raises(OSError) as exc_info:
        service.export_daily_price_bundle(
            db,
            market="US",
            output_path=tmp_path / "eio.json.gz",
            bundle_asset_name="eio.json.gz",
            as_of_date=date(2026, 4, 18),
            require_complete=True,
        )
    assert exc_info.value.errno == errno.EIO

    call_count["n"] = 0

    def _fsync_einval_on_dir(fd):
        call_count["n"] += 1
        if call_count["n"] == 2:
            raise OSError(errno.EINVAL, "dir fsync unsupported")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fsync_einval_on_dir)
    result = service.export_daily_price_bundle(
        db,
        market="US",
        output_path=tmp_path / "einval.json.gz",
        bundle_asset_name="einval.json.gz",
        as_of_date=date(2026, 4, 18),
        require_complete=True,
    )
    assert result["symbol_count"] == 1
    db.close()

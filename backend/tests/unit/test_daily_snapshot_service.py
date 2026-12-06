"""Unit tests for the aggregated Daily Snapshot service helpers."""

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import app.services.daily_snapshot_service as daily_snapshot_service
import app.services.key_market_history as key_market_history
import app.services.snapshot_date_coherence as snapshot_date_coherence
import pytest
from app.api.v1._etag import if_none_match_matches
from app.domain.relative_strength import (
    BALANCED_RS_FORMULA_VERSION,
    BALANCED_RS_PRICE_BASIS,
    BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
)
from app.domain.scanning.leadership_policy import (
    LEADERS_MAX_GROUP_RANK,
    LEADERS_MIN_RS_RATING,
    leadership_order_key,
)
from app.schemas.market_scan import DailySnapshotResponse
from app.services.daily_snapshot_service import (
    DAILY_SNAPSHOT_CACHE_TTL_SECONDS,
    DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES,
    DAILY_SNAPSHOT_SCHEMA_VERSION,
    _clear_daily_snapshot_memory_cache,
    _scan_freshness,
    daily_snapshot_cache_key,
    daily_snapshot_etag,
    get_daily_snapshot_memory_cache,
    get_or_build_daily_snapshot,
    get_or_build_daily_snapshot_payload,
    set_daily_snapshot_memory_cache,
)
from app.services.price_refresh_plan_builder import _key_market_refresh_symbols
from app.services.snapshot_date_coherence import coherence_status
from pydantic import ValidationError


def _norm(market):
    return str(market).upper()


class FakeRedis:
    def __init__(self, *, payload=None, ttl_seconds=10):
        self.payload = payload
        self.ttl_seconds = ttl_seconds
        self.get_calls = []
        self.setex_calls = []
        self.ttl_calls = []

    def get(self, key):
        self.get_calls.append(key)
        return self.payload

    def ttl(self, key):
        self.ttl_calls.append(key)
        if isinstance(self.ttl_seconds, Exception):
            raise self.ttl_seconds
        return self.ttl_seconds

    def setex(self, key, ttl_seconds, payload_json):
        self.setex_calls.append((key, ttl_seconds, payload_json))


class TestKeyMarketRefreshSymbols:
    def test_us_includes_aliased_data_symbols(self):
        symbols = _key_market_refresh_symbols("US", _norm)
        # TradingView display symbols must be resolved to fetchable Yahoo symbols
        assert "BTC-USD" in symbols
        assert "^VIX" in symbols
        assert "DX-Y.NYB" in symbols
        assert "SGD=X" in symbols
        assert all(market == "US" for market in symbols.values())
        # Display-only symbols never leak into the refresh plan
        assert "BITSTAMP:BTCUSD" not in symbols
        assert "TVC:VIX" not in symbols

    def test_none_market_spans_all_markets(self):
        symbols = _key_market_refresh_symbols(None, _norm)
        assert symbols["BTC-USD"] == "US"
        assert symbols["2800.HK"] == "HK"
        assert symbols["^N225"] == "JP"

    def test_unknown_market_is_empty(self):
        assert _key_market_refresh_symbols("XX", _norm) == {}


class TestKeyMarketEntries:
    def test_non_finite_closes_are_reported_as_null(self, monkeypatch):
        class FakeQuery:
            def filter(self, *_args):
                return self

            def order_by(self, *_args):
                return self

            def all(self):
                return [
                    ("SPY", date(2026, 6, 25), 734.3),
                    ("SPY", date(2026, 6, 26), float("nan")),
                ]

        class FakeDb:
            def query(self, *_args):
                return FakeQuery()

        monkeypatch.setattr(
            key_market_history,
            "key_market_instruments",
            lambda _market: [
                SimpleNamespace(
                    data_symbol="SPY",
                    display_symbol="SPY",
                    display_name="S&P 500 ETF",
                    currency="USD",
                )
            ],
        )

        entries = key_market_history.build_key_market_entries(FakeDb(), "US")

        assert entries[0]["latest_close"] is None
        assert entries[0]["change_1d"] is None
        assert entries[0]["history"][-1]["close"] is None

    def test_key_market_entries_do_not_include_rows_after_as_of_date(self, monkeypatch):
        captured_filters = []

        class FakeQuery:
            def filter(self, *args):
                captured_filters.extend(args)
                return self

            def order_by(self, *_args):
                return self

            def all(self):
                return [
                    ("SPY", date(2026, 6, 10), 500.0),
                    ("SPY", date(2026, 6, 11), 505.0),
                ]

        class FakeDb:
            def query(self, *_args):
                return FakeQuery()

        monkeypatch.setattr(
            key_market_history,
            "key_market_instruments",
            lambda _market: [
                SimpleNamespace(
                    data_symbol="SPY",
                    display_symbol="SPY",
                    display_name="S&P 500 ETF",
                    currency="USD",
                )
            ],
        )

        entries = key_market_history.build_key_market_entries(
            FakeDb(),
            "US",
            as_of_date=date(2026, 6, 11),
        )

        assert entries[0]["latest_date"] == "2026-06-11"
        assert any(
            getattr(expr.right, "value", None) == date(2026, 6, 11)
            for expr in captured_filters
        )


class TestSnapshotCacheHelpers:
    def setup_method(self):
        _clear_daily_snapshot_memory_cache()

    def teardown_method(self):
        _clear_daily_snapshot_memory_cache()

    def test_cache_key_is_scoped_to_market_and_scan_run(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        assert DAILY_SNAPSHOT_SCHEMA_VERSION == 7
        assert key == "daily_snapshot:v7:US:scan-abc"
        # A newly published run switches the key, invalidating the old entry.
        assert daily_snapshot_cache_key("us", "scan-def") != key

    def test_cache_key_changes_when_late_derived_outputs_land(self):
        # Breadth and exposure now finish after the scan publishes; a snapshot
        # cached before they land must not be served once they do.
        before = daily_snapshot_cache_key("us", "scan-abc", derived_outputs="b=none;e=none")
        after = daily_snapshot_cache_key("us", "scan-abc", derived_outputs="b=2026-09-25;e=none")
        assert before != after
        assert before.startswith("daily_snapshot:v7:US:scan-abc:")

    def test_derived_outputs_version_tracks_latest_breadth_and_exposure(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from app.models.market_breadth import MarketBreadth
        from app.models.market_exposure import MarketExposure

        engine = create_engine("sqlite:///:memory:")
        MarketBreadth.__table__.create(engine)
        MarketExposure.__table__.create(engine)
        db = sessionmaker(engine)()
        version = daily_snapshot_service.derived_outputs_version
        assert version(db, "US") == "b=none;e=none"
        db.add(MarketBreadth(market="US", date=date(2026, 9, 25)))
        db.add(MarketBreadth(market="HK", date=date(2026, 9, 26)))
        db.commit()
        assert version(db, "US") == "b=2026-09-25;e=none"
        exposure = MarketExposure(
            market="US",
            date=date(2026, 9, 25),
            exposure_score=50.0,
            stance="neutral",
            updated_at=datetime(2026, 9, 25, 21, tzinfo=timezone.utc),
        )
        db.add(exposure)
        db.commit()
        first = version(db, "US")
        assert first.startswith("b=2026-09-25;e=2026-09-25 21:00:00")
        # A same-date rerun rewrites the exposure row in place; its values are
        # in the payload, so the version must change with it.
        exposure.exposure_score = 61.0
        exposure.updated_at = datetime(2026, 9, 25, 22, tzinfo=timezone.utc)
        db.commit()
        assert version(db, "US") != first

    def test_derived_outputs_version_is_one_statement(self):
        from sqlalchemy import create_engine, event
        from sqlalchemy.orm import sessionmaker

        from app.models.market_breadth import MarketBreadth
        from app.models.market_exposure import MarketExposure

        engine = create_engine("sqlite:///:memory:")
        MarketBreadth.__table__.create(engine)
        MarketExposure.__table__.create(engine)
        db = sessionmaker(engine)()
        statements = []
        event.listen(
            engine, "before_cursor_execute", lambda *args: statements.append(args[2])
        )

        assert daily_snapshot_service.derived_outputs_version(db, "US") == (
            "b=none;e=none"
        )
        assert len(statements) == 1

    def test_cache_key_without_scan(self):
        key = daily_snapshot_cache_key("hk", None)
        assert key == "daily_snapshot:v7:HK:no-scan"

    def test_etag_is_stable_and_weak(self):
        first = daily_snapshot_etag('{"a":1}')
        second = daily_snapshot_etag('{"a":1}')
        assert first == second
        assert first.startswith('W/"')
        assert daily_snapshot_etag('{"a":2}') != first

    def test_memory_cache_serves_payload_until_ttl(self):
        key = daily_snapshot_cache_key("us", "scan-abc")

        set_daily_snapshot_memory_cache(key, '{"ok":true}', ttl_seconds=10, now=100.0)

        assert get_daily_snapshot_memory_cache(key, now=109.0) == '{"ok":true}'
        assert get_daily_snapshot_memory_cache(key, now=110.0) is None

    def test_memory_cache_is_bounded(self):
        for index in range(DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES + 1):
            set_daily_snapshot_memory_cache(
                daily_snapshot_cache_key("us", f"scan-{index}"),
                f'{{"index":{index}}}',
                ttl_seconds=10_000,
                now=100.0,
            )

        assert get_daily_snapshot_memory_cache(
            daily_snapshot_cache_key("us", "scan-0"),
            now=100.0,
        ) is None
        assert get_daily_snapshot_memory_cache(
            daily_snapshot_cache_key("us", f"scan-{DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES}"),
            now=100.0,
        ) == f'{{"index":{DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES}}}'

    def test_memory_cache_survives_concurrent_request_threads(self):
        import sys
        import threading
        import time

        errors = []
        stop = threading.Event()

        def request_thread(worker):
            # Each write moves the clock, so it expires and prunes older
            # entries while the other threads insert and evict theirs.
            tick = 0
            try:
                while not stop.is_set():
                    tick += 1
                    set_daily_snapshot_memory_cache(f"k{worker}-{tick}", "{}", ttl_seconds=5, now=float(tick))
                    get_daily_snapshot_memory_cache(f"k{worker}-{tick - 3}", now=float(tick))
            except Exception as exc:  # noqa: BLE001 - collected for the assertion
                errors.append(exc)

        # Switch threads every microsecond so a prune is interrupted mid-scan.
        previous = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [threading.Thread(target=request_thread, args=(n,)) for n in range(4)]
            for thread in threads:
                thread.start()
            time.sleep(0.3)
            stop.set()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(previous)

        assert errors == []

    def test_memory_cache_hit_does_not_touch_redis(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        set_daily_snapshot_memory_cache(key, '{"ok":true}', ttl_seconds=10, now=100.0)

        def fail_if_called():
            raise AssertionError("Redis should not be requested on a memory hit")

        def fail_if_built():
            raise AssertionError("Payload should not be rebuilt on a memory hit")

        payload = get_or_build_daily_snapshot_payload(
            key,
            fail_if_built,
            redis_client_factory=fail_if_called,
            now=101.0,
        )

        assert payload == '{"ok":true}'

    def test_redis_hit_warms_memory_for_remaining_redis_ttl(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        redis = FakeRedis(payload=b'{"ok":true}', ttl_seconds=4)

        def fail_if_built():
            raise AssertionError("Payload should not be rebuilt on a Redis hit")

        payload = get_or_build_daily_snapshot_payload(
            key,
            fail_if_built,
            redis_client_factory=lambda: redis,
            now=100.0,
        )

        assert payload == '{"ok":true}'
        assert redis.get_calls == [key]
        assert redis.ttl_calls == [key]
        assert get_daily_snapshot_memory_cache(key, now=103.0) == '{"ok":true}'
        assert get_daily_snapshot_memory_cache(key, now=104.0) is None

    def test_redis_hit_without_positive_ttl_rebuilds_payload(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        redis = FakeRedis(payload='{"ok":true}', ttl_seconds=-1)

        payload = get_or_build_daily_snapshot_payload(
            key,
            lambda: '{"rebuilt":true}',
            redis_client_factory=lambda: redis,
            now=100.0,
        )

        assert payload == '{"rebuilt":true}'
        assert redis.get_calls == [key]
        assert redis.ttl_calls == [key]
        assert redis.setex_calls == [(key, DAILY_SNAPSHOT_CACHE_TTL_SECONDS, '{"rebuilt":true}')]
        assert get_daily_snapshot_memory_cache(key, now=100.0) == '{"rebuilt":true}'

    def test_redis_hit_still_serves_payload_when_ttl_read_fails(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        redis = FakeRedis(payload='{"ok":true}', ttl_seconds=RuntimeError("ttl unavailable"))

        payload = get_or_build_daily_snapshot_payload(
            key,
            lambda: '{"rebuilt":true}',
            redis_client_factory=lambda: redis,
            now=100.0,
        )

        assert payload == '{"ok":true}'
        assert get_daily_snapshot_memory_cache(key, now=100.0) is None

    def test_redis_client_factory_failure_builds_payload_and_warms_memory(self):
        key = daily_snapshot_cache_key("us", "scan-abc")

        def fail_to_create_redis():
            raise RuntimeError("redis unavailable")

        payload = get_or_build_daily_snapshot_payload(
            key,
            lambda: '{"ok":true}',
            redis_client_factory=fail_to_create_redis,
            now=100.0,
        )

        assert payload == '{"ok":true}'
        assert get_daily_snapshot_memory_cache(key, now=100.0) == '{"ok":true}'

    def test_cache_miss_builds_payload_then_updates_redis_and_memory(self):
        key = daily_snapshot_cache_key("us", "scan-abc")
        redis = FakeRedis()

        payload = get_or_build_daily_snapshot_payload(
            key,
            lambda: '{"ok":true}',
            redis_client_factory=lambda: redis,
            now=100.0,
        )

        assert payload == '{"ok":true}'
        assert redis.get_calls == [key]
        assert redis.setex_calls == [(key, DAILY_SNAPSHOT_CACHE_TTL_SECONDS, '{"ok":true}')]
        assert get_daily_snapshot_memory_cache(
            key,
            now=100.0 + DAILY_SNAPSHOT_CACHE_TTL_SECONDS - 1,
        ) == '{"ok":true}'
        assert get_daily_snapshot_memory_cache(
            key,
            now=100.0 + DAILY_SNAPSHOT_CACHE_TTL_SECONDS,
        ) is None


class TestSnapshotEtagAndSingleFlight:
    def setup_method(self):
        _clear_daily_snapshot_memory_cache()

    def teardown_method(self):
        _clear_daily_snapshot_memory_cache()

    def test_etag_is_hashed_once_per_cache_fill(self, monkeypatch):
        key = daily_snapshot_cache_key("us", "scan-abc")
        hashes = []
        monkeypatch.setattr(
            daily_snapshot_service,
            "daily_snapshot_etag",
            lambda payload_json: hashes.append(payload_json) or 'W/"x"',
        )

        for _ in range(3):
            payload, etag = get_or_build_daily_snapshot(
                key,
                lambda: '{"ok":true}',
                redis_client_factory=lambda: None,
                now=100.0,
            )
            assert (payload, etag) == ('{"ok":true}', 'W/"x"')

        assert hashes == ['{"ok":true}']

    def test_etag_matches_the_payload_hash(self):
        key = daily_snapshot_cache_key("us", "scan-abc")

        payload, etag = get_or_build_daily_snapshot(
            key, lambda: '{"ok":true}', redis_client_factory=lambda: None, now=100.0
        )

        assert etag == daily_snapshot_etag(payload)

    def test_concurrent_misses_on_one_key_build_once(self):
        import threading
        import time

        key = daily_snapshot_cache_key("us", "scan-abc")
        builds = []
        first_build_started = threading.Event()

        def build():
            builds.append(1)
            first_build_started.set()
            time.sleep(0.1)
            return '{"ok":true}'

        results = []

        def request():
            results.append(
                get_or_build_daily_snapshot_payload(
                    key, build, redis_client_factory=lambda: None
                )
            )

        first = threading.Thread(target=request)
        first.start()
        first_build_started.wait(timeout=5)
        waiters = [threading.Thread(target=request) for _ in range(4)]
        for thread in waiters:
            thread.start()
        for thread in (first, *waiters):
            thread.join(timeout=5)

        assert len(builds) == 1
        assert results == ['{"ok":true}'] * 5
        assert daily_snapshot_service._build_locks == {}

    def test_failed_build_releases_the_key(self):
        key = daily_snapshot_cache_key("us", "scan-abc")

        def fail():
            raise RuntimeError("build failed")

        with pytest.raises(RuntimeError):
            get_or_build_daily_snapshot_payload(
                key, fail, redis_client_factory=lambda: None
            )

        assert daily_snapshot_service._build_locks == {}
        assert (
            get_or_build_daily_snapshot_payload(
                key, lambda: '{"ok":true}', redis_client_factory=lambda: None
            )
            == '{"ok":true}'
        )


class TestScanFreshness:
    def test_no_scan(self):
        freshness = _scan_freshness(None)
        assert freshness == {
            "scan_id": None,
            "scan_as_of_date": None,
            "scan_published_at": None,
        }

    def test_scan_with_feature_run(self):
        run = SimpleNamespace(
            as_of_date=date(2026, 6, 10),
            published_at=datetime(2026, 6, 10, 23, 0, tzinfo=timezone.utc),
        )
        scan = SimpleNamespace(
            scan_id="abc-123",
            feature_run=run,
            completed_at=datetime(2026, 6, 11, 1, 0, tzinfo=timezone.utc),
        )
        freshness = _scan_freshness(scan)
        assert freshness["scan_id"] == "abc-123"
        assert freshness["scan_as_of_date"] == "2026-06-10"
        assert freshness["scan_published_at"].startswith("2026-06-10T23:00")

    def test_scan_without_feature_run_falls_back_to_completed_at(self):
        scan = SimpleNamespace(
            scan_id="abc-456",
            feature_run=None,
            completed_at=datetime(2026, 6, 11, 1, 0, tzinfo=timezone.utc),
        )
        freshness = _scan_freshness(scan)
        assert freshness["scan_as_of_date"] == "2026-06-11"
        assert freshness["scan_published_at"].startswith("2026-06-11T01:00")


def test_shared_leadership_policy_keeps_existing_thresholds_and_stable_order() -> None:
    rows = [
        {"symbol": "MSFT", "composite_score": 90},
        {"symbol": "AAPL", "composite_score": 90},
        {"symbol": "NVDA", "composite_score": 95},
    ]

    assert LEADERS_MAX_GROUP_RANK == 40
    assert LEADERS_MIN_RS_RATING == 80
    assert [row["symbol"] for row in sorted(rows, key=leadership_order_key)] == [
        "NVDA",
        "AAPL",
        "MSFT",
    ]


def _balanced_group_run(as_of_date: date) -> SimpleNamespace:
    return SimpleNamespace(
        market="US",
        formula_version=BALANCED_RS_FORMULA_VERSION,
        as_of_date=as_of_date,
        status="completed",
        eligible_symbol_count=5000,
        diagnostics_json={
            "price_basis": BALANCED_RS_PRICE_BASIS,
            "rs_snapshot_schema_version": BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
        },
    )


class TestDailySnapshotDateCoherence:
    def test_key_market_date_summary_is_typed_date_boundary(self):
        summary = snapshot_date_coherence.key_market_date_summary(
            [
                {"symbol": "SPY", "latest_date": "2026-06-11"},
                {"symbol": "QQQ", "latest_date": date(2026, 6, 10)},
                {"symbol": "IWM", "latest_date": None},
            ],
            anchor=date(2026, 6, 11),
        )

        assert isinstance(summary, snapshot_date_coherence.KeyMarketDateSummary)
        assert summary.latest_date == date(2026, 6, 11)
        assert summary.date_range is not None
        assert summary.date_range.min == date(2026, 6, 10)
        assert summary.date_range.max == date(2026, 6, 11)
        assert [
            (mismatch.symbol, mismatch.latest_date, mismatch.status)
            for mismatch in summary.mismatched_symbols
        ] == [
            ("QQQ", date(2026, 6, 10), "stale"),
            ("IWM", None, "missing"),
        ]

    def test_coherence_status_flags_future_key_markets(self):
        status = coherence_status(
            anchor=date(2026, 6, 11),
            section_dates=snapshot_date_coherence.SnapshotSectionDates.from_raw(
                breadth="2026-06-11",
                groups="2026-06-11",
                exposure="2026-06-11",
                key_markets="2026-06-12",
            ),
        )

        assert status == "future_section_data"

    def test_fresh_market_without_group_rankings_is_coherent(self):
        anchor = date(2026, 6, 11)
        market = daily_snapshot_service.get_market_catalog().get("DE")

        freshness = snapshot_date_coherence.build_snapshot_freshness(
            base_freshness={},
            anchor=anchor,
            market_timezone=market.display_timezone,
            section_dates=snapshot_date_coherence.SnapshotSectionDates(
                breadth=anchor,
                groups=None,
                exposure=anchor,
            ),
            key_markets=[{"symbol": "^GDAXI", "latest_date": anchor}],
            groups_applicable=market.capabilities.group_rankings,
        )

        assert market.capabilities.group_rankings is False
        assert freshness["groups_latest_date"] is None
        assert freshness["date_coherence_status"] == "coherent"

    def test_payload_pins_latest_sections_to_scan_as_of_date(self, monkeypatch):
        class FakeBreadthQuery:
            def __init__(self):
                self.filters = []

            def filter(self, *args):
                self.filters.extend(args)
                return self

            def order_by(self, *_args):
                return self

            def first(self):
                return (date(2026, 6, 11),)

        breadth_query = FakeBreadthQuery()

        class FakeDb:
            def query(self, *_args):
                return breadth_query

            def get(self, _model, run_id):
                assert run_id == 7
                return _balanced_group_run(date(2026, 6, 11))

        class FakeGroupService:
            def get_current_rankings(self, db, limit=10, calculation_date=None, market="US"):
                assert calculation_date == date(2026, 6, 11)
                assert market == "US"
                return [
                    {
                        "industry_group": "Software",
                        "rank": 1,
                        "avg_rs_rating": 88.0,
                        "avg_rs_rating_1m": 52.0,
                        "avg_rs_rating_3m": 74.0,
                        "rank_change_1w": 2,
                        "rank_change_1m": 3,
                        "top_symbol": "APP",
                        "top_symbol_name": "AppLovin",
                        "top_rs_rating": 98,
                        "date": "2026-06-11",
                        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                        "market_rs_run_id": 7,
                    }
                ]

        scan = SimpleNamespace(
            scan_id="scan-abc",
            feature_run_id=1,
            feature_run=SimpleNamespace(
                as_of_date=date(2026, 6, 11),
                published_at=datetime(2026, 6, 11, 23, 0, tzinfo=timezone.utc),
                config_json={},
            ),
            metadata_json=None,
            completed_at=datetime(2026, 6, 12, 1, 0, tzinfo=timezone.utc),
        )

        exposure_calls = []
        monkeypatch.setattr(
            daily_snapshot_service,
            "build_exposure_payload",
            lambda db, market, as_of_date=None: exposure_calls.append(as_of_date)
            or {"date": "2026-06-11", "history": []},
        )
        monkeypatch.setattr(
            daily_snapshot_service,
            "build_key_market_entries",
            lambda db, market, as_of_date=None: [
                {"symbol": "SPY", "latest_date": as_of_date.isoformat(), "history": []}
            ],
        )
        monkeypatch.setattr(
            "app.wiring.bootstrap.get_group_rank_service",
            lambda: FakeGroupService(),
        )

        class FakeUseCase:
            def execute(self, *_args, **_kwargs):
                return SimpleNamespace(page=SimpleNamespace(items=[], total=0))

        payload = daily_snapshot_service.build_daily_snapshot_payload(
            FakeDb(),
            market="US",
            market_display_name="United States",
            scan=scan,
            uow=object(),
            scan_results_use_case=FakeUseCase(),
        )

        assert payload["freshness"]["snapshot_as_of_date"] == "2026-06-11"
        assert payload["freshness"]["market_timezone"] == "America/New_York"
        assert payload["freshness"]["breadth_latest_date"] == "2026-06-11"
        assert payload["freshness"]["groups_latest_date"] == "2026-06-11"
        assert payload["freshness"]["exposure_latest_date"] == "2026-06-11"
        assert payload["freshness"]["key_markets_latest_date"] == "2026-06-11"
        assert payload["freshness"]["date_coherence_status"] == "coherent"
        assert exposure_calls == [date(2026, 6, 11)]

    def test_payload_marks_mixed_key_market_dates_partial(self, monkeypatch):
        class FakeBreadthQuery:
            def filter(self, *_args):
                return self

            def order_by(self, *_args):
                return self

            def first(self):
                return (date(2026, 6, 11),)

        class FakeDb:
            def query(self, *_args):
                return FakeBreadthQuery()

            def get(self, _model, run_id):
                assert run_id == 7
                return _balanced_group_run(date(2026, 6, 11))

        class FakeGroupService:
            def get_current_rankings(self, db, limit=10, calculation_date=None, market="US"):
                return [
                    {
                        "industry_group": "Software",
                        "rank": 1,
                        "avg_rs_rating": 88.0,
                        "avg_rs_rating_1m": 52.0,
                        "avg_rs_rating_3m": 74.0,
                        "rank_change_1w": 2,
                        "rank_change_1m": 3,
                        "top_symbol": "APP",
                        "top_symbol_name": "AppLovin",
                        "top_rs_rating": 98,
                        "date": "2026-06-11",
                        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                        "market_rs_run_id": 7,
                    }
                ]

        scan = SimpleNamespace(
            scan_id="scan-abc",
            feature_run_id=1,
            feature_run=SimpleNamespace(
                as_of_date=date(2026, 6, 11),
                published_at=datetime(2026, 6, 11, 23, 0, tzinfo=timezone.utc),
                config_json={},
            ),
            metadata_json=None,
            completed_at=datetime(2026, 6, 12, 1, 0, tzinfo=timezone.utc),
        )

        monkeypatch.setattr(
            daily_snapshot_service,
            "build_exposure_payload",
            lambda db, market, as_of_date=None: {"date": "2026-06-11", "history": []},
        )
        monkeypatch.setattr(
            daily_snapshot_service,
            "build_key_market_entries",
            lambda db, market, as_of_date=None: [
                {"symbol": "SPY", "latest_date": "2026-06-11", "history": []},
                {"symbol": "QQQ", "latest_date": "2026-06-10", "history": []},
                {"symbol": "IWM", "latest_date": None, "history": []},
            ],
        )
        monkeypatch.setattr(
            "app.wiring.bootstrap.get_group_rank_service",
            lambda: FakeGroupService(),
        )

        class FakeUseCase:
            def execute(self, *_args, **_kwargs):
                return SimpleNamespace(page=SimpleNamespace(items=[], total=0))

        payload = daily_snapshot_service.build_daily_snapshot_payload(
            FakeDb(),
            market="US",
            market_display_name="United States",
            scan=scan,
            uow=object(),
            scan_results_use_case=FakeUseCase(),
        )

        freshness = payload["freshness"]
        assert freshness["key_markets_latest_date"] == "2026-06-11"
        assert freshness["key_markets_date_range"] == {
            "min": "2026-06-10",
            "max": "2026-06-11",
        }
        assert freshness["key_markets_mismatched_symbols"] == [
            {"symbol": "QQQ", "latest_date": "2026-06-10", "status": "stale"},
            {"symbol": "IWM", "latest_date": None, "status": "missing"},
        ]
        assert freshness["date_coherence_status"] == "partial"

    def test_payload_does_not_pin_to_scan_completed_at_without_feature_run(self, monkeypatch):
        class FakeBreadthQuery:
            def filter(self, *_args):
                return self

            def order_by(self, *_args):
                return self

            def first(self):
                return (date(2026, 6, 12),)

        class FakeDb:
            def query(self, *_args):
                return FakeBreadthQuery()

            def get(self, _model, run_id):
                assert run_id == 7
                return _balanced_group_run(date(2026, 6, 12))

        class FakeGroupService:
            def get_current_rankings(self, db, limit=10, calculation_date=None, market="US"):
                assert calculation_date is None
                assert market == "US"
                return [
                    {
                        "industry_group": "Software",
                        "rank": 1,
                        "avg_rs_rating": 88.0,
                        "avg_rs_rating_1m": 52.0,
                        "avg_rs_rating_3m": 74.0,
                        "rank_change_1w": 2,
                        "rank_change_1m": 3,
                        "top_symbol": "APP",
                        "top_symbol_name": "AppLovin",
                        "top_rs_rating": 98,
                        "date": "2026-06-12",
                        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                        "market_rs_run_id": 7,
                    }
                ]

        scan = SimpleNamespace(
            scan_id="scan-no-run",
            feature_run_id=None,
            feature_run=None,
            metadata_json=None,
            completed_at=datetime(2026, 6, 12, 1, 0, tzinfo=timezone.utc),
        )

        exposure_calls = []
        key_market_calls = []
        monkeypatch.setattr(
            daily_snapshot_service,
            "build_exposure_payload",
            lambda db, market, as_of_date=None: exposure_calls.append(as_of_date)
            or {"date": "2026-06-12", "history": []},
        )
        monkeypatch.setattr(
            daily_snapshot_service,
            "build_key_market_entries",
            lambda db, market, as_of_date=None: key_market_calls.append(as_of_date)
            or [{"symbol": "SPY", "latest_date": "2026-06-12", "history": []}],
        )
        monkeypatch.setattr(
            "app.wiring.bootstrap.get_group_rank_service",
            lambda: FakeGroupService(),
        )

        class FakeUseCase:
            def execute(self, *_args, **_kwargs):
                return SimpleNamespace(page=SimpleNamespace(items=[], total=0))

        payload = daily_snapshot_service.build_daily_snapshot_payload(
            FakeDb(),
            market="US",
            market_display_name="United States",
            scan=scan,
            uow=object(),
            scan_results_use_case=FakeUseCase(),
        )

        assert payload["freshness"]["scan_as_of_date"] == "2026-06-12"
        assert payload["freshness"]["snapshot_as_of_date"] is None
        assert payload["freshness"]["date_coherence_status"] == "unanchored"
        assert exposure_calls == [None]
        assert key_market_calls == [None]


class TestIfNoneMatchMatching:
    ETAG = 'W/"abc123"'

    def test_exact_match(self):
        assert if_none_match_matches('W/"abc123"', self.ETAG)

    def test_comma_separated_list(self):
        assert if_none_match_matches('W/"other", W/"abc123"', self.ETAG)

    def test_weak_comparison_ignores_weak_prefix(self):
        # RFC 7232 If-None-Match uses weak comparison on both sides.
        assert if_none_match_matches('"abc123"', self.ETAG)

    def test_star_matches_anything(self):
        assert if_none_match_matches("*", self.ETAG)

    def test_no_match(self):
        assert not if_none_match_matches('W/"other"', self.ETAG)
        assert not if_none_match_matches("", self.ETAG)
        assert not if_none_match_matches(None, self.ETAG)


class TestDailySnapshotResponseSchema:
    @staticmethod
    def _payload():
        return {
            "schema_version": DAILY_SNAPSHOT_SCHEMA_VERSION,
            "generated_at": "2026-06-12T00:00:00+00:00",
            "market": "US",
            "market_display_name": "United States",
            "scan_id": "scan-abc",
            "freshness": {
                "scan_id": "scan-abc",
                "scan_as_of_date": "2026-06-11",
                "scan_published_at": "2026-06-11T23:00:00+00:00",
                "snapshot_as_of_date": "2026-06-11",
                "market_timezone": "America/New_York",
                "breadth_latest_date": "2026-06-11",
                "groups_latest_date": "2026-06-11",
                "exposure_latest_date": "2026-06-11",
                "key_markets_latest_date": "2026-06-11",
                "key_markets_date_range": {"min": "2026-06-11", "max": "2026-06-11"},
                "key_markets_mismatched_symbols": [],
                "date_coherence_status": "coherent",
            },
            "key_markets": [
                {
                    "symbol": "SPY",
                    "display_name": "S&P 500",
                    "currency": "USD",
                    "latest_close": 500.0,
                    "latest_date": "2026-06-11",
                    "change_1d": 0.5,
                    "history": [
                        {"date": "2026-06-10", "close": 497.5},
                        {"date": "2026-06-11", "close": None},
                    ],
                },
            ],
            "correction_survivors": {
                "available": True,
                "complete": True,
                "count": 0,
                "counts_by_action_state": {
                    "exit_risk": 0,
                    "deteriorating": 0,
                    "event_risk": 0,
                    "extended": 0,
                    "data_limited": 0,
                    "setup_ready": 0,
                    "watch": 0,
                },
                "rows": [],
            },
            "top_candidates": {"min_dollar_volume": 100_000_000, "rows": []},
            "leaders": {
                "criteria": {
                    "max_group_rank": 40,
                    "min_rs_rating": 80,
                    "min_dollar_volume": 100_000_000,
                },
                "rows": [],
            },
            "top_groups": [
                {
                    "industry_group": "Semiconductors",
                    "rank": 1,
                    "rank_change_1w": 2,
                    "rank_change_1m": 5,
                    "top_symbol": "NVDA",
                    "top_symbol_name": "NVIDIA",
                    "top_rs_rating": 99,
                },
            ],
        }

    def test_accepts_the_documented_payload_shape(self):
        DailySnapshotResponse.model_validate(self._payload())

    def test_accepts_short_horizon_group_rs_fields(self):
        payload = self._payload()
        payload["top_groups"][0].update(
            {
                "avg_rs_rating": 88.0,
                "avg_rs_rating_1d": 82.0,
                "avg_rs_rating_1w": 84.0,
                "avg_rs_rating_1m": 86.0,
                "avg_rs_rating_3m": 87.0,
                "avg_rs_rating_6m": 89.0,
            }
        )

        DailySnapshotResponse.model_validate(payload)

    def test_rejects_payload_drift(self):
        # extra="forbid" keeps the schema in lockstep with the builder: an
        # undeclared field fails on the cache-miss path instead of silently
        # widening the public contract.
        payload = self._payload()
        payload["surprise_field"] = True
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_rejects_nested_drift(self):
        payload = self._payload()
        payload["freshness"]["surprise_field"] = True
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_rejects_unknown_action_state_count(self):
        payload = self._payload()
        payload["correction_survivors"]["counts_by_action_state"]["other"] = 1
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_requires_all_seven_action_state_counts(self):
        payload = self._payload()
        del payload["correction_survivors"]["counts_by_action_state"]["watch"]
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_rejects_negative_survivor_counts(self):
        """Break caught: impossible negative aggregates crossing the API boundary."""
        payload = self._payload()
        payload["correction_survivors"]["counts_by_action_state"]["watch"] = -1
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_rejects_survivor_total_that_disagrees_with_state_counts(self):
        """Break caught: one headline total contradicting its complete partition."""
        payload = self._payload()
        payload["correction_survivors"]["count"] = 2
        with pytest.raises(ValidationError):
            DailySnapshotResponse.model_validate(payload)

    def test_serialization_replaces_non_finite_numbers_with_null(self):
        payload = self._payload()
        payload["key_markets"][0]["latest_close"] = float("nan")
        payload["key_markets"][0]["change_1d"] = float("nan")
        payload["key_markets"][0]["history"][-1]["close"] = float("nan")

        payload_json = daily_snapshot_service.serialize_daily_snapshot_payload(payload)

        assert "NaN" not in payload_json
        parsed = json.loads(
            payload_json,
            parse_constant=lambda constant: (_ for _ in ()).throw(
                AssertionError(f"Invalid JSON constant emitted: {constant}")
            ),
        )
        key_market = parsed["key_markets"][0]
        assert key_market["latest_close"] is None
        assert key_market["change_1d"] is None
        assert key_market["history"][-1]["close"] is None


@pytest.mark.asyncio
async def test_daily_snapshot_request_uses_one_database_session(monkeypatch):
    import httpx
    from fastapi import FastAPI
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    import app.api.v1.market_scan as market_scan
    from app.database import SessionLocal
    from app.models.scan_result import Scan

    # A completed scan, so the payload reads scan results through the UoW.
    with SessionLocal() as db:
        db.add(Scan(scan_id="scan-abc", status="completed", universe_market="US", universe_type="market"))
        db.commit()
    monkeypatch.setattr(daily_snapshot_service, "get_redis_client", lambda: None)
    sessions = set()

    def began(session, _transaction, _connection):
        sessions.add(id(session))

    api = FastAPI()
    api.include_router(market_scan.router)
    _clear_daily_snapshot_memory_cache()
    event.listen(Session, "after_begin", began)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://test"
        ) as client:
            response = await client.get("/daily-snapshot", params={"market": "US"})
    finally:
        event.remove(Session, "after_begin", began)
        _clear_daily_snapshot_memory_cache()

    assert response.status_code == 200
    assert len(sessions) == 1


def test_daily_snapshot_endpoint_builds_once_and_answers_304(monkeypatch):
    import app.api.v1.market_scan as market_scan

    _clear_daily_snapshot_memory_cache()
    payload = TestDailySnapshotResponseSchema._payload()
    builds = []

    class FakeUow:
        session = object()

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

    def build(db, **kwargs):
        builds.append((db, kwargs["uow"].session))
        return payload

    monkeypatch.setattr(market_scan, "latest_completed_scan", lambda _db, _m: None)
    monkeypatch.setattr(market_scan, "derived_outputs_version", lambda _db, _m: "v")
    monkeypatch.setattr(market_scan, "build_daily_snapshot_payload", build)
    monkeypatch.setattr(daily_snapshot_service, "get_redis_client", lambda: None)

    def get(if_none_match=None):
        headers = {"if-none-match": if_none_match} if if_none_match else {}
        return market_scan.get_daily_snapshot(
            SimpleNamespace(headers=headers),
            market="US",
            uow=FakeUow(),
            use_case=object(),
        )

    try:
        first = get()
        etag = first.headers["etag"]
        assert first.status_code == 200
        assert etag == daily_snapshot_etag(first.body.decode())
        assert json.loads(first.body)["scan_id"] == "scan-abc"
        assert builds == [(FakeUow.session, FakeUow.session)]

        assert get(etag).status_code == 304
        assert len(builds) == 1  # served from memory, no rebuild
    finally:
        _clear_daily_snapshot_memory_cache()

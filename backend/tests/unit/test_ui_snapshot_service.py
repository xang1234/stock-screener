"""Unit tests for published UI snapshot persistence semantics."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from unittest.mock import Mock

from sqlalchemy import create_engine, event, func, text
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.domain.markets import market_registry
from app.domain.relative_strength import (
    BALANCED_RS_FORMULA_VERSION,
    BALANCED_RS_PRICE_BASIS,
    BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
)
from app.infra.db.models.feature_store import FeatureRun
from app.infra.db.models.relative_strength import MarketRsRun
from app.models.industry import IBDGroupRank
from app.models.market_breadth import MarketBreadth
from app.models.scan_result import Scan, ScanResult
from app.models.stock_universe import StockUniverse
from app.models.theme import (
    ContentItemPipelineState,
    ThemeAlert,
    ThemeCluster,
    ThemeMergeSuggestion,
    ThemeMetrics,
    ThemePipelineRun,
)
from app.models.ui_view_snapshot import UIViewSnapshot
from app.services.ui_snapshot_service import (
    UISnapshotService,
    _force_forget_snapshot_tables,
    market_breadth_to_dict,
)


def test_ui_snapshot_service_marks_outdated_pointer_reads_as_stale_and_prunes_old_revisions():
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)

    service = UISnapshotService(Session)

    with Session() as db:
        first = service._publish(  # noqa: SLF001 - unit test exercises persistence semantics directly
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
            payload={"value": 1},
        )
        fresh = service._get_snapshot(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
        )
        stale = service._get_snapshot(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-2",
        )

        assert first.is_stale is False
        assert fresh is not None and fresh.is_stale is False
        assert stale is not None and stale.is_stale is True
        assert stale.source_revision == "rev-1"
        assert stale.payload == {"value": 1}

        second = service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-2",
            payload={"value": 2},
        )
        third = service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-3",
            payload={"value": 3},
        )

        kept_revisions = {
            row.source_revision
            for row in db.query(UIViewSnapshot)
            .filter(
                UIViewSnapshot.view_key == "test_view",
                UIViewSnapshot.variant_key == "default",
            )
            .all()
        }

        assert second.snapshot_revision != third.snapshot_revision
        assert kept_revisions == {"rev-2", "rev-3"}
        assert db.query(func.count(UIViewSnapshot.id)).scalar() == 2

def test_resolve_themes_source_revision_filters_pipeline_runs_to_pipeline_or_global():
    engine = create_engine("sqlite:///:memory:")

    Base.metadata.create_all(
        engine,
        tables=[
            ThemeMetrics.__table__,
            ThemeCluster.__table__,
            ThemePipelineRun.__table__,
            ThemeAlert.__table__,
            ThemeMergeSuggestion.__table__,
            ContentItemPipelineState.__table__,
        ],
    )
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    with Session() as db:
        db.add_all(
            [
                ThemePipelineRun(run_id="global", pipeline=None, completed_at=datetime(2026, 3, 18, 10, 0, 0)),
                ThemePipelineRun(run_id="tech", pipeline="technical", completed_at=datetime(2026, 3, 18, 11, 0, 0)),
                ThemePipelineRun(run_id="fund", pipeline="fundamental", completed_at=datetime(2026, 3, 18, 12, 0, 0)),
            ]
        )
        db.commit()

        service._query_failed_items_count = lambda *_args, **_kwargs: 0  # noqa: SLF001

        technical_revision = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001
        fundamental_revision = service._resolve_themes_source_revision(db, "fundamental")  # noqa: SLF001

        assert technical_revision.split("|")[2] == "2026-03-18T11:00:00"
        assert fundamental_revision.split("|")[2] == "2026-03-18T12:00:00"


def test_resolve_themes_source_revision_reads_its_aggregates_in_one_query():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            ThemeMetrics.__table__,
            ThemeCluster.__table__,
            ThemePipelineRun.__table__,
            ThemeAlert.__table__,
            ThemeMergeSuggestion.__table__,
            ContentItemPipelineState.__table__,
        ],
    )
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)
    service._query_failed_items_count = lambda *_args, **_kwargs: 7  # noqa: SLF001
    statements: list[str] = []
    event.listen(engine, "before_cursor_execute", lambda *args: statements.append(args[2]))

    with Session() as db:
        db.add(ThemeAlert(alert_type="breakout", title="AI", triggered_at=datetime(2026, 3, 18, 9, 0, 0)))
        db.commit()
        statements.clear()
        revision = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

    assert len(statements) == 1
    assert revision.split("|") == [
        "none", "none", "none", "2026-03-18T09:00:00", "none", "none", "0", "7", "1", "1", "none", "none",
    ]


def test_resolve_themes_source_revision_changes_when_an_alert_is_dismissed_or_read():
    """Handlers queue the bootstrap rebuild (#526); until it runs, a dismissed or
    read alert must make the old snapshot stale so the page reads live alerts."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            ThemeMetrics.__table__,
            ThemeCluster.__table__,
            ThemePipelineRun.__table__,
            ThemeAlert.__table__,
            ThemeMergeSuggestion.__table__,
            ContentItemPipelineState.__table__,
        ],
    )
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)
    service._query_failed_items_count = lambda *_args, **_kwargs: 0  # noqa: SLF001

    with Session() as db:
        alert = ThemeAlert(alert_type="breakout", title="AI", triggered_at=datetime(2026, 3, 18, 9, 0, 0))
        db.add(alert)
        db.commit()
        initial = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

        alert.is_dismissed = True
        db.commit()
        dismissed = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

        alert.is_read = True
        db.commit()
        read = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

    assert len({initial, dismissed, read}) == 3


def test_resolve_themes_source_revision_changes_on_a_same_day_metrics_refresh():
    """A second metrics run on the same date updates rows in place; the queued
    rebuild (#526) must not leave the old rankings served as fresh meanwhile."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            ThemeMetrics.__table__,
            ThemeCluster.__table__,
            ThemePipelineRun.__table__,
            ThemeAlert.__table__,
            ThemeMergeSuggestion.__table__,
            ContentItemPipelineState.__table__,
        ],
    )
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)
    service._query_failed_items_count = lambda *_args, **_kwargs: 0  # noqa: SLF001

    with Session() as db:
        first = ThemeMetrics(
            theme_cluster_id=1, date=date(2026, 3, 18), pipeline="technical", momentum_score=50.0
        )
        second = ThemeMetrics(
            theme_cluster_id=2, date=date(2026, 3, 18), pipeline="technical", momentum_score=60.0
        )
        db.add_all([first, second])
        db.commit()
        before = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

        # Equal and opposite moves keep any count/sum aggregate unchanged.
        # while the rankings flip.
        first.momentum_score = 61.0
        second.momentum_score = 49.0
        db.commit()
        after = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

    assert before != after


def test_publish_scan_bootstrap_serializes_universe_stats_counts():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            FeatureRun.__table__,
            Scan.__table__,
            ScanResult.__table__,
            StockUniverse.__table__,
        ],
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    with Session() as db:
        db.add_all(
            [
                StockUniverse(symbol="AAPL", exchange="NASDAQ", is_active=True, is_sp500=True),
                StockUniverse(symbol="MSFT", exchange="NASDAQ", is_active=True, is_sp500=True),
                StockUniverse(symbol="IBM", exchange="NYSE", is_active=True, is_sp500=False),
                StockUniverse(symbol="ZZZZ", exchange="AMEX", is_active=False, is_sp500=False),
            ]
        )
        db.commit()

    snapshot = service.publish_scan_bootstrap()

    universe_stats = snapshot.payload["universe_stats"]
    core_universe_stats = {
        key: universe_stats[key]
        for key in ("total", "active", "by_exchange", "sp500", "by_status", "recent_deactivations")
    }
    assert core_universe_stats == {
        "total": 4,
        "active": 3,
        "by_exchange": {"NASDAQ": 2, "NYSE": 1},
        "sp500": 2,
        "by_status": {"active": 3, "inactive_manual": 1},
        "recent_deactivations": [],
    }
    assert universe_stats["by_market"]["US"]["counts"] == {
        "total": 4,
        "active": 3,
        "inactive": 1,
    }
    assert json.loads(json.dumps(snapshot.payload)) == snapshot.payload


def test_publish_scan_bootstrap_serializes_trigger_source_on_recent_scans():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            FeatureRun.__table__,
            Scan.__table__,
            ScanResult.__table__,
            StockUniverse.__table__,
        ],
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    warning = {
        "code": "market_data_stale_tail_omitted",
        "message": "Omitted 1 stale symbol from this scan (99.00% fresh).",
        "markets": ["US"],
        "omitted_symbols": ["LHSW"],
        "omitted_count": 1,
        "total_symbols": 100,
        "fresh_count": 99,
        "freshness_rate": 0.99,
        "expected_dates": {"US": "2026-06-18"},
        "oldest_last_cached_dates": {"US": "2026-05-13"},
    }
    source = {"data_mode": "last_published", "as_of_date": "2026-03-27", "feature_run_id": 4}
    unknown_warning = {
        "code": "future_warning",
        "message": "This warning type is not known by this server version.",
    }

    with Session() as db:
        db.add(
            Scan(
                scan_id="scan-auto",
                status="completed",
                trigger_source="auto",
                universe="all",
                universe_type="all",
                universe_key="all",
                total_stocks=100,
                passed_stocks=42,
                warnings=[warning, unknown_warning],
                metadata_json={"published_source": source},
                started_at=datetime(2026, 3, 29, 21, 45, 0),
                completed_at=datetime(2026, 3, 29, 21, 45, 0),
            )
        )
        db.commit()

    snapshot = service.publish_scan_bootstrap()

    assert snapshot.payload["recent_scans"]["scans"][0]["trigger_source"] == "auto"
    assert snapshot.payload["selected_scan"]["trigger_source"] == "auto"
    assert snapshot.payload["recent_scans"]["scans"][0]["warnings"] == [warning]
    assert snapshot.payload["selected_scan"]["warnings"] == [warning]
    assert snapshot.payload["selected_scan_status"]["warnings"] == [warning]
    assert snapshot.payload["recent_scans"]["scans"][0]["published_source"] == source
    assert snapshot.payload["selected_scan"]["published_source"] == source
    assert snapshot.payload["selected_scan_status"]["published_source"] == source


def test_publish_groups_bootstrap_returns_none_when_no_rankings_exist():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[IBDGroupRank.__table__])
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    snapshot = service.publish_groups_bootstrap()

    assert snapshot is None
    assert service.get_groups_bootstrap() is None


def test_groups_source_revision_tracks_the_latest_balanced_publication():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    with Session() as db:
        db.add(
            IBDGroupRank(
                market="US",
                industry_group="Software",
                date=date(2026, 3, 28),
                rank=1,
                avg_rs_rating=90,
                median_rs_rating=90,
                weighted_avg_rs_rating=90,
                rs_std_dev=0,
                num_stocks=10,
                num_stocks_rs_above_80=8,
                rs_formula_version="legacy-linear-v1",
            )
        )
        db.commit()
        before = service._resolve_groups_source_revision(db)  # noqa: SLF001

        run = MarketRsRun(
            market="US",
            as_of_date=date(2026, 3, 28),
            formula_version=BALANCED_RS_FORMULA_VERSION,
            status="completed",
            benchmark_symbol="SPY",
            benchmark_as_of_date=date(2026, 3, 28),
            universe_hash="revision-test",
            expected_symbol_count=100,
            eligible_symbol_count=100,
            excluded_symbol_count=0,
        )
        db.add(run)
        db.flush()
        run_id = run.id
        db.add(
            IBDGroupRank(
                market="US",
                industry_group="Software",
                date=date(2026, 3, 28),
                rank=1,
                avg_rs_rating=91,
                median_rs_rating=91,
                weighted_avg_rs_rating=91,
                rs_std_dev=0,
                num_stocks=10,
                num_stocks_rs_above_80=8,
                rs_formula_version=BALANCED_RS_FORMULA_VERSION,
                market_rs_run_id=run.id,
            )
        )
        db.commit()
        after = service._resolve_groups_source_revision(db)  # noqa: SLF001

    assert before == "none|balanced-horizon-percentile-v2|none"
    assert after == f"2026-03-28|balanced-horizon-percentile-v2|{run_id}"


def test_publish_all_skips_groups_when_rankings_are_missing(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    fixed_time = datetime(2026, 3, 29, 9, 30, 0)
    fake_snapshot = {
        "snapshot_revision": "1",
        "source_revision": "rev-1",
        "published_at": fixed_time,
        "is_stale": False,
        "payload": {"ok": True},
    }

    class _FakeSnapshot:
        def to_dict(self):
            return fake_snapshot

    published_scan_markets = []
    monkeypatch.setattr(
        service,
        "publish_scan_bootstrap",
        lambda scan_id=None, market=None: published_scan_markets.append(market) or _FakeSnapshot(),
    )
    published_breadth_markets = []
    monkeypatch.setattr(
        service,
        "publish_breadth_bootstrap",
        lambda market="US": published_breadth_markets.append(market) or _FakeSnapshot(),
    )
    monkeypatch.setattr(service, "publish_groups_bootstrap", lambda: None)
    monkeypatch.setattr(service, "publish_themes_bootstrap", lambda pipeline, theme_view: _FakeSnapshot())
    monkeypatch.setattr("app.services.ui_snapshot_service.settings.feature_themes", False)

    published = service.publish_all()

    assert published["scan_latest"] == fake_snapshot
    assert published["scan_latest_us"] == fake_snapshot
    assert published["scan_latest_hk"] == fake_snapshot
    assert published_scan_markets == [None, *market_registry.supported_market_codes()]
    assert published["breadth"] == fake_snapshot
    assert published["breadth_us"] == fake_snapshot
    assert published["breadth_hk"] == fake_snapshot
    assert published["breadth_in"] == fake_snapshot
    assert published["breadth_cn"] == fake_snapshot
    assert published_breadth_markets == list(market_registry.supported_market_codes())
    assert published["groups"] is None


def test_breadth_payload_uses_benchmark_fallback_when_primary_cache_is_empty(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[MarketBreadth.__table__])
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    with Session() as db:
        db.add(
            MarketBreadth(
                market="HK",
                date=date(2026, 4, 24),
                stocks_up_4pct=22,
                stocks_down_4pct=8,
                ratio_5day=2.75,
                ratio_10day=2.5,
                stocks_up_25pct_quarter=30,
                stocks_down_25pct_quarter=12,
                stocks_up_25pct_month=24,
                stocks_down_25pct_month=10,
                stocks_up_50pct_month=6,
                stocks_down_50pct_month=2,
                stocks_up_13pct_34days=18,
                stocks_down_13pct_34days=7,
                total_stocks_scanned=30,
                calculation_duration_seconds=1.25,
            )
        )
        db.commit()

    class _FakeBenchmarkCache:
        def get_benchmark_candidates(self, market):
            assert market == "HK"
            return ["^HSI", "2800.HK"]

        def get_benchmark_symbol(self, market):
            assert market == "HK"
            return "^HSI"

    monkeypatch.setattr("app.wiring.bootstrap.get_benchmark_cache", lambda: _FakeBenchmarkCache())

    history_calls = []

    def fake_cached_price_history(symbol, period):
        history_calls.append((symbol, period))
        if symbol == "2800.HK":
            return [{"date": "2026-04-24", "close": 18.4}]
        return []

    monkeypatch.setattr(service, "_get_cached_price_history", fake_cached_price_history)

    payload = service._build_breadth_payload("HK")  # noqa: SLF001 - intentional unit coverage

    assert payload["benchmark_symbol"] == "2800.HK"
    assert payload["benchmark_overlay"] == [{"date": "2026-04-24", "close": 18.4}]
    assert payload["spy_overlay"] == payload["benchmark_overlay"]
    assert history_calls == [("^HSI", "1mo"), ("2800.HK", "1mo")]


def test_market_breadth_snapshot_serializes_revision_2_context_and_denominators():
    row = MarketBreadth(
        market="US",
        date=date(2026, 8, 21),
        stocks_up_4pct=10,
        stocks_down_4pct=5,
        stocks_up_25pct_quarter=8,
        stocks_down_25pct_quarter=4,
        stocks_up_25pct_month=7,
        stocks_down_25pct_month=3,
        stocks_up_50pct_month=2,
        stocks_down_50pct_month=1,
        stocks_up_13pct_34days=9,
        stocks_down_13pct_34days=6,
        total_stocks_scanned=100,
        advancing_count=60,
        declining_count=35,
        unchanged_count=5,
        new_high_52week_count=4,
        new_low_52week_count=2,
        t2108_count=55,
        t2108_pct=57.89,
        atr_10x_extension_count=3,
        broad_universe_count=110,
        advance_decline_eligible_count=100,
        stockbee_daily_eligible_count=95,
        stockbee_month_eligible_count=90,
        stockbee_34day_eligible_count=88,
        stockbee_quarter_eligible_count=85,
        t2108_eligible_count=95,
        high_low_52week_eligible_count=80,
        atr_extension_eligible_count=92,
        eligibility_signature="broad",
        stockbee_eligibility_signature="stockbee",
        calculation_revision=3,
    )

    payload = market_breadth_to_dict(row)

    assert payload["t2108_pct"] == 57.89
    assert payload["above_sma200_pct"] is None
    assert payload["sma200_eligible_count"] is None
    assert payload["broad_universe_count"] == 110
    assert payload["stockbee_daily_eligible_count"] == 95
    assert payload["stockbee_eligibility_signature"] == "stockbee"
    assert payload["calculation_revision"] == 3


def test_breadth_source_revision_includes_calculation_revision():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[MarketBreadth.__table__])
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)
    with Session() as db:
        db.add(
            MarketBreadth(
                market="US",
                date=date(2026, 8, 21),
                stocks_up_4pct=1,
                stocks_down_4pct=0,
                stocks_up_25pct_quarter=0,
                stocks_down_25pct_quarter=0,
                stocks_up_25pct_month=0,
                stocks_down_25pct_month=0,
                stocks_up_50pct_month=0,
                stocks_down_50pct_month=0,
                stocks_up_13pct_34days=0,
                stocks_down_13pct_34days=0,
                total_stocks_scanned=1,
                calculation_revision=3,
            )
        )
        db.commit()
        revision = service._resolve_breadth_source_revision(db, "US")  # noqa: SLF001

    assert revision == "2026-08-21|breadth-r3"


def _seed_balanced_groups(db, *, day: date, universe_hash: str) -> int:
    run = MarketRsRun(
        market="US",
        as_of_date=day,
        formula_version=BALANCED_RS_FORMULA_VERSION,
        status="completed",
        benchmark_symbol="SPY",
        benchmark_as_of_date=day,
        universe_hash=universe_hash,
        expected_symbol_count=5000,
        eligible_symbol_count=5000,
        excluded_symbol_count=0,
        diagnostics_json={
            "price_basis": BALANCED_RS_PRICE_BASIS,
            "rs_snapshot_schema_version": BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
        },
    )
    db.add(run)
    db.flush()
    db.add(
        IBDGroupRank(
            market="US",
            industry_group="Software",
            date=day,
            rank=1,
            avg_rs_rating=95.5,
            median_rs_rating=95.0,
            weighted_avg_rs_rating=95.2,
            rs_std_dev=1.0,
            num_stocks=12,
            num_stocks_rs_above_80=10,
            top_symbol="MSFT",
            top_rs_rating=99.0,
            rs_formula_version=BALANCED_RS_FORMULA_VERSION,
            market_rs_run_id=run.id,
        )
    )
    db.commit()
    return run.id


def test_older_groups_build_does_not_overwrite_a_newer_publication(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'ui.sqlite'}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    with Session() as db:
        _seed_balanced_groups(db, day=date(2026, 3, 27), universe_hash="hash-27")

    older = UISnapshotService(Session)
    real_build = older._build_groups_payload

    def build_then_lose_the_race(db):
        payload = real_build(db)
        with Session() as other:
            newer_run_id = _seed_balanced_groups(
                other, day=date(2026, 3, 28), universe_hash="hash-28"
            )
        newer = UISnapshotService(Session).publish_groups_bootstrap()
        assert newer.source_revision == (
            f"2026-03-28|{BALANCED_RS_FORMULA_VERSION}|{newer_run_id}"
        )
        return payload

    older._build_groups_payload = build_then_lose_the_race

    result = older.publish_groups_bootstrap()

    assert result.payload["rankings"]["date"] == "2026-03-28"
    with Session() as db:
        stored = (
            db.query(UIViewSnapshot.source_revision)
            .filter(UIViewSnapshot.view_key == "groups_bootstrap")
            .all()
        )
    assert [revision for (revision,) in stored] == [result.source_revision]
    assert older.get_groups_bootstrap().payload["rankings"]["date"] == "2026-03-28"


def test_publish_groups_bootstrap_serializes_rankings_when_available():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine, tables=[IBDGroupRank.__table__])
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)

    with Session() as db:
        run = MarketRsRun(
            market="US",
            as_of_date=date(2026, 3, 28),
            formula_version=BALANCED_RS_FORMULA_VERSION,
            status="completed",
            benchmark_symbol="SPY",
            benchmark_as_of_date=date(2026, 3, 28),
            universe_hash="ui-snapshot-test",
            expected_symbol_count=5000,
            eligible_symbol_count=5000,
            excluded_symbol_count=0,
            diagnostics_json={
                "price_basis": BALANCED_RS_PRICE_BASIS,
                "rs_snapshot_schema_version": BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
            },
        )
        db.add(run)
        db.flush()
        db.add(
            IBDGroupRank(
                market="US",
                industry_group="Software",
                date=date(2026, 3, 28),
                rank=1,
                avg_rs_rating=95.5,
                avg_rs_rating_1d=31.5,
                avg_rs_rating_1w=37.5,
                avg_rs_rating_1m=41.5,
                avg_rs_rating_3m=63.2,
                avg_rs_rating_6m=72.5,
                median_rs_rating=95.0,
                weighted_avg_rs_rating=95.2,
                rs_std_dev=1.0,
                num_stocks=12,
                num_stocks_rs_above_80=10,
                top_symbol="MSFT",
                top_rs_rating=99.0,
                rs_formula_version=BALANCED_RS_FORMULA_VERSION,
                market_rs_run_id=run.id,
            )
        )
        db.commit()

    snapshot = service.publish_groups_bootstrap()

    assert snapshot is not None
    assert snapshot.payload["rankings"]["date"] == "2026-03-28"
    assert snapshot.payload["rankings"]["total_groups"] == 1
    rankings_payload = snapshot.payload["rankings"]
    assert rankings_payload["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
    assert rankings_payload["rs_as_of_date"] == "2026-03-28"
    assert rankings_payload["rs_universe_size"] == 5000
    assert rankings_payload["rankings"][0]["industry_group"] == "Software"
    assert rankings_payload["rankings"][0]["avg_rs_rating_1d"] == 31.5
    assert rankings_payload["rankings"][0]["avg_rs_rating_1w"] == 37.5
    assert rankings_payload["rankings"][0]["avg_rs_rating_1m"] == 41.5
    assert rankings_payload["rankings"][0]["avg_rs_rating_3m"] == 63.2
    assert rankings_payload["rankings"][0]["avg_rs_rating_6m"] == 72.5

    assert (
        service.publish_groups_bootstrap(expected_through_date=date(2026, 3, 27))
        is None
    )


def test_ui_snapshot_publish_coerces_nested_dates_to_json_safe_strings():
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    service = UISnapshotService(Session)

    with Session() as db:
        snapshot = service._publish(  # noqa: SLF001 - persistence semantics
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-date",
            payload={
                "current": {
                    "date": date(2026, 3, 19),
                    "published_at": datetime(2026, 3, 19, 12, 34, 56),
                },
                "history": [
                    {"date": date(2026, 3, 18)},
                    {"date": date(2026, 3, 17)},
                ],
            },
        )
        row = db.query(UIViewSnapshot).filter(
            UIViewSnapshot.view_key == "test_view",
            UIViewSnapshot.variant_key == "default",
            UIViewSnapshot.source_revision == "rev-date",
        ).one()

    assert snapshot.payload["current"]["date"] == "2026-03-19"
    assert snapshot.payload["current"]["published_at"] == "2026-03-19T12:34:56"
    assert snapshot.payload["history"][0]["date"] == "2026-03-18"
    assert row.payload_json["current"]["date"] == "2026-03-19"
    assert json.loads(json.dumps(snapshot.payload)) == snapshot.payload


def test_ui_snapshot_publish_coerces_non_finite_numbers_to_null():
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    service = UISnapshotService(Session)

    with Session() as db:
        snapshot = service._publish(  # noqa: SLF001 - persistence semantics
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-non-finite",
            payload={
                "ratio_5day": float("nan"),
                "ratio_10day": float("inf"),
                "nested": {
                    "value": float("-inf"),
                    "ok": 1.25,
                },
                "series": [1.0, float("nan"), 2.0],
            },
        )
        row = db.query(UIViewSnapshot).filter(
            UIViewSnapshot.view_key == "test_view",
            UIViewSnapshot.variant_key == "default",
            UIViewSnapshot.source_revision == "rev-non-finite",
        ).one()

    assert snapshot.payload["ratio_5day"] is None
    assert snapshot.payload["ratio_10day"] is None
    assert snapshot.payload["nested"]["value"] is None
    assert snapshot.payload["nested"]["ok"] == 1.25
    assert snapshot.payload["series"] == [1.0, None, 2.0]
    assert row.payload_json["ratio_5day"] is None
    assert row.payload_json["nested"]["value"] is None
    assert json.loads(json.dumps(snapshot.payload)) == snapshot.payload


def test_ui_snapshot_service_resets_corrupt_cache_tables_and_retries():
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    service = UISnapshotService(Session)

    with Session() as db:
        service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
            payload={"value": 1},
        )

    original = service._get_snapshot
    state = {"calls": 0}

    def flaky_get_snapshot(*, db, view_key, variant_key, source_revision):
        state["calls"] += 1
        if state["calls"] == 1:
            raise sqlite3.DatabaseError("database disk image is malformed")
        return original(
            db=db,
            view_key=view_key,
            variant_key=variant_key,
            source_revision=source_revision,
        )

    service._get_snapshot = flaky_get_snapshot  # noqa: SLF001

    snapshot = service._run_with_storage_recovery(  # noqa: SLF001
        lambda db: service._get_snapshot(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
        )
    )

    with Session() as db:
        assert db.query(func.count(UIViewSnapshot.id)).scalar() == 0

    assert state["calls"] == 2
    assert snapshot is None


def test_force_forget_snapshot_tables_removes_snapshot_schema_entries():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with engine.begin() as conn:
        _force_forget_snapshot_tables(conn)

    with engine.connect() as conn:
        names = {
            row[0]
            for row in conn.execute(
                text(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE name LIKE 'ui_view_snapshot%'
                       OR tbl_name LIKE 'ui_view_snapshot%'
                    """
                )
            ).fetchall()
        }

    assert names == set()


def test_resolve_themes_source_revision_changes_when_pipeline_state_is_updated():
    """Extraction can change the observability payload through pipeline state
    alone (no mention, or failed_terminal); that must turn the snapshot stale
    until the queued rebuild (#526) runs."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            ThemeMetrics.__table__,
            ThemeCluster.__table__,
            ThemePipelineRun.__table__,
            ThemeAlert.__table__,
            ThemeMergeSuggestion.__table__,
            ContentItemPipelineState.__table__,
        ],
    )
    Session = sessionmaker(bind=engine)
    service = UISnapshotService(Session)
    service._query_failed_items_count = lambda *_args, **_kwargs: 0  # noqa: SLF001

    with Session() as db:
        state = ContentItemPipelineState(
            content_item_id=1,
            pipeline="technical",
            status="pending",
            updated_at=datetime(2026, 3, 18, 9, 0, 0),
        )
        db.add(state)
        db.commit()
        before = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

        state.status = "failed_terminal"
        state.updated_at = datetime(2026, 3, 18, 9, 5, 0)
        db.commit()
        after = service._resolve_themes_source_revision(db, "technical")  # noqa: SLF001

    assert before != after


def test_theme_metrics_index_serves_the_bootstrap_revision_lookup():
    indexed = [[column.name for column in index.columns] for index in ThemeMetrics.__table__.indexes]

    assert ["pipeline", "updated_at"] in indexed


def test_publish_themes_bootstrap_backfills_metrics_before_resolving_the_revision():
    """The L2 metrics backfill rewrites theme_metrics.updated_at; resolving the
    revision first would publish a snapshot that is stale on its next read."""
    service = UISnapshotService(Mock())
    service._ensure_schema = Mock()  # noqa: SLF001
    service._run_with_storage_recovery = lambda fn: fn(Mock())  # noqa: SLF001
    order: list[str] = []
    service._ensure_l2_theme_metrics = lambda *_args: order.append("backfill")  # noqa: SLF001
    service._resolve_themes_source_revision = lambda *_args: order.append("revision") or "rev"  # noqa: SLF001
    service._build_themes_payload = lambda **_kwargs: order.append("payload") or {}  # noqa: SLF001
    service._publish = Mock()  # noqa: SLF001

    service._publish_themes_bootstrap("technical", "grouped")  # noqa: SLF001

    assert order.index("backfill") < order.index("revision")


def test_market_breadth_dict_carries_participation():
    row = MarketBreadth(
        market="US",
        date=date(2026, 8, 21),
        stocks_up_4pct=10,
        stocks_down_4pct=4,
        total_stocks_scanned=100,
        above_sma200_count=34,
        above_sma200_pct=34.0,
        sma200_eligible_count=100,
        down_20pct_from_high_count=45,
        down_20pct_from_high_pct=45.0,
        off_high_eligible_count=100,
        up_4pct_near_high_count=6,
        above_sma20_count=61,
        above_sma20_pct=61.0,
        sma20_eligible_count=100,
        above_sma50_count=52,
        above_sma50_pct=52.0,
        sma50_eligible_count=100,
        trend_template_entry_count=3,
        trend_template_entry_eligible_count=90,
    )

    payload = market_breadth_to_dict(row)

    assert (payload["above_sma20_pct"], payload["above_sma20_count"]) == (61.0, 61)
    assert (payload["above_sma50_pct"], payload["above_sma50_count"]) == (52.0, 52)
    assert (payload["sma20_eligible_count"], payload["sma50_eligible_count"]) == (100, 100)
    assert payload["trend_template_entry_count"] == 3
    assert payload["trend_template_entry_eligible_count"] == 90

    assert payload["above_sma200_pct"] == 34.0
    assert payload["above_sma200_count"] == 34
    assert payload["down_20pct_from_high_pct"] == 45.0
    assert payload["up_4pct_near_high_count"] == 6
    assert payload["off_high_eligible_count"] == 100


def test_snapshot_reads_skip_the_payload_until_a_republish():
    from sqlalchemy import event

    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    service = UISnapshotService(Session)

    def read(db, source_revision="rev-1"):
        return service._get_snapshot(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision=source_revision,
        )

    with Session() as db:
        service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
            payload={"value": 1},
        )
        first = read(db)
        statements = []
        event.listen(
            engine, "before_cursor_execute", lambda *args: statements.append(args[2])
        )

        assert read(db) is first
        assert len(statements) == 1
        assert "payload_json" not in statements[0]
        stale = read(db, "rev-2")
        assert stale.is_stale is True and stale.payload == {"value": 1}
        assert read(db, "rev-2") is stale

        # Same source revision: the row is updated in place, under the same id.
        service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
            payload={"value": 2},
        )
        republished = read(db)

    assert republished.snapshot_revision == first.snapshot_revision
    assert republished.payload == {"value": 2}
    assert republished.etag != first.etag


def test_snapshot_cache_miss_keys_entry_by_payload_row_timestamp():
    """A same-revision republish between header read and payload read must not
    cache the newer payload under the older published_at key."""
    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    Base.metadata.create_all(engine)
    service = UISnapshotService(Session)

    t1 = datetime(2026, 4, 1, 10, 0, 0)
    t2 = datetime(2026, 4, 1, 10, 1, 0)
    with Session() as db:
        first = service._publish(  # noqa: SLF001
            db=db,
            view_key="test_view",
            variant_key="default",
            source_revision="rev-1",
            payload={"value": 1},
        )
        row = db.get(UIViewSnapshot, int(first.snapshot_revision))
        row.published_at = t1
        db.commit()

        # Simulate a concurrent republish occurring right after the header query.
        original_query = db.query
        mutated = {"done": False}

        def query_with_concurrent_republish(*entities, **kwargs):
            if (
                not mutated["done"]
                and len(entities) == 3
                and entities[2] is UIViewSnapshot.payload_json
            ):
                mutated["done"] = True
                with Session() as other:
                    target = other.get(UIViewSnapshot, int(first.snapshot_revision))
                    target.payload_json = {"value": 2}
                    target.published_at = t2
                    other.commit()
            return original_query(*entities, **kwargs)

        db.query = query_with_concurrent_republish  # type: ignore[method-assign]
        result = service._get_current(db, view_key="test_view", variant_key="default")  # noqa: SLF001

    assert result is not None
    assert result.payload == {"value": 2}
    assert result.published_at == t2
    old_key = ("test_view", "default", int(first.snapshot_revision), "rev-1", t1)
    new_key = ("test_view", "default", int(first.snapshot_revision), "rev-1", t2)
    assert old_key not in service._current_cache  # noqa: SLF001
    assert service._current_cache[new_key] is result  # noqa: SLF001

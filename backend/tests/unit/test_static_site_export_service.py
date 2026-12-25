"""Tests for the static-site export service."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from inspect import Parameter, getsource, signature
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

import app.services.static_site_export_service as export_module
from app.database import Base
from app.domain.relative_strength import (
    BALANCED_RS_FORMULA_VERSION,
    BALANCED_RS_PRICE_BASIS,
    BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
)
from app.domain.scanning.filter_expression_model import FilterExpression
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer
from app.infra.db.models.relative_strength import MarketRsRun
from app.models.breadth_contributor import (
    MarketBreadthContributor,
    MarketBreadthContributorSnapshot,
)
from app.models.industry import IBDGroupRank
from app.models.market_breadth import MarketBreadth
from app.models.market_exposure import MarketExposure
from app.models.stock import StockFundamental, StockPrice
from app.models.stock_universe import StockUniverse
from app.models.user_watchlist import UserWatchlist, WatchlistItem
from app.services.feature_run_rs_identity import FeatureRunRsIdentityError
from app.services.breadth.contributors import (
    BREADTH_CONTRIBUTOR_SIGNALS,
    contributor_calculation_signature,
)
from app.services.breadth.persistence import BreadthPersistence
from app.services.breadth.types import (
    BreadthContributor,
    BreadthContributorSnapshotResult,
    BreadthDailyResult,
    BreadthEligibilityCounts,
    BreadthIndicatorValues,
)
from app.services.breadth.universe import breadth_eligibility_signature
from app.services.group_ranking_history import select_market_run_series
from app.services.key_market_history import build_key_market_entries
from app.services.static_artifact_combiner import StaticArtifactIncompatibleError
from app.services.static_breadth_contributor_exporter import (
    StaticBreadthContributorUnavailable,
)
from app.services.static_breadth_section_builder import (
    StaticBreadthEngineInputFactory,
    StaticBreadthSectionBuilder,
)
from app.services.static_chart_bundle_exporter import StaticChartBundleConfig
from app.services.static_groups_rrg_export import (
    StaticGroupsRRGPayloadBuilder,
    StaticGroupsRRGUnavailableError,
    StaticGroupsRRGUnavailableReason,
)
from app.services.static_options_section import StaticOptionsSection
from app.services.static_site_export_service import (
    STATIC_DEFAULT_SCAN_FILTERS_BY_MARKET,
    STATIC_DEFAULT_SCAN_FILTERS_FALLBACK,
    STATIC_MARKET_METADATA_FILENAME,
    STATIC_SITE_SCHEMA_VERSION,
    NoPublishedStaticMarketArtifact,
    StaticSocialIsolationError,
    StaticSiteExportService,
    StaticSiteSectionUnavailableError,
)
from app.services.ui_snapshot_service import market_breadth_to_dict


@pytest.fixture
def service_and_session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            FeatureRun.__table__,
            FeatureRunPointer.__table__,
            StockPrice.__table__,
            MarketExposure.__table__,
            MarketRsRun.__table__,
            IBDGroupRank.__table__,
            StockUniverse.__table__,
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            StockFundamental.__table__,
            UserWatchlist.__table__,
            WatchlistItem.__table__,
        ],
    )
    session_factory = sessionmaker(
        bind=engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    try:
        yield StaticSiteExportService(
            session_factory,
            options_section=StaticOptionsSection(enabled=False),
        ), session_factory
    finally:
        engine.dispose()


def _insert_runs(
    session_factory,
    *runs: FeatureRun,
    pointer_run_id: int | None = None,
    pointer_key: str = "latest_published",
) -> None:
    with session_factory() as db:
        db.add_all(runs)
        if pointer_run_id is not None:
            db.add(FeatureRunPointer(key=pointer_key, run_id=pointer_run_id))
        db.commit()


_FORBIDDEN_STATIC_SOCIAL_KEYS = (
    "social",
    "x_post",
    "tweet",
    "source_metrics",
    "social_signal",
)


def _assert_export_has_no_social_keys(output_dir: Path) -> None:
    def visit(value, location: str) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                normalized = str(key).lower()
                assert not any(token in normalized for token in _FORBIDDEN_STATIC_SOCIAL_KEYS), (
                    f"forbidden static key {key!r} at {location}"
                )
                visit(nested, f"{location}.{key}")
        elif isinstance(value, list):
            for index, nested in enumerate(value):
                visit(nested, f"{location}[{index}]")

    for path in output_dir.rglob("*.json"):
        relative_path = path.relative_to(output_dir).as_posix().lower()
        assert not any(token in relative_path for token in _FORBIDDEN_STATIC_SOCIAL_KEYS)
        visit(json.loads(path.read_text(encoding="utf-8")), relative_path)


def _insert_common_stock_universe(session_factory, *, market, symbols):
    with session_factory() as db:
        db.add_all(
            StockUniverse(symbol=symbol, name=symbol, market=market)
            for symbol in symbols
        )
        db.commit()


def _insert_breadth_contributors(
    session_factory,
    *,
    calculation_date: date,
    contributors: tuple[tuple[str, str | None, float, str], ...],
) -> None:
    counts = {signal_key: 0 for signal_key in BREADTH_CONTRIBUTOR_SIGNALS}
    items = []
    for symbol, group, daily_change_pct, signal_key in contributors:
        counts[signal_key] += 1
        items.append(
            BreadthContributor(
                symbol=symbol,
                company_name=f"{symbol} Co",
                ibd_industry_group=group or "No Group",
                daily_change_pct=daily_change_pct,
                signals=MappingProxyType({signal_key: daily_change_pct}),
            )
        )
    values = BreadthIndicatorValues(
        **{
            definition.aggregate_field: counts[signal_key]
            for signal_key, definition in BREADTH_CONTRIBUTOR_SIGNALS.items()
        }
    )
    aggregate = BreadthDailyResult(
        market="US",
        calculation_date=calculation_date,
        values=values,
        eligibility=BreadthEligibilityCounts(),
        broad_universe_count=len(contributors),
        eligibility_signature="a" * 64,
        stockbee_eligibility_signature="b" * 64,
    )
    snapshot = BreadthContributorSnapshotResult(
        market="US",
        calculation_date=calculation_date,
        calculation_revision=3,
        schema_id="breadth-contributors-v1",
        contributors=tuple(items),
    )
    with session_factory() as db:
        BreadthPersistence(db).upsert_daily(
            aggregate,
            contributor_snapshot=snapshot,
            duration_seconds=0.1,
        )


class _FakePriceCache:
    def __init__(self, get_many_cached_only):
        self._get_many_cached_only = get_many_cached_only

    def get_many_cached_only(self, symbols, period="2y"):
        return self._get_many_cached_only(symbols, period=period)

    def get_many_cached_only_fresh(
        self,
        symbols,
        period="2y",
        *,
        required_as_of_date=None,
        minimum_rows=50,
    ):
        return self._get_many_cached_only(symbols, period=period)

    def get_cached_only(self, symbol, period="2y"):
        return self.get_many_cached_only([symbol], period=period).get(symbol.upper())


class _FakeBenchmarkCache:
    def __init__(self, symbol: str = "SPY") -> None:
        self._symbol = symbol

    def get_benchmark_candidates(self, market):
        return (self._symbol,)

    def get_benchmark_symbol(self, market):
        return self._symbol


def _service_with_static_caches(
    session_factory,
    *,
    price_cache,
    fundamentals_cache,
    chart_config: StaticChartBundleConfig | None = None,
) -> StaticSiteExportService:
    return StaticSiteExportService(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        benchmark_cache=_FakeBenchmarkCache(),
        chart_config=chart_config,
    )


def _empty_key_market_entries(session_factory, market: str) -> list[dict]:
    with session_factory() as db:
        return build_key_market_entries(db, market, as_of_date=date(2026, 6, 9))


def test_load_scan_export_rows_uses_empty_filter_expression(
    service_and_session_factory, monkeypatch
):
    service, session_factory = service_and_session_factory
    observed = {}

    def query_all(
        _repo,
        run_id,
        expression,
        sort,
        *,
        include_sparklines=False,
        include_setup_payload=True,
    ):
        observed.update(
            run_id=run_id,
            expression=expression,
            sort=sort,
            include_sparklines=include_sparklines,
            include_setup_payload=include_setup_payload,
        )
        return ()

    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        query_all,
    )

    with session_factory() as db:
        rows = service._load_scan_export_rows(  # noqa: SLF001
            db,
            SimpleNamespace(id=17),
            include_sparklines=True,
        )

    assert rows == ()
    assert observed["run_id"] == 17
    assert observed["expression"] == FilterExpression()
    assert observed["include_sparklines"] is True
    assert observed["include_setup_payload"] is False


def _static_rrg_payload(market: str, as_of_date: str) -> dict:
    return {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": f"{as_of_date}T22:00:00Z",
        "available": True,
        "market": market,
        "as_of_date": as_of_date,
        "available_scopes": ["groups"],
        "payload": {
            "groups": {
                "date": as_of_date,
                "market": market,
                "scope": "groups",
                "groups": [
                    {
                        "industry_group": "Semiconductors",
                        "rank": 1,
                        "num_stocks": 14,
                        "avg_rs_rating": 92.5,
                        "quadrant": "Leading",
                        "is_provisional": False,
                        "current": {"date": as_of_date, "x": 104.0, "y": 103.0},
                        "tail": [{"date": as_of_date, "x": 104.0, "y": 103.0}],
                    }
                ],
            },
            "sectors": {
                "date": as_of_date,
                "market": market,
                "scope": "sectors",
                "groups": [],
            },
        },
    }


def test_static_export_uses_persisted_breadth_after_price_cache_changes(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    """Break caught: recalculating static breadth after feature-price hydration."""
    service, session_factory = service_and_session_factory
    calculation_date = date(2026, 8, 21)
    latest_calculation_date = date(2026, 10, 1)
    run_id = 130
    _insert_runs(
        session_factory,
        FeatureRun(
            id=run_id,
            as_of_date=calculation_date,
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 8, 21, 21, 30, 0, tzinfo=UTC),
            config_json={
                "universe": {"market": "US"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 1,
                "rs_as_of_date": calculation_date.isoformat(),
                "rs_universe_size": 1,
            },
        ),
        pointer_run_id=run_id,
        pointer_key="latest_published_market:US",
    )
    _insert_common_stock_universe(
        session_factory,
        market="US",
        symbols=("AAPL",),
    )
    _insert_breadth_contributors(
        session_factory,
        calculation_date=calculation_date,
        contributors=(("AAPL", "Computer Software-Database", 8.0, "up_4pct"),),
    )
    _insert_breadth_contributors(
        session_factory,
        calculation_date=latest_calculation_date,
        contributors=(("AAPL", "Computer Software-Database", -6.0, "down_4pct"),),
    )
    with session_factory() as db:
        stored = (
            db.query(MarketBreadth)
            .filter(
                MarketBreadth.market == "US",
                MarketBreadth.date == calculation_date,
            )
            .one()
        )
        stored_latest = (
            db.query(MarketBreadth)
            .filter(
                MarketBreadth.market == "US",
                MarketBreadth.date == latest_calculation_date,
            )
            .one()
        )
        stored_row = market_breadth_to_dict(stored)
        stored_latest_row = market_breadth_to_dict(stored_latest)
        stored_signature = stored.contributor_calculation_signature
    assert stored_row is not None
    assert stored_latest_row is not None
    stored_row["date"] = calculation_date.isoformat()
    stored_latest_row["date"] = latest_calculation_date.isoformat()

    monkeypatch.setattr(
        service._ui_snapshot_service,
        "publish_breadth_bootstrap",
        lambda market="US": SimpleNamespace(
            to_dict=lambda: {
                "published_at": "2026-08-21T22:00:00Z",
                "source_revision": "2026-10-01|breadth-r3",
                "payload": {
                    "current": stored_latest_row,
                    "summary": {
                        "market": "US",
                        "latest_date": latest_calculation_date.isoformat(),
                        "total_records": 2,
                        "date_range_start": calculation_date.isoformat(),
                        "date_range_end": latest_calculation_date.isoformat(),
                    },
                    "history_90d": [stored_latest_row, stored_row],
                    "chart_range": "1M",
                    "chart_data": [stored_latest_row, stored_row],
                    "benchmark_symbol": "SPY",
                    "benchmark_overlay": [
                        {
                            "date": latest_calculation_date.isoformat(),
                            "open": 200.0,
                            "high": 201.0,
                            "low": 199.0,
                            "close": 200.0,
                            "volume": 1_000_000,
                        }
                    ],
                    "spy_overlay": [],
                },
            }
        ),
    )

    benchmark_prices = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 200.0],
            "High": [101.0, 102.0, 201.0],
            "Low": [99.0, 100.0, 199.0],
            "Close": [100.0, 101.0, 200.0],
            "Volume": [1_000_000, 1_100_000, 1_200_000],
        },
        index=pd.to_datetime(["2026-08-20", "2026-08-21", "2026-10-01"]),
    )

    def changed_cache(symbols, *, period):
        if symbols == ["SPY"] and period == "1y":
            return {"SPY": benchmark_prices}
        raise AssertionError(
            "static breadth must not recalculate from the post-hydration price cache"
        )

    service._breadth_builder = StaticBreadthSectionBuilder(
        ui_snapshot_service=service._ui_snapshot_service,
        price_cache=_FakePriceCache(changed_cache),
        benchmark_cache=_FakeBenchmarkCache(),
    )
    scan_manifest = {
        "schema_version": "static-scan-v1",
        "generated_at": "2026-08-21T22:00:00Z",
        "as_of_date": calculation_date.isoformat(),
        "run_id": run_id,
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "market_rs_run_id": 1,
        "rs_as_of_date": calculation_date.isoformat(),
        "rs_universe_size": 1,
        "rows_total": 1,
        "default_filtered_rows_total": 1,
        "chunks": [],
        "preview_rows": [{"symbol": "AAPL"}],
        "preset_screens": [],
    }
    monkeypatch.setattr(
        service,
        "_load_scan_export_source",
        lambda *_args, **_kwargs: ([], SimpleNamespace()),
    )
    monkeypatch.setattr(
        service,
        "_export_scan_bundle",
        lambda **_kwargs: (scan_manifest, [{"symbol": "AAPL"}]),
    )
    monkeypatch.setattr(
        service,
        "_export_chart_bundle",
        lambda **_kwargs: {
            "path": "markets/us/charts/index.json",
            "limit": 200,
            "symbols_total": 0,
            "available": False,
            "skipped_symbols": [],
        },
    )
    unavailable = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "available": False,
        "payload": {},
    }
    monkeypatch.setattr(service, "_build_groups_payload", lambda **_kwargs: unavailable)
    monkeypatch.setattr(
        service,
        "_rrg_payload_source",
        SimpleNamespace(build=lambda **_kwargs: unavailable),
    )
    monkeypatch.setattr(
        service,
        "_build_home_payload",
        lambda **_kwargs: {
            "schema_version": STATIC_SITE_SCHEMA_VERSION,
            "as_of_date": calculation_date.isoformat(),
            "freshness": {"scan_run_id": run_id},
        },
    )

    result = service.export(
        tmp_path / "static-data",
        markets=("US",),
        feature_run_ids_by_market={"US": run_id},
    )

    contributor_root = (
        tmp_path / "static-data" / "markets" / "us" / "breadth" / "contributors"
    )
    assert json.loads((contributor_root / "index.json").read_text(encoding="utf-8"))[
        "dates"
    ] == [calculation_date.isoformat()]
    breadth = json.loads(
        (tmp_path / "static-data" / "markets" / "us" / "breadth.json").read_text(
            encoding="utf-8"
        )
    )
    assert breadth["payload"]["current"]["date"] == calculation_date.isoformat()
    assert [row["date"] for row in breadth["payload"]["history_90d"]] == [
        calculation_date.isoformat()
    ]
    assert [row["date"] for row in breadth["payload"]["benchmark_overlay"]] == [
        "2026-08-20",
        calculation_date.isoformat(),
    ]
    assert breadth["payload"]["group_attribution"]["available"] is True
    assert (
        breadth["payload"]["group_attribution"]["history"][0]["groups"][0]["group"]
        == "Computer Software-Database"
    )
    assert not any(
        "breadth contributor data unavailable" in item.lower()
        for item in result.warnings
    )
    assert stored_signature is not None


def _export_zero_row_feature_run(
    *,
    service: StaticSiteExportService,
    session_factory,
    monkeypatch,
    output_dir,
    run_id: int,
    config_json: dict,
):
    _insert_runs(
        session_factory,
        FeatureRun(
            id=run_id,
            as_of_date=date(2026, 8, 21),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 8, 21, 21, 30, 0),
            config_json={
                "universe": {"market": "US"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-08-21",
                "rs_universe_size": 1,
                **config_json,
            },
        ),
        pointer_run_id=run_id,
        pointer_key="latest_published_market:US",
    )
    filter_options = SimpleNamespace(
        ibd_industries=(),
        gics_sectors=(),
        ratings=(),
    )
    unavailable_section = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "available": False,
        "payload": {},
    }
    monkeypatch.setattr(
        service,
        "_load_scan_export_source",
        lambda *_args, **_kwargs: ([], filter_options),
    )
    monkeypatch.setattr(
        service,
        "_export_chart_bundle",
        lambda **_kwargs: {
            "path": "markets/us/charts/index.json",
            "limit": 200,
            "symbols_total": 0,
            "available": False,
            "skipped_symbols": [],
        },
    )
    monkeypatch.setattr(
        service,
        "_build_groups_payload",
        lambda **_kwargs: unavailable_section,
    )
    monkeypatch.setattr(
        service,
        "_rrg_payload_source",
        SimpleNamespace(build=lambda **_kwargs: unavailable_section),
    )
    monkeypatch.setattr(
        service,
        "_build_breadth_payload",
        lambda **_kwargs: unavailable_section,
    )
    monkeypatch.setattr(
        service,
        "_build_home_payload",
        lambda **_kwargs: {
            "schema_version": STATIC_SITE_SCHEMA_VERSION,
            "as_of_date": "2026-08-21",
            "freshness": {"scan_run_id": run_id},
        },
    )

    service.export(
        output_dir,
        markets=("US",),
        feature_run_ids_by_market={"US": run_id},
    )
    root_manifest = json.loads(
        (output_dir / "manifest.json").read_text(encoding="utf-8")
    )
    scan_manifest = json.loads(
        (output_dir / "markets" / "us" / "scan" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    return root_manifest, scan_manifest


def test_explicit_run_without_opportunity_state_hides_static_opportunity_workflow(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    """Break caught: advertising capability or its preset for a run that never materialized it."""
    service, session_factory = service_and_session_factory

    root_manifest, scan_manifest = _export_zero_row_feature_run(
        service=service,
        session_factory=session_factory,
        monkeypatch=monkeypatch,
        output_dir=tmp_path / "legacy-static",
        run_id=120,
        config_json={},
    )

    assert root_manifest["features"]["opportunity_state"] is False
    assert root_manifest["markets"]["US"]["features"]["opportunity_state"] is False
    assert scan_manifest["features"]["opportunity_state"] is False
    assert "correction_survivors" not in {
        preset["id"] for preset in scan_manifest["preset_screens"]
    }


def test_explicit_capable_zero_row_run_retains_static_opportunity_workflow(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    """Break caught: inferring capability from an empty row set instead of exact run metadata."""
    service, session_factory = service_and_session_factory

    root_manifest, scan_manifest = _export_zero_row_feature_run(
        service=service,
        session_factory=session_factory,
        monkeypatch=monkeypatch,
        output_dir=tmp_path / "capable-static",
        run_id=121,
        config_json={"materialization_versions": {"opportunity_state": 1}},
    )

    assert root_manifest["features"]["opportunity_state"] is True
    assert root_manifest["markets"]["US"]["features"]["opportunity_state"] is True
    assert scan_manifest["features"]["opportunity_state"] is True
    assert "correction_survivors" in {
        preset["id"] for preset in scan_manifest["preset_screens"]
    }
    assert scan_manifest["rows_total"] == 0


def test_export_chart_bundle_does_not_rewire_exporter_dependencies(
    service_and_session_factory,
):
    service, _session_factory = service_and_session_factory

    class _RecordingExporter:
        def __init__(self):
            self.calls = []

        def export(self, **kwargs):
            self.calls.append(kwargs)
            return {"available": True}

    exporter = _RecordingExporter()
    service._chart_exporter = exporter

    result = service._export_chart_bundle(output_dir="unused")

    assert result == {"available": True}
    assert exporter.calls == [{"output_dir": "unused"}]
    assert set(vars(exporter)) == {"calls"}


def test_get_latest_published_run_prefers_latest_published_pointer(service_and_session_factory):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=1,
            as_of_date=date(2026, 3, 28),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 28, 21, 30, 0),
        ),
        FeatureRun(
            id=2,
            as_of_date=date(2026, 3, 29),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 29, 21, 30, 0),
        ),
        pointer_run_id=1,
    )

    with session_factory() as db:
        run = service._get_latest_published_run(db)  # noqa: SLF001 - intentional unit test coverage

    assert run is not None
    assert run.id == 1


def test_get_latest_published_run_falls_back_to_latest_published_when_pointer_is_not_published(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=1,
            as_of_date=date(2026, 3, 28),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 28, 21, 30, 0),
        ),
        FeatureRun(
            id=2,
            as_of_date=date(2026, 3, 29),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 29, 21, 30, 0),
        ),
        FeatureRun(
            id=3,
            as_of_date=date(2026, 3, 30),
            run_type="daily_snapshot",
            status="completed",
            published_at=None,
        ),
        pointer_run_id=3,
    )

    with session_factory() as db:
        run = service._get_latest_published_run(db)  # noqa: SLF001 - intentional unit test coverage

    assert run is not None
    assert run.id == 2


def test_get_latest_published_run_ignores_market_pointer_for_wrong_market(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=4,
            as_of_date=date(2026, 3, 30),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 30, 21, 30, 0),
            config_json={"universe": {"market": "US"}},
        ),
        FeatureRun(
            id=5,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 31, 21, 30, 0),
            config_json={"universe": {"market": "HK"}},
        ),
        pointer_run_id=5,
        pointer_key="latest_published_market:US",
    )

    with session_factory() as db:
        run = service._get_latest_published_run(  # noqa: SLF001 - intentional unit test coverage
            db,
            market="US",
        )

    assert run is not None
    assert run.id == 4


def test_export_rejects_feature_run_without_a_balanced_rs_identity(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=6,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 31, 21, 30, 0),
            config_json={
                "universe": {"market": "US"},
                "rs_formula_version": "legacy-linear-v1",
                "rs_as_of_date": "2026-03-31",
            },
        ),
        pointer_run_id=6,
        pointer_key="latest_published_market:US",
    )
    monkeypatch.setattr(
        service,
        "_load_scan_export_source",
        lambda *_args, **_kwargs: pytest.fail(
            "scan export started before formula compatibility was validated"
        ),
    )

    with pytest.raises(FeatureRunRsIdentityError, match="'legacy-linear-v1' is not"):
        service.export(
            tmp_path / "static-data",
            markets=("US",),
            feature_run_ids_by_market={"US": 6},
        )


def test_export_writes_serializable_manifest_and_page_bundles(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=7,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 31, 21, 30, 0),
            config_json={
                "universe": {"market": "US"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 5000,
                "materialization_versions": {"opportunity_state": 1},
            },
        ),
        pointer_run_id=7,
    )

    scan_manifest = {
        "schema_version": "static-scan-v1",
        "generated_at": "2026-03-31T22:00:00Z",
        "as_of_date": "2026-03-31",
        "run_id": 7,
        "rows_total": 2,
        "default_filtered_rows_total": 1,
        "chunks": [{"path": "scan/chunks/chunk-0001.json", "count": 2}],
        "preview_rows": [{"symbol": "NVDA", "composite_score": 97.5}],
    }
    breadth_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "available": True,
        "_contributor_calculation_signatures": {"2026-03-31": "signature"},
        "payload": {"current": {"date": "2026-03-31"}},
    }
    groups_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "available": True,
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "market_rs_run_id": 42,
        "rs_as_of_date": "2026-03-31",
        "rs_universe_size": 5000,
        "payload": {
            "rankings": {
                "date": "2026-03-31",
                "rankings": [{"industry_group": "Semiconductors", "rank": 1}],
            },
            "group_details": {
                "Finance-ETF / ETN": {"current_rank": 1, "stocks": [{"symbol": "NVDA"}]},
            },
        },
    }
    home_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "as_of_date": "2026-03-31",
        "freshness": {"scan_run_id": 7},
        "key_markets": [],
        "scan_summary": {"top_results": [{"symbol": "NVDA"}]},
        "top_groups": [{"industry_group": "Semiconductors", "rank": 1}],
    }
    chart_manifest = {
        "path": "charts/index.json",
        "limit": 200,
        "symbols_total": 1,
        "available": True,
        "skipped_symbols": [],
    }

    monkeypatch.setattr(service, "_load_scan_export_source", lambda *_args, **_kwargs: ([], SimpleNamespace()))
    monkeypatch.setattr(service, "_export_scan_bundle", lambda **_kwargs: (scan_manifest, []))
    monkeypatch.setattr(service, "_export_chart_bundle", lambda **_kwargs: chart_manifest)
    monkeypatch.setattr(service, "_build_breadth_payload", lambda **_kwargs: breadth_payload)
    exported_signatures = {}

    def export_contributors(*args):
        exported_signatures.update(args[4])
        return {
            "index_path": "markets/us/breadth/contributors/index.json"
        }

    service._breadth_contributor_exporter = SimpleNamespace(
        export=export_contributors
    )
    source_calls: dict[str, str] = {}

    def fake_groups(**kwargs):
        source_calls["groups"] = kwargs["formula_version"]
        return groups_payload

    def fake_rrg(**kwargs):
        source_calls["rrg"] = kwargs["formula_version"]
        return _static_rrg_payload("US", "2026-03-31")

    monkeypatch.setattr(service, "_build_groups_payload", fake_groups)
    monkeypatch.setattr(
        service,
        "_rrg_payload_source",
        SimpleNamespace(build=fake_rrg),
    )
    monkeypatch.setattr(service, "_build_home_payload", lambda **_kwargs: home_payload)

    output_dir = tmp_path / "static-data"
    result = service.export(
        output_dir,
        feature_run_ids_by_market={"US": 7},
    )

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    scan = json.loads((output_dir / "markets" / "us" / "scan" / "manifest.json").read_text(encoding="utf-8"))
    breadth = json.loads((output_dir / "markets" / "us" / "breadth.json").read_text(encoding="utf-8"))
    groups = json.loads((output_dir / "markets" / "us" / "groups.json").read_text(encoding="utf-8"))

    assert manifest["schema_version"] == STATIC_SITE_SCHEMA_VERSION
    assert manifest["default_market"] == "US"
    assert manifest["supported_markets"] == ["US"]
    assert manifest["features"]["charts"] is True
    assert manifest["features"]["opportunity_state"] is True
    assert manifest["pages"]["scan"]["path"] == "markets/us/scan/manifest.json"
    assert manifest["assets"]["charts"]["path"] == "charts/index.json"
    assert manifest["assets"]["groups_rrg"]["path"] == "markets/us/groups_rrg.json"
    assert manifest["assets"]["breadth_contributors"]["index_path"] == (
        "markets/us/breadth/contributors/index.json"
    )
    assert manifest["markets"]["US"]["pages"]["scan"]["path"] == "markets/us/scan/manifest.json"
    assert manifest["markets"]["US"]["features"]["opportunity_state"] is True
    assert manifest["markets"]["US"]["assets"]["charts"]["path"] == "charts/index.json"
    assert manifest["markets"]["US"]["assets"]["groups_rrg"]["path"] == "markets/us/groups_rrg.json"
    assert manifest["markets"]["US"]["assets"]["breadth_contributors"] == {
        "index_path": "markets/us/breadth/contributors/index.json"
    }
    assert manifest["markets"]["US"]["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
    assert manifest["markets"]["US"]["market_rs_run_id"] == 42
    assert manifest["markets"]["US"]["rs_as_of_date"] == "2026-03-31"
    assert manifest["markets"]["US"]["rs_universe_size"] == 5000
    assert source_calls == {
        "groups": BALANCED_RS_FORMULA_VERSION,
        "rrg": BALANCED_RS_FORMULA_VERSION,
    }
    assert "themes" not in manifest["features"]
    assert "themes" not in manifest["pages"]
    assert manifest["warnings"] == []
    assert scan["charts"]["path"] == "charts/index.json"
    assert breadth["payload"]["current"]["date"] == "2026-03-31"
    assert "_contributor_calculation_signatures" not in breadth
    assert exported_signatures == {"2026-03-31": "signature"}
    assert groups["payload"]["rankings"]["rankings"][0]["industry_group"] == "Semiconductors"
    # stockscreen-mcp <= 0.5.0 reads pages.groups.path and looks a Group up in
    # its inline group_details, so that file keeps the full legacy shape.
    legacy_path = manifest["markets"]["US"]["pages"]["groups"]["path"]
    legacy = json.loads((output_dir / legacy_path).read_text(encoding="utf-8"))
    assert legacy["payload"]["group_details"]["Finance-ETF / ETN"]["stocks"] == [{"symbol": "NVDA"}]
    # The page loads only the slim index; each Group's detail is its own file,
    # fetched when its dialog opens.
    index_path = manifest["markets"]["US"]["pages"]["groups"]["index_path"]
    assert index_path == "markets/us/groups_index.json"
    index = json.loads((output_dir / index_path).read_text(encoding="utf-8"))
    assert "group_details" not in index["payload"]
    assert index["payload"]["rankings"] == groups["payload"]["rankings"]
    detail_path = index["payload"]["group_detail_paths"]["Finance-ETF / ETN"]
    assert detail_path.startswith("markets/us/groups/details/finance-etf-etn-")
    assert json.loads((output_dir / detail_path).read_text(encoding="utf-8")) == {
        "current_rank": 1,
        "stocks": [{"symbol": "NVDA"}],
    }
    assert not (output_dir / "themes").exists()
    _assert_export_has_no_social_keys(output_dir)
    assert result.manifest == manifest
    assert result.warnings == ()


def test_static_json_writer_rejects_live_only_social_keys(tmp_path):
    output_path = tmp_path / "static-data" / "manifest.json"

    with pytest.raises(
        StaticSocialIsolationError,
        match=r"social_signal.*manifest\.json",
    ):
        StaticSiteExportService._write_json(
            output_path,
            {
                "features": {"scan": True, "social_signal": True},
                "pages": {},
            },
        )

    assert not output_path.exists()


def test_export_writes_india_market_bundle_and_root_manifest(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=70,
            as_of_date=date(2026, 4, 4),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 4, 21, 30, 0),
            config_json={
                "universe": {"market": "IN"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-04-04",
                "rs_universe_size": 2,
            },
        ),
        pointer_run_id=70,
        pointer_key="latest_published_market:IN",
    )

    scan_manifest = {
        "schema_version": "static-scan-v1",
        "generated_at": "2026-04-04T22:00:00Z",
        "as_of_date": "2026-04-04",
        "run_id": 70,
        "rows_total": 2,
        "default_filtered_rows_total": 1,
        "chunks": [{"path": "markets/in/scan/chunks/chunk-0001.json", "count": 2}],
        "preview_rows": [{"symbol": "RELIANCE.NS", "composite_score": 97.5}],
    }
    breadth_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-04-04T22:00:00Z",
        "available": True,
        "payload": {"current": {"date": "2026-04-04"}},
    }
    groups_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-04-04T22:00:00Z",
        "available": True,
        "payload": {"rankings": {"date": "2026-04-04", "rankings": []}},
    }
    home_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-04-04T22:00:00Z",
        "as_of_date": "2026-04-04",
        "freshness": {"scan_run_id": 70},
        "key_markets": [{"symbol": "^NSEI", "display_name": "Nifty 50"}],
        "scan_summary": {"top_results": [{"symbol": "RELIANCE.NS"}]},
        "top_groups": [],
    }
    chart_manifest = {
        "path": "markets/in/charts/index.json",
        "limit": 200,
        "symbols_total": 2,
        "available": True,
        "skipped_symbols": [],
    }

    monkeypatch.setattr(service, "_load_scan_export_source", lambda *_args, **_kwargs: ([], SimpleNamespace()))
    monkeypatch.setattr(service, "_export_scan_bundle", lambda **_kwargs: (scan_manifest, []))
    monkeypatch.setattr(service, "_export_chart_bundle", lambda **_kwargs: chart_manifest)
    monkeypatch.setattr(service, "_build_breadth_payload", lambda **_kwargs: breadth_payload)
    monkeypatch.setattr(service, "_build_groups_payload", lambda **_kwargs: groups_payload)
    monkeypatch.setattr(
        service,
        "_rrg_payload_source",
        SimpleNamespace(
            build=lambda **_kwargs: _static_rrg_payload("HK", "2026-03-31")
        ),
    )
    monkeypatch.setattr(service, "_build_home_payload", lambda **_kwargs: home_payload)

    output_dir = tmp_path / "static-data"
    result = service.export(output_dir, markets=("IN",))

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads(
        (output_dir / "markets" / "in" / STATIC_MARKET_METADATA_FILENAME).read_text(encoding="utf-8")
    )
    scan = json.loads((output_dir / "markets" / "in" / "scan" / "manifest.json").read_text(encoding="utf-8"))
    breadth = json.loads((output_dir / "markets" / "in" / "breadth.json").read_text(encoding="utf-8"))
    groups = json.loads((output_dir / "markets" / "in" / "groups.json").read_text(encoding="utf-8"))
    home = json.loads((output_dir / "markets" / "in" / "home.json").read_text(encoding="utf-8"))

    assert result.manifest == manifest
    assert manifest["supported_markets"] == ["IN"]
    assert manifest["markets"]["IN"]["display_name"] == "India"
    assert manifest["markets"]["IN"]["pages"]["scan"]["path"] == "markets/in/scan/manifest.json"
    assert manifest["markets"]["IN"]["pages"]["home"]["path"] == "markets/in/home.json"
    assert manifest["markets"]["IN"]["assets"]["charts"]["path"] == "markets/in/charts/index.json"
    assert metadata["market"] == "IN"
    assert metadata["entry"]["display_name"] == "India"
    assert scan["preview_rows"][0]["symbol"] == "RELIANCE.NS"
    assert breadth["payload"]["current"]["date"] == "2026-04-04"
    assert groups["payload"]["rankings"]["date"] == "2026-04-04"
    assert home["key_markets"][0]["symbol"] == "^NSEI"


def test_export_can_write_single_market_artifact_without_root_manifest(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=8,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 3, 31, 21, 30, 0),
            config_json={
                "universe": {"market": "HK"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 1,
            },
        ),
        pointer_run_id=8,
        pointer_key="latest_published_market:HK",
    )

    scan_manifest = {
        "schema_version": "static-scan-v1",
        "generated_at": "2026-03-31T22:00:00Z",
        "as_of_date": "2026-03-31",
        "run_id": 8,
        "rows_total": 1,
        "default_filtered_rows_total": 1,
        "chunks": [{"path": "markets/hk/scan/chunks/chunk-0001.json", "count": 1}],
        "preview_rows": [{"symbol": "0700.HK", "composite_score": 97.5}],
    }
    chart_manifest = {
        "path": "markets/hk/charts/index.json",
        "limit": 200,
        "symbols_total": 1,
        "available": True,
        "skipped_symbols": [],
    }
    breadth_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "available": True,
        "payload": {"current": {"date": "2026-03-31"}},
    }
    groups_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "available": True,
        "payload": {"rankings": {"date": "2026-03-31", "rankings": []}},
    }
    home_payload = {
        "schema_version": STATIC_SITE_SCHEMA_VERSION,
        "generated_at": "2026-03-31T22:00:00Z",
        "as_of_date": "2026-03-31",
        "freshness": {"scan_run_id": 8},
        "key_markets": [],
        "scan_summary": {"top_results": [{"symbol": "0700.HK"}]},
        "top_groups": [],
    }

    monkeypatch.setattr(service, "_load_scan_export_source", lambda *_args, **_kwargs: ([], SimpleNamespace()))
    monkeypatch.setattr(service, "_export_scan_bundle", lambda **_kwargs: (scan_manifest, []))
    monkeypatch.setattr(service, "_export_chart_bundle", lambda **_kwargs: chart_manifest)
    monkeypatch.setattr(service, "_build_breadth_payload", lambda **_kwargs: breadth_payload)
    monkeypatch.setattr(service, "_build_groups_payload", lambda **_kwargs: groups_payload)
    monkeypatch.setattr(
        service,
        "_rrg_payload_source",
        SimpleNamespace(
            build=lambda **_kwargs: _static_rrg_payload("HK", "2026-03-31")
        ),
    )
    monkeypatch.setattr(service, "_build_home_payload", lambda **_kwargs: home_payload)

    output_dir = tmp_path / "market-artifact"
    result = service.export(output_dir, markets=("HK",), write_manifest=False)

    assert not (output_dir / "manifest.json").exists()
    metadata = json.loads(
        (output_dir / "markets" / "hk" / STATIC_MARKET_METADATA_FILENAME).read_text(encoding="utf-8")
    )

    assert result.manifest["supported_markets"] == ["HK"]
    assert metadata["market"] == "HK"
    assert metadata["entry"]["pages"]["scan"]["path"] == "markets/hk/scan/manifest.json"
    assert metadata["entry"]["assets"]["charts"]["path"] == "markets/hk/charts/index.json"
    assert metadata["entry"]["assets"]["groups_rrg"]["path"] == "markets/hk/groups_rrg.json"
    assert metadata["warnings"] == []


def test_export_scan_bundle_chunks_large_result_sets(service_and_session_factory, monkeypatch, tmp_path):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=11,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            config_json={
                "market": "US",
                "materialization_versions": {"opportunity_state": 1},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 5000,
            },
            published_at=datetime(2026, 3, 31, 21, 30, 0),
        ),
        pointer_run_id=11,
    )

    rows = [SimpleNamespace(index=index) for index in range(5)]
    monkeypatch.setattr(export_module, "SCAN_CHUNK_SIZE", 3)
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        lambda self, *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "get_filter_options_for_run",
        lambda self, _run_id: SimpleNamespace(
            ibd_industries=("Semiconductors",),
            gics_sectors=("Technology",),
            ratings=("Strong Buy", "Buy"),
        ),
    )
    monkeypatch.setattr(
        service,
        "_serialize_scan_row",
        lambda row: {
            "symbol": f"SYM{row.index}",
            "composite_score": 100 - row.index,
            "volume": row.volume,
        },
    )
    rows = [
        SimpleNamespace(index=0, volume=150_000_000),
        SimpleNamespace(index=1, volume=90_000_000),
        SimpleNamespace(index=2, volume=120_000_000),
        SimpleNamespace(index=3, volume=80_000_000),
        SimpleNamespace(index=4, volume=300_000_000),
    ]
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        lambda self, *_args, **_kwargs: rows,
    )

    with session_factory() as db:
        run = db.get(FeatureRun, 11)
        manifest, _serialized = service._export_scan_bundle(  # noqa: SLF001 - intentional unit test coverage
            db=db,
            output_dir=tmp_path,
            generated_at="2026-03-31T22:00:00Z",
            run=run,
            market="US",
        )

    first_chunk = json.loads((tmp_path / "scan" / "chunks" / "chunk-0001.json").read_text(encoding="utf-8"))
    second_chunk = json.loads((tmp_path / "scan" / "chunks" / "chunk-0002.json").read_text(encoding="utf-8"))

    assert manifest["chunk_size"] == 3
    assert manifest["schema_version"] == "static-scan-v2"
    assert manifest["features"] == {"opportunity_state": True}
    assert manifest["rows_total"] == 5
    assert manifest["default_filters"] == {"minVolume": 100_000_000}
    leaders_screen = next(
        screen for screen in manifest["preset_screens"]
        if screen["id"] == "leaders_in_leading_groups"
    )
    assert "apply_default_filters" not in leaders_screen
    assert leaders_screen["filters"]["minVolume"] == 100_000_000
    assert manifest["default_filtered_rows_total"] == 3
    assert [row["symbol"] for row in manifest["initial_rows"]] == ["SYM0", "SYM2", "SYM4"]
    assert [row["symbol"] for row in manifest["preview_rows"]] == ["SYM0", "SYM2", "SYM4"]
    assert [chunk["count"] for chunk in manifest["chunks"]] == [3, 2]
    assert [row["symbol"] for row in first_chunk["rows"]] == ["SYM0", "SYM1", "SYM2"]
    assert first_chunk["schema_version"] == "static-scan-v2"
    assert [row["symbol"] for row in second_chunk["rows"]] == ["SYM3", "SYM4"]


def test_resolve_static_default_filters_returns_per_market_threshold():
    resolve = StaticSiteExportService.resolve_static_default_filters
    assert resolve("US") == {"minVolume": 100_000_000}
    assert resolve("AU") == {"minVolume": 1_500_000}
    assert resolve("sg") == {"minVolume": 1_300_000}
    assert resolve("MY") == {"minVolume": 4_500_000}
    assert resolve("HK") == STATIC_DEFAULT_SCAN_FILTERS_BY_MARKET["HK"]
    assert resolve("ZZ") == STATIC_DEFAULT_SCAN_FILTERS_FALLBACK
    assert resolve(None) == STATIC_DEFAULT_SCAN_FILTERS_FALLBACK


def test_static_key_markets_include_australia_benchmark_symbols(service_and_session_factory):
    _service, session_factory = service_and_session_factory

    symbols = [item["symbol"] for item in _empty_key_market_entries(session_factory, "AU")]

    assert symbols[:2] == ["^AXJO", "IOZ.AX"]
    assert {"BHP.AX", "CBA.AX"} <= set(symbols)


def test_static_key_markets_include_us_display_symbols(service_and_session_factory):
    _service, session_factory = service_and_session_factory

    markets = _empty_key_market_entries(session_factory, "US")

    assert [item["symbol"] for item in markets] == [
        "SPY",
        "QQQ",
        "IWM",
        "TVC:DXY",
        "FX:USDSGD",
        "BITSTAMP:BTCUSD",
        "GLD",
        "TLT",
        "TVC:VIX",
    ]


def test_home_payload_builds_key_markets_with_canonical_as_of_date(
    service_and_session_factory,
    monkeypatch,
):
    service, session_factory = service_and_session_factory
    calls = []
    expected_key_markets = [
        {"symbol": "SPY", "latest_date": "2026-04-18", "history": []},
        {"symbol": "QQQ", "latest_date": "2026-04-17", "history": []},
    ]

    def fake_build_key_market_entries(db, market, *, as_of_date=None):
        calls.append((db, market, as_of_date))
        return expected_key_markets

    monkeypatch.setattr(
        export_module,
        "build_key_market_entries",
        fake_build_key_market_entries,
    )
    monkeypatch.setattr(
        export_module,
        "build_exposure_payload",
        lambda db, market, as_of_date=None: {"date": as_of_date.isoformat()},
    )

    latest_run = SimpleNamespace(
        id=42,
        as_of_date=date(2026, 4, 18),
        published_at=datetime(2026, 4, 18, 22, 0, 0),
    )
    with session_factory() as db:
        payload = service._build_home_payload(  # noqa: SLF001 - verifies export assembly contract
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            latest_run=latest_run,
            market="US",
            scan_manifest={"rows_total": 0, "default_filtered_rows_total": 0, "preview_rows": []},
            breadth_payload={"payload": {"current": {"date": "2026-04-18"}}},
            groups_payload={"payload": {"rankings": {"date": "2026-04-18", "rankings": []}}},
        )

    assert payload["key_markets"] == expected_key_markets
    assert len(calls) == 1
    assert calls[0][1:] == ("US", date(2026, 4, 18))
    assert payload["freshness"]["key_markets_latest_date"] == "2026-04-18"
    assert payload["freshness"]["key_markets_date_range"] == {
        "min": "2026-04-17",
        "max": "2026-04-18",
    }
    assert payload["freshness"]["key_markets_mismatched_symbols"] == [
        {"symbol": "QQQ", "latest_date": "2026-04-17", "status": "stale"},
    ]
    assert payload["freshness"]["date_coherence_status"] == "partial"
    # No reporters in the window: the optional section stays out of home.json.
    assert "earnings_calendar" not in payload


def test_home_payload_bakes_two_public_earnings_weeks(service_and_session_factory, monkeypatch):
    service, session_factory = service_and_session_factory
    monkeypatch.setattr(export_module, "build_key_market_entries", lambda *_a, **_k: [])
    monkeypatch.setattr(export_module, "build_exposure_payload", lambda *_a, **_k: None)
    reporters = [
        ("AAPL", "US", date(2026, 12, 22)),
        ("NEXT", "US", date(2026, 12, 29)),
        ("0700.HK", "HK", date(2026, 12, 22)),  # other market
        ("LATER", "US", date(2027, 1, 5)),  # third week
    ]
    with session_factory() as db:
        for symbol, market, earnings in reporters:
            db.add(StockUniverse(symbol=symbol, name=f"{symbol} Inc", market=market, is_active=True))
            db.add(
                StockFundamental(
                    symbol=symbol,
                    next_earnings_date=earnings,
                    event_calendar_as_of_date=date(2026, 12, 21),
                )
            )
        db.add(UserWatchlist(id=7, name="Private Owner List", position=0))
        db.add(WatchlistItem(watchlist_id=7, symbol="AAPL"))
        db.commit()

        payload = service._build_home_payload(  # noqa: SLF001 - verifies export assembly contract
            db=db,
            generated_at="2026-12-23T22:00:00Z",
            latest_run=SimpleNamespace(
                id=1, as_of_date=date(2026, 12, 23), published_at=datetime(2026, 12, 23, 22)
            ),
            market="US",
            scan_manifest={"rows_total": 0, "default_filtered_rows_total": 0, "preview_rows": []},
            breadth_payload={"payload": {"current": {"date": "2026-12-23"}}},
            groups_payload={"payload": {"rankings": {"date": "2026-12-23", "rankings": []}}},
        )

    weeks = payload["earnings_calendar"]["weeks"]
    assert [(w["week_start"], w["week_end"], w["total"]) for w in weeks] == [
        ("2026-12-21", "2026-12-25", 1),
        ("2026-12-28", "2027-01-01", 1),
    ]
    shown = [e["symbol"] for w in weeks for d in w["days"] for e in d["entries"]]
    assert shown == ["AAPL", "NEXT"]
    serialized = json.dumps(payload)
    assert "Private Owner List" not in serialized
    assert "watchlist_ids" not in serialized
    assert "watchlist_names" not in serialized



def _dashboard_row(symbol, **overrides):
    return {
        "symbol": symbol,
        "composite_score": 50.0,
        "minervini_score": 60.0,
        "canslim_score": None,
        "volume": 150_000_000,
        "currency": "USD",
        "market": "US",
        "market_cap": 2_000_000_000,
        "rs_rating": 70,
        "ibd_group_rank": 90,
        **overrides,
    }


def _dashboard_scan_manifest(*, capable=True, presets=None):
    from app.services.preset_screens import (
        PRESET_SCREENS,
        resolve_preset_screens_for_defaults,
    )

    defaults = {"minVolume": 100_000_000}
    return {
        "rows_total": 0,
        "default_filtered_rows_total": 0,
        "preview_rows": [],
        "features": {"opportunity_state": capable},
        "default_filters": defaults,
        "preset_screens": resolve_preset_screens_for_defaults(
            PRESET_SCREENS if presets is None else presets, defaults
        ),
    }


def _build_dashboard_home(service, session_factory, monkeypatch, **kwargs):
    monkeypatch.setattr(export_module, "build_key_market_entries", lambda *a, **k: [])
    monkeypatch.setattr(export_module, "build_exposure_payload", lambda *a, **k: {})
    latest_run = SimpleNamespace(
        id=42,
        as_of_date=date(2026, 4, 18),
        published_at=datetime(2026, 4, 18, 22, 0, 0),
    )
    with session_factory() as db:
        return service._build_home_payload(  # noqa: SLF001 - verifies export assembly contract
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            latest_run=latest_run,
            market="US",
            breadth_payload={"payload": {"current": {"date": "2026-04-18"}}},
            groups_payload={"payload": {"rankings": {"date": "2026-04-18", "rankings": []}}},
            **kwargs,
        )


def test_home_payload_precomputes_dashboard_sections_like_static_home_page(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    rows = [
        _dashboard_row("THIN", composite_score=100.0, volume=1_000_000),
        _dashboard_row("IPO1", composite_score=99.5, minervini_score=None),
        _dashboard_row(
            "0700.HK",
            composite_score=99.0,
            currency="HKD",
            market="HK",
            market_cap=3_900_000_000_000,
            market_cap_usd=500_000_000,
        ),
        _dashboard_row("NVDA", composite_score=98.0, rs_rating=95, ibd_group_rank=10),
        _dashboard_row("AAPL", composite_score=97.0, market_cap=3_000_000_000),
        _dashboard_row(
            "KRX", composite_score=96.0, currency="KRW", market="KR", market_cap=5e12
        ),
        _dashboard_row(
            "LEADNULL", composite_score=None, rs_rating=90, ibd_group_rank=5
        ),
        _dashboard_row(
            "SURV1",
            volume=10_000_000,
            correction_survivor=True,
            resilience_score=80.0,
            action_state="setup_ready",
        ),
        _dashboard_row(
            "SURV2",
            volume=10_000_000,
            correction_survivor=True,
            resilience_score=None,
            action_state="watch",
        ),
        _dashboard_row(
            "SURV3",
            volume=10_000_000,
            correction_survivor=True,
            resilience_score=90.0,
            action_state="exit_risk",
        ),
        *(
            _dashboard_row(f"F{index:02d}", composite_score=40.0 - index)
            for index in range(25)
        ),
    ]
    chart_manifest = {
        "entries": [
            {"symbol": "NVDA", "rank": 1, "path": "markets/us/charts/NVDA.json"},
            {"symbol": "SURV3", "rank": None, "path": "markets/us/charts/SURV3.json"},
            {"symbol": "F24", "rank": 9, "path": "markets/us/charts/F24.json"},
        ],
    }

    payload = _build_dashboard_home(
        service,
        session_factory,
        monkeypatch,
        scan_manifest=_dashboard_scan_manifest(),
        serialized_rows=rows,
        chart_manifest=chart_manifest,
    )
    sections = payload["dashboard_sections"]

    assert sections["default_filters"] == {"minVolume": 100_000_000}
    top = sections["top_candidates"]
    # Volume floor drops THIN; IPO-only composite ranks after core-scored rows;
    # a null composite sorts last.
    assert top["default"][:5] == ["0700.HK", "NVDA", "AAPL", "KRX", "F00"]
    assert len(top["default"]) == 20
    assert "THIN" not in top["default"]
    assert set(top["by_market_cap_min"]) == {
        "100000000", "200000000", "500000000", "1000000000",
        "2000000000", "5000000000", "10000000000",
    }
    # market_cap_usd wins over native HKD market_cap; non-USD native caps
    # without market_cap_usd never pass; USD rows fall back to market_cap.
    assert top["by_market_cap_min"]["500000000"][:3] == ["0700.HK", "NVDA", "AAPL"]
    assert top["by_market_cap_min"]["1000000000"][:2] == ["NVDA", "AAPL"]
    assert "KRX" not in top["by_market_cap_min"]["100000000"]
    assert top["by_market_cap_min"]["5000000000"] == []

    assert sections["leaders"] == {
        "min_volume": 100_000_000,
        "symbols": ["NVDA", "LEADNULL"],
    }
    assert sections["correction_survivors"] == {
        "complete": True,
        "count": 3,
        "counts_by_action_state": {
            "exit_risk": 1,
            "deteriorating": 0,
            "event_risk": 0,
            "extended": 0,
            "data_limited": 0,
            "setup_ready": 1,
            "watch": 1,
        },
        "symbols": ["SURV3", "SURV1", "SURV2"],
    }

    referenced = {
        *top["default"],
        *(symbol for bucket in top["by_market_cap_min"].values() for symbol in bucket),
        *sections["leaders"]["symbols"],
        *sections["correction_survivors"]["symbols"],
    }
    assert set(sections["rows_by_symbol"]) == referenced
    assert "F24" not in referenced
    assert sections["rows_by_symbol"]["0700.HK"]["market_cap_usd"] == 500_000_000
    assert sections["chart_entries"] == [
        {"symbol": "NVDA", "rank": 1, "path": "markets/us/charts/NVDA.json"},
        {"symbol": "SURV3", "rank": None, "path": "markets/us/charts/SURV3.json"},
    ]

    export_module.write_isolated_json(tmp_path / "home.json", payload)
    export_module.assert_live_only_static_isolation(tmp_path)


def test_home_payload_dashboard_survivors_follow_capability_and_preset(
    service_and_session_factory,
    monkeypatch,
):
    service, session_factory = service_and_session_factory
    rows = [_dashboard_row("SURV1", correction_survivor=True, resilience_score=80.0)]

    disabled = _build_dashboard_home(
        service,
        session_factory,
        monkeypatch,
        scan_manifest=_dashboard_scan_manifest(capable=False),
        serialized_rows=rows,
    )
    missing_preset = _build_dashboard_home(
        service,
        session_factory,
        monkeypatch,
        scan_manifest=_dashboard_scan_manifest(presets=[]),
        serialized_rows=rows,
    )
    legacy = _build_dashboard_home(
        service,
        session_factory,
        monkeypatch,
        scan_manifest=_dashboard_scan_manifest(),
    )

    assert disabled["dashboard_sections"]["correction_survivors"] is None
    survivors = missing_preset["dashboard_sections"]["correction_survivors"]
    assert survivors["complete"] is False
    assert survivors["count"] == 0
    assert survivors["symbols"] == []
    assert set(survivors["counts_by_action_state"].values()) == {0}
    assert missing_preset["dashboard_sections"]["leaders"] == {
        "min_volume": None,
        "symbols": [],
    }
    assert missing_preset["dashboard_sections"]["chart_entries"] == []
    assert "dashboard_sections" not in legacy

def test_static_default_min_volume_filters_notional_turnover_not_share_count():
    rows = [
        {"symbol": "LOCAL_LIQUID", "volume": 5_000_000, "avg_volume_shares": 1_000},
        {"symbol": "LOCAL_ILLIQUID", "volume": 1_000, "avg_volume_shares": 10_000_000},
    ]

    filtered = StaticSiteExportService._apply_static_default_filters(  # noqa: SLF001
        rows,
        default_filters={"minVolume": 4_500_000},
    )

    assert [row["symbol"] for row in filtered] == ["LOCAL_LIQUID"]


def test_write_json_replaces_non_finite_numbers_with_null(tmp_path):
    path = tmp_path / "markets" / "my" / "charts" / "1155.KL.json"
    payload = {
        "symbol": "1155.KL",
        "stock_data": {
            "perf_month": float("nan"),
            "week_52_high_distance": float("inf"),
            "week_52_low_distance": float("-inf"),
            "nested": [1.25, float("nan")],
        },
    }

    StaticSiteExportService._write_json(path, payload)  # noqa: SLF001

    text = path.read_text(encoding="utf-8")
    assert "NaN" not in text
    assert "Infinity" not in text
    loaded = json.loads(
        text,
        parse_constant=lambda constant: (_ for _ in ()).throw(
            AssertionError(f"Invalid JSON constant emitted: {constant}")
        ),
    )
    assert loaded["stock_data"]["perf_month"] is None
    assert loaded["stock_data"]["week_52_high_distance"] is None
    assert loaded["stock_data"]["week_52_low_distance"] is None
    assert loaded["stock_data"]["nested"] == [1.25, None]


def test_export_scan_bundle_uses_sg_threshold_for_sg_market(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=21,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            config_json={
                "market": "SG",
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 5000,
            },
            published_at=datetime(2026, 3, 31, 21, 30, 0),
        ),
        pointer_run_id=21,
    )

    rows = [
        SimpleNamespace(index=0, volume=50_000_000),    # SG large-cap turnover
        SimpleNamespace(index=1, volume=5_000_000),     # SG mid-cap turnover
        SimpleNamespace(index=2, volume=1_500_000),     # just above SG threshold
        SimpleNamespace(index=3, volume=500_000),       # below SG threshold
        SimpleNamespace(index=4, volume=None),
    ]
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        lambda self, *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "get_filter_options_for_run",
        lambda self, _run_id: SimpleNamespace(
            ibd_industries=(),
            gics_sectors=(),
            ratings=("Strong Buy",),
        ),
    )
    monkeypatch.setattr(
        service,
        "_serialize_scan_row",
        lambda row: {
            "symbol": f"SG{row.index}",
            "composite_score": 100 - row.index,
            "volume": row.volume,
        },
    )

    with session_factory() as db:
        run = db.get(FeatureRun, 21)
        manifest, _serialized = service._export_scan_bundle(  # noqa: SLF001
            db=db,
            output_dir=tmp_path,
            generated_at="2026-03-31T22:00:00Z",
            run=run,
            market="SG",
        )

    assert manifest["default_filters"] == {"minVolume": 1_300_000}
    leaders_screen = next(
        screen for screen in manifest["preset_screens"]
        if screen["id"] == "leaders_in_leading_groups"
    )
    assert leaders_screen["filters"]["minVolume"] == 1_300_000
    assert manifest["default_filtered_rows_total"] == 3
    assert [row["symbol"] for row in manifest["initial_rows"]] == ["SG0", "SG1", "SG2"]


def test_export_scan_bundle_unknown_market_disables_volume_filter(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=22,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            config_json={
                "market": "ZZ",
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 5000,
            },
            published_at=datetime(2026, 3, 31, 21, 30, 0),
        ),
        pointer_run_id=22,
    )

    rows = [
        SimpleNamespace(index=0, volume=10),
        SimpleNamespace(index=1, volume=None),
    ]
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        lambda self, *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "get_filter_options_for_run",
        lambda self, _run_id: SimpleNamespace(
            ibd_industries=(),
            gics_sectors=(),
            ratings=(),
        ),
    )
    monkeypatch.setattr(
        service,
        "_serialize_scan_row",
        lambda row: {
            "symbol": f"X{row.index}",
            "composite_score": 100 - row.index,
            "volume": row.volume,
        },
    )

    with session_factory() as db:
        run = db.get(FeatureRun, 22)
        manifest, _serialized = service._export_scan_bundle(  # noqa: SLF001
            db=db,
            output_dir=tmp_path,
            generated_at="2026-03-31T22:00:00Z",
            run=run,
            market=None,
        )

    assert manifest["default_filters"] == {"minVolume": None}
    leaders_screen = next(
        screen for screen in manifest["preset_screens"]
        if screen["id"] == "leaders_in_leading_groups"
    )
    assert leaders_screen["filters"]["minVolume"] is None
    assert manifest["default_filtered_rows_total"] == manifest["rows_total"] == 2


def test_export_scan_bundle_sorts_composite_score_across_scan_modes(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=12,
            as_of_date=date(2026, 3, 31),
            run_type="daily_snapshot",
            status="published",
            config_json={
                "market": "US",
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-03-31",
                "rs_universe_size": 5000,
            },
            published_at=datetime(2026, 3, 31, 21, 30, 0),
        ),
        pointer_run_id=12,
    )

    rows = [
        SimpleNamespace(symbol="IPO95", scan_mode="ipo_weighted", composite_score=95.0, volume=150_000_000),
        SimpleNamespace(symbol="FULL80", scan_mode="full", composite_score=80.0, volume=150_000_000),
        SimpleNamespace(symbol="NEW1", scan_mode="listing_only", composite_score=None, volume=None),
        SimpleNamespace(symbol="FULL70", scan_mode="full", composite_score=70.0, volume=150_000_000),
    ]
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "query_all_as_scan_results",
        lambda self, *_args, **_kwargs: rows,
    )
    monkeypatch.setattr(
        export_module.SqlFeatureStoreRepository,
        "get_filter_options_for_run",
        lambda self, _run_id: SimpleNamespace(
            ibd_industries=(),
            gics_sectors=(),
            ratings=("Strong Buy", "Buy", "Insufficient Data"),
        ),
    )
    monkeypatch.setattr(
        service,
        "_serialize_scan_row",
        lambda row: {
            "symbol": row.symbol,
            "scan_mode": row.scan_mode,
            "data_status": "complete" if row.scan_mode == "full" else "insufficient_history",
            "composite_score": row.composite_score,
            "volume": row.volume,
        },
    )

    with session_factory() as db:
        run = db.get(FeatureRun, 12)
        manifest, _serialized = service._export_scan_bundle(
            db=db,
            output_dir=tmp_path,
            generated_at="2026-03-31T22:00:00Z",
            run=run,
            market="US",
        )

    assert [row["symbol"] for row in manifest["initial_rows"]] == ["IPO95", "FULL80", "FULL70"]
    chunk = json.loads((tmp_path / "scan" / "chunks" / "chunk-0001.json").read_text(encoding="utf-8"))
    assert [row["symbol"] for row in chunk["rows"]] == ["IPO95", "FULL80", "FULL70", "NEW1"]


def test_serialize_scan_row_preserves_young_ipo_partial_metrics(service_and_session_factory):
    service, _session_factory = service_and_session_factory
    row = SimpleNamespace(
        symbol="NEWIPO",
        company_name=None,
        composite_score=None,
        rating="Insufficient Data",
        current_price=10.0,
        screeners_run=[],
        extended_fields={
            "data_status": "insufficient_history",
            "is_scannable": False,
            "scan_mode": "listing_only",
            "history_bars": 45,
            "price_sparkline_data": [1.0, 1.01, 1.02],
            "price_trend": 1,
            "price_change_1d": 2.5,
            "rs_sparkline_data": [1.0, 0.99, 1.03],
            "rs_trend": 1,
            "adr_percent": 10.0,
            "rs_rating_1m": 50.0,
            "rs_rating": None,
            "rs_rating_3m": None,
            "rs_rating_12m": None,
        },
    )

    payload = service._serialize_scan_row(row)  # noqa: SLF001 - intentional unit coverage

    assert payload["composite_score"] is None
    assert payload["scan_mode"] == "listing_only"
    assert payload["price_sparkline_data"] == [1.0, 1.01, 1.02]
    assert payload["rs_sparkline_data"] == [1.0, 0.99, 1.03]
    assert payload["price_change_1d"] == 2.5
    assert payload["adr_percent"] == 10.0
    assert payload["rs_rating_1m"] == 50.0
    assert payload["rs_rating"] is None


def test_serialize_scan_row_preserves_compact_opportunity_evidence_only(
    service_and_session_factory,
):
    service, _session_factory = service_and_session_factory
    evidence = {
        "schema_version": 1,
        "policy_version": "correction-survivors-v1",
        "as_of_date": "2026-08-21",
        "market": "US",
        "mic": "XNAS",
        "benchmark_symbol": "SPY",
        "benchmark_as_of_date": "2026-08-21",
        "passed_checks": ["benchmark_leadership"],
        "failed_checks": [],
        "warnings": [],
        "score_pillars": {
            "benchmark_leadership": 20.0,
            "multi_horizon_rs": 17.0,
            "trend_integrity": 20.0,
            "structure_tightness": 17.0,
            "liquidity_freshness": 10.0,
        },
        "metrics": {"benchmark_relative_return_65d": 0.083},
        "data_availability": {"features": "available"},
        "action_reasons": ["survivor", "setup_ready"],
    }
    row = SimpleNamespace(
        symbol="READY",
        composite_score=91.0,
        rating="Strong Buy",
        current_price=101.0,
        screeners_run=["minervini", "setup_engine"],
        extended_fields={
            "correction_survivor": True,
            "resilience_score": 84.0,
            "action_state": "setup_ready",
            "opportunity_state": evidence,
            "se_explain": {"summary": "full setup evidence"},
            "se_candidates": [{"pattern": "vcp"}],
        },
    )

    payload = service._serialize_scan_row(row)  # noqa: SLF001

    assert payload["correction_survivor"] is True
    assert payload["resilience_score"] == 84.0
    assert payload["action_state"] == "setup_ready"
    assert payload["opportunity_state"] == evidence
    assert "se_explain" not in payload
    assert "se_candidates" not in payload



def _materialize_advertised_files(root: Path) -> None:
    """Write minimal JSON for advertised page/asset paths a fixture omits.

    The combiner rejects artifacts whose advertised files are missing or that
    name no RS formula; these combine tests exercise selection, not that
    validation, so a fixture that names no formula gets the balanced one. A
    formula the fixture does name is left alone.
    """
    for metadata_path in root.rglob(STATIC_MARKET_METADATA_FILENAME):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        entry = metadata.get("entry") if isinstance(metadata, dict) else None
        if not isinstance(entry, dict):
            continue
        if "rs_formula_version" not in entry:
            entry["rs_formula_version"] = BALANCED_RS_FORMULA_VERSION
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        scan_manifest = metadata_path.parent / "scan" / "manifest.json"
        if scan_manifest.is_file():
            scan = json.loads(scan_manifest.read_text(encoding="utf-8"))
            if "rs_formula_version" not in scan:
                scan["rs_formula_version"] = BALANCED_RS_FORMULA_VERSION
                scan_manifest.write_text(json.dumps(scan), encoding="utf-8")
        market = str(entry.get("market") or "").lower()
        descriptors = [
            *(entry.get("pages") or {}).values(),
            *(entry.get("assets") or {}).values(),
        ]
        for descriptor in descriptors:
            if not isinstance(descriptor, dict) or "path" not in descriptor:
                continue
            relative = Path(descriptor["path"])
            if relative.parts[:2] == ("markets", market):
                relative = Path(*relative.parts[2:])
            target = metadata_path.parent / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('{"symbols": []}\n', encoding="utf-8")


def test_combine_market_artifacts_builds_manifest_from_subset(tmp_path):
    artifacts_dir = tmp_path / "artifacts"
    us_dir = artifacts_dir / "job-us" / "markets" / "us"
    hk_dir = artifacts_dir / "job-hk" / "markets" / "hk"
    us_dir.mkdir(parents=True)
    hk_dir.mkdir(parents=True)

    (us_dir / "scan").mkdir()
    (hk_dir / "scan").mkdir()
    (us_dir / "scan" / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    (hk_dir / "scan" / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")

    us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-04-04",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"home": {"path": "markets/us/home.json"}, "scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
        "freshness": {"scan_run_id": 11},
    }
    hk_entry = {
        "market": "HK",
        "display_name": "Hong Kong",
        "as_of_date": "2026-04-03",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": False},
        "pages": {"home": {"path": "markets/hk/home.json"}, "scan": {"path": "markets/hk/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/hk/charts/index.json", "limit": 200, "symbols_total": 0}},
        "freshness": {"scan_run_id": 12},
    }

    (us_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-04T22:00:00Z",
                "market": "US",
                "entry": us_entry,
                "warnings": ["US local warning"],
            }
        ),
        encoding="utf-8",
    )
    (hk_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-04T22:00:00Z",
                "market": "HK",
                "entry": hk_entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "combined"
    _materialize_advertised_files(tmp_path)
    sessions = [date(2026, 4, 3), date(2026, 4, 4)]
    calendar = SimpleNamespace(
        last_completed_trading_day=lambda _market: date(2026, 4, 4),
        trading_days=lambda _market, start, end: [
            d for d in sessions if start <= d <= end
        ],
    )
    result = StaticSiteExportService.combine_market_artifacts(
        artifacts_dir, output_dir, calendar=calendar
    )

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert result.manifest == manifest
    assert manifest["default_market"] == "US"
    assert manifest["supported_markets"] == ["US", "HK"]
    assert "JP" in manifest["unavailable_markets"]
    assert manifest["markets"]["US"]["publication"] == {
        "source": "current",
        "session_date": "2026-04-04",
        "session_lag": 0,
        "state": "current",
        "late_after": None,  # this calendar fake has no session closes
    }
    assert manifest["markets"]["HK"]["publication"]["session_lag"] == 1
    assert manifest["markets"]["HK"]["publication"]["state"] == "stale"
    assert manifest["markets"]["US"]["pages"]["scan"]["path"] == "markets/us/scan/manifest.json"
    assert manifest["markets"]["HK"]["pages"]["scan"]["path"] == "markets/hk/scan/manifest.json"
    assert (output_dir / "markets" / "us" / "scan" / "manifest.json").exists()
    assert (output_dir / "markets" / "hk" / "scan" / "manifest.json").exists()
    assert "US local warning" in manifest["warnings"]
    assert any("JP" in warning for warning in manifest["warnings"])
    assert any("TW" in warning for warning in manifest["warnings"])
    _assert_export_has_no_social_keys(output_dir)


def test_combine_rejects_live_only_keys_copied_from_market_artifact(tmp_path):
    artifacts_dir = tmp_path / "artifacts"
    market_dir = artifacts_dir / "job-us" / "markets" / "us"
    (market_dir / "scan").mkdir(parents=True)
    (market_dir / "scan" / "manifest.json").write_text(
        json.dumps(
            {
                "rows_total": 0,
                "source_metrics": {"posts": 2},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
            }
        ),
        encoding="utf-8",
    )
    entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-04-04",
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "features": {"scan": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {},
        "freshness": {"scan_run_id": 11},
    }
    (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-04T22:00:00Z",
                "market": "US",
                "entry": entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(StaticSocialIsolationError, match="source_metrics"):
        StaticSiteExportService.combine_market_artifacts(
            artifacts_dir,
            tmp_path / "combined",
        )


def test_combiner_drops_invalid_optional_contributors_without_dropping_market(
    tmp_path,
):
    artifacts_dir = tmp_path / "artifacts"
    market_dir = artifacts_dir / "job-de" / "markets" / "de"
    (market_dir / "scan").mkdir(parents=True)
    (market_dir / "scan" / "manifest.json").write_text(
        '{"ok": true}\n', encoding="utf-8"
    )
    entry = {
        "market": "DE",
        "display_name": "Germany",
        "as_of_date": "2026-08-28",
        "features": {
            "scan": True,
            "breadth": True,
            "groups": False,
            "charts": False,
        },
        "pages": {
            "scan": {"path": "markets/de/scan/manifest.json"},
            "breadth": {"path": "markets/de/breadth.json"},
        },
        "assets": {
            "charts": {"path": "markets/de/charts/index.json"},
            "breadth_contributors": {
                "index_path": "markets/de/breadth/contributors/index.json"
            },
        },
    }
    (market_dir / "breadth.json").write_text(
        json.dumps(
            {
                "source_revision": "feature-run:DE:2026-08-28|breadth-r3",
                "payload": {
                    "current": {"calculation_revision": 3},
                    "history_90d": [],
                },
            }
        ),
        encoding="utf-8",
    )
    (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-08-28T22:00:00Z",
                "market": "DE",
                "entry": entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    _materialize_advertised_files(tmp_path)
    result = StaticSiteExportService.combine_market_artifacts(
        artifacts_dir,
        tmp_path / "combined",
    )

    assert "DE" in result.manifest["supported_markets"]
    assert "breadth_contributors" not in result.manifest["markets"]["DE"]["assets"]
    assert any(
        "DE breadth contributor asset ignored" in warning
        for warning in result.warnings
    )


def test_unexpected_contributor_export_failure_is_not_swallowed(
    service_and_session_factory,
    tmp_path,
):
    service, _session_factory = service_and_session_factory
    service._breadth_contributor_exporter = SimpleNamespace(
        export=MagicMock(side_effect=OSError("disk full"))
    )

    with pytest.raises(OSError, match="disk full"):
        service._export_breadth_contributors(  # noqa: SLF001
            db=MagicMock(),
            output_dir=tmp_path,
            path_prefix=Path("markets/us"),
            breadth_payload={"available": True},
            market="US",
            warnings=[],
        )


def test_expected_contributor_unavailability_adds_manifest_warning(
    service_and_session_factory,
    tmp_path,
):
    service, _session_factory = service_and_session_factory
    service._breadth_contributor_exporter = SimpleNamespace(
        export=MagicMock(
            side_effect=StaticBreadthContributorUnavailable("snapshot changed")
        )
    )
    warnings = []

    asset = service._export_breadth_contributors(  # noqa: SLF001
        db=MagicMock(),
        output_dir=tmp_path,
        path_prefix=Path("markets/us"),
        breadth_payload={"available": True},
        market="US",
        warnings=warnings,
    )

    assert asset is None
    assert warnings == [
        "Static breadth contributor data unavailable for US: snapshot changed"
    ]


def test_combine_market_artifacts_uses_fallback_only_for_missing_markets(tmp_path):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    output_dir = tmp_path / "combined"

    current_us_dir = current_dir / "static-market-US" / "markets" / "us"
    fallback_us_dir = fallback_dir / "static-market-US" / "markets" / "us"
    fallback_hk_dir = fallback_dir / "static-market-HK" / "markets" / "hk"
    for market_dir in (current_us_dir, fallback_us_dir, fallback_hk_dir):
        (market_dir / "scan").mkdir(parents=True)
        (market_dir / "scan" / "manifest.json").write_text(
            json.dumps({"source": str(market_dir)}),
            encoding="utf-8",
        )

    current_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-04-05",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    fallback_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-04-04",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    fallback_hk_entry = {
        "market": "HK",
        "display_name": "Hong Kong",
        "as_of_date": "2026-04-03",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": False},
        "pages": {"scan": {"path": "markets/hk/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/hk/charts/index.json", "limit": 200, "symbols_total": 0}},
    }

    for market_dir, market, entry in (
        (current_us_dir, "US", current_us_entry),
        (fallback_us_dir, "US", fallback_us_entry),
        (fallback_hk_dir, "HK", fallback_hk_entry),
    ):
        (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": STATIC_SITE_SCHEMA_VERSION,
                    "generated_at": "2026-04-05T22:00:00Z",
                    "market": market,
                    "entry": entry,
                    "warnings": [],
                }
            ),
            encoding="utf-8",
        )

    _materialize_advertised_files(tmp_path)
    result = StaticSiteExportService.combine_market_artifacts(
        current_dir,
        output_dir,
        fallback_artifacts_dir=fallback_dir,
    )

    manifest = result.manifest
    assert manifest["supported_markets"] == ["US", "HK"]
    assert manifest["markets"]["US"]["as_of_date"] == "2026-04-05"
    assert manifest["markets"]["HK"]["as_of_date"] == "2026-04-03"
    assert json.loads((output_dir / "markets" / "us" / "scan" / "manifest.json").read_text(encoding="utf-8")) == {
        "source": str(current_us_dir),
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
    }
    assert json.loads((output_dir / "markets" / "hk" / "scan" / "manifest.json").read_text(encoding="utf-8")) == {
        "source": str(fallback_hk_dir),
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
    }
    assert "HK reused from a previous static-site market artifact because the current run produced no artifact." in manifest["warnings"]
    assert not any(warning.startswith("US reused from previous") for warning in manifest["warnings"])


def test_combine_market_artifacts_uses_newer_fallback_for_rewound_current_market(tmp_path):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    output_dir = tmp_path / "combined"

    current_us_dir = current_dir / "static-market-US" / "markets" / "us"
    fallback_us_dir = fallback_dir / "static-market-US" / "markets" / "us"
    for market_dir in (current_us_dir, fallback_us_dir):
        (market_dir / "scan").mkdir(parents=True)
        (market_dir / "scan" / "manifest.json").write_text(
            json.dumps({"source": str(market_dir)}),
            encoding="utf-8",
        )

    current_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-07-31",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    fallback_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-08-03",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }

    for market_dir, entry in (
        (current_us_dir, current_us_entry),
        (fallback_us_dir, fallback_us_entry),
    ):
        (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": STATIC_SITE_SCHEMA_VERSION,
                    "generated_at": "2026-08-03T22:00:00Z",
                    "market": "US",
                    "entry": entry,
                    "warnings": [],
                }
            ),
            encoding="utf-8",
        )

    _materialize_advertised_files(tmp_path)
    result = StaticSiteExportService.combine_market_artifacts(
        current_dir,
        output_dir,
        fallback_artifacts_dir=fallback_dir,
    )

    manifest = result.manifest
    assert manifest["markets"]["US"]["as_of_date"] == "2026-08-03"
    assert json.loads((output_dir / "markets" / "us" / "scan" / "manifest.json").read_text(encoding="utf-8")) == {
        "source": str(fallback_us_dir),
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
    }
    assert (
        "US reused from a previous static-site market artifact because it is newer "
        "than the current artifact."
    ) in manifest["warnings"]


def test_combine_market_artifacts_rejects_a_legacy_current_before_selecting_a_newer_fallback(
    tmp_path,
):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    output_dir = tmp_path / "combined"

    current_us_dir = current_dir / "static-market-US" / "markets" / "us"
    fallback_us_dir = fallback_dir / "static-market-US" / "markets" / "us"
    for market_dir, formula_version in (
        (current_us_dir, "legacy-linear-v1"),
        (fallback_us_dir, BALANCED_RS_FORMULA_VERSION),
    ):
        (market_dir / "scan").mkdir(parents=True)
        (market_dir / "scan" / "manifest.json").write_text(
            json.dumps({"rs_formula_version": formula_version}),
            encoding="utf-8",
        )

    current_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-08-03",
        "rs_formula_version": "legacy-linear-v1",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    fallback_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-08-04",
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "features": {"scan": True, "breadth": False, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }

    for market_dir, entry in (
        (current_us_dir, current_us_entry),
        (fallback_us_dir, fallback_us_entry),
    ):
        (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": STATIC_SITE_SCHEMA_VERSION,
                    "generated_at": "2026-08-03T22:00:00Z",
                    "market": "US",
                    "entry": entry,
                    "warnings": [],
                }
            ),
            encoding="utf-8",
        )

    _materialize_advertised_files(tmp_path)
    with pytest.raises(StaticArtifactIncompatibleError, match="US current artifact uses incompatible RS formula"):
        StaticSiteExportService.combine_market_artifacts(
            current_dir,
            output_dir,
            fallback_artifacts_dir=fallback_dir,
            required_markets={"US"},
        )

    assert not output_dir.exists()


def test_combine_market_artifacts_rejects_legacy_fallback_when_current_missing(tmp_path):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    output_dir = tmp_path / "combined"

    fallback_us_dir = fallback_dir / "static-market-US" / "markets" / "us"
    (fallback_us_dir / "scan").mkdir(parents=True)
    (fallback_us_dir / "scan" / "manifest.json").write_text(
        json.dumps({"rs_formula_version": "legacy-linear-v1"}),
        encoding="utf-8",
    )
    fallback_us_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-08-04",
        "rs_formula_version": "legacy-linear-v1",
        "features": {"scan": True, "breadth": True, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    (fallback_us_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-08-04T22:00:00Z",
                "market": "US",
                "entry": fallback_us_entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    _materialize_advertised_files(tmp_path)
    with pytest.raises(NoPublishedStaticMarketArtifact, match="US"):
        StaticSiteExportService.combine_market_artifacts(
            current_dir,
            output_dir,
            fallback_artifacts_dir=fallback_dir,
            required_markets={"US"},
        )

    assert not output_dir.exists()


def test_combine_market_artifacts_accepts_fallback_when_current_is_empty(tmp_path):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    fallback_jp_dir = fallback_dir / "static-market-JP" / "markets" / "jp"
    output_dir = tmp_path / "combined"

    current_dir.mkdir()
    (fallback_jp_dir / "scan").mkdir(parents=True)
    (fallback_jp_dir / "scan" / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    fallback_entry = {
        "market": "JP",
        "display_name": "Japan",
        "as_of_date": "2026-04-03",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": False},
        "pages": {"scan": {"path": "markets/jp/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/jp/charts/index.json", "limit": 200, "symbols_total": 0}},
    }
    (fallback_jp_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-03T22:00:00Z",
                "market": "JP",
                "entry": fallback_entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    _materialize_advertised_files(tmp_path)
    result = StaticSiteExportService.combine_market_artifacts(
        current_dir,
        output_dir,
        fallback_artifacts_dir=fallback_dir,
    )

    assert result.manifest["supported_markets"] == ["JP"]
    assert (output_dir / "markets" / "jp" / "scan" / "manifest.json").exists()
    # With no current artifacts (the static-site publisher), every market is a
    # fallback, so no per-market reuse warning is emitted (#499).
    assert not any("reused from a previous" in warning for warning in result.warnings)


def test_combine_market_artifacts_rejects_fallback_with_mismatched_schema(tmp_path):
    current_dir = tmp_path / "current"
    fallback_dir = tmp_path / "fallback"
    current_us_dir = current_dir / "static-market-US" / "markets" / "us"
    fallback_jp_dir = fallback_dir / "static-market-JP" / "markets" / "jp"
    output_dir = tmp_path / "combined"

    (current_us_dir / "scan").mkdir(parents=True)
    (current_us_dir / "scan" / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    (fallback_jp_dir / "scan").mkdir(parents=True)
    (fallback_jp_dir / "scan" / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
    current_entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-04-05",
        "features": {"scan": True, "breadth": True, "groups": False, "charts": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json", "limit": 200, "symbols_total": 1}},
    }
    fallback_entry = {
        "market": "JP",
        "display_name": "Japan",
        "as_of_date": "2026-04-03",
        "features": {"scan": True, "breadth": False, "groups": False, "charts": False},
        "pages": {"scan": {"path": "markets/jp/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/jp/charts/index.json", "limit": 200, "symbols_total": 0}},
    }
    (current_us_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-05T22:00:00Z",
                "market": "US",
                "entry": current_entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )
    (fallback_jp_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": "static-site-v1",
                "generated_at": "2026-04-03T22:00:00Z",
                "market": "JP",
                "entry": fallback_entry,
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    _materialize_advertised_files(tmp_path)
    with pytest.raises(RuntimeError, match="schema_version"):
        StaticSiteExportService.combine_market_artifacts(
            current_dir,
            output_dir,
            fallback_artifacts_dir=fallback_dir,
        )

    assert not output_dir.exists()


def test_collect_market_artifacts_rejects_cross_formula_fallback(tmp_path):
    artifacts_dir = tmp_path / "fallback"
    market_dir = artifacts_dir / "static-market-JP" / "markets" / "jp"
    market_dir.mkdir(parents=True)
    (market_dir / STATIC_MARKET_METADATA_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": STATIC_SITE_SCHEMA_VERSION,
                "generated_at": "2026-04-03T22:00:00Z",
                "market": "JP",
                "entry": {
                    "market": "JP",
                    "as_of_date": "2026-04-03",
                    "rs_formula_version": "legacy-linear-v1",
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(StaticArtifactIncompatibleError, match="incompatible RS formula"):
        StaticSiteExportService.combine_market_artifacts(
            artifacts_dir,
            tmp_path / "combined",
            required_markets={"JP"},
        )


def test_build_manifest_orders_india_between_hk_and_jp():
    market_entries = {
        "US": {
            "market": "US",
            "display_name": "United States",
            "as_of_date": "2026-04-04",
            "features": {"scan": True, "breadth": True, "groups": True, "charts": True},
            "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
            "assets": {"charts": {"path": "markets/us/charts/index.json"}},
        },
        "IN": {
            "market": "IN",
            "display_name": "India",
            "as_of_date": "2026-04-04",
            "features": {"scan": True, "breadth": True, "groups": False, "charts": True},
            "pages": {"scan": {"path": "markets/in/scan/manifest.json"}},
            "assets": {"charts": {"path": "markets/in/charts/index.json"}},
        },
        "HK": {
            "market": "HK",
            "display_name": "Hong Kong",
            "as_of_date": "2026-04-04",
            "features": {"scan": True, "breadth": False, "groups": False, "charts": False},
            "pages": {"scan": {"path": "markets/hk/scan/manifest.json"}},
            "assets": {"charts": {"path": "markets/hk/charts/index.json"}},
        },
    }

    manifest = StaticSiteExportService._build_manifest(
        market_entries=market_entries,
        generated_at="2026-04-04T22:00:00Z",
        warnings=[],
    )

    assert manifest["supported_markets"] == ["US", "HK", "IN"]
    assert list(manifest["markets"]) == ["US", "HK", "IN"]


def test_build_manifest_adds_global_assets_only_at_root():
    entry = {
        "market": "US",
        "display_name": "United States",
        "as_of_date": "2026-09-15",
        "features": {"scan": True},
        "pages": {"scan": {"path": "markets/us/scan/manifest.json"}},
        "assets": {"charts": {"path": "markets/us/charts/index.json"}},
    }

    manifest = StaticSiteExportService._build_manifest(
        market_entries={"US": entry},
        generated_at="2026-09-16T09:00:00Z",
        warnings=[],
        global_assets={"cot": {"path": "cot/index.json"}},
    )

    assert manifest["assets"]["cot"] == {"path": "cot/index.json"}
    assert "cot" not in manifest["markets"]["US"]["assets"]


def test_optional_section_translates_rrg_unavailability(
    service_and_session_factory,
):
    service, _session_factory = service_and_session_factory
    warnings: list[str] = []

    def unavailable_rrg():
        raise StaticGroupsRRGUnavailableError(
            section="US rrg",
            reason_code=StaticGroupsRRGUnavailableReason.INSUFFICIENT_HISTORY,
            reason="RRG history is too short.",
        )

    payload = service._build_optional_section_payload(  # noqa: SLF001
        section="US rrg",
        warnings=warnings,
        generated_at="2026-04-02T22:00:00Z",
        expected_as_of_date=date(2026, 4, 2),
        build=unavailable_rrg,
    )

    assert payload["available"] is False
    assert payload["message"] == "RRG history is too short."
    assert warnings == [
        "Static US rrg data unavailable for 2026-04-02: RRG history is too short."
    ]


def test_export_marks_optional_sections_unavailable_without_aborting(
    service_and_session_factory,
    monkeypatch,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=12,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
            config_json={
                "universe": {"market": "US"},
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_as_of_date": "2026-04-02",
                "rs_universe_size": 2,
            },
        ),
        pointer_run_id=12,
    )

    scan_manifest = {
        "schema_version": "static-scan-v1",
        "generated_at": "2026-04-02T22:00:00Z",
        "as_of_date": "2026-04-02",
        "run_id": 12,
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "market_rs_run_id": 42,
        "rs_as_of_date": "2026-04-02",
        "rs_universe_size": 2,
        "rows_total": 2,
        "default_filtered_rows_total": 1,
        "chunks": [{"path": "scan/chunks/chunk-0001.json", "count": 2}],
        "preview_rows": [{"symbol": "NVDA", "composite_score": 97.5}],
    }
    chart_manifest = {
        "path": "charts/index.json",
        "limit": 200,
        "symbols_total": 1,
        "available": True,
        "skipped_symbols": [],
    }

    monkeypatch.setattr(service, "_load_scan_export_source", lambda *_args, **_kwargs: ([], SimpleNamespace()))
    monkeypatch.setattr(service, "_export_scan_bundle", lambda **_kwargs: (scan_manifest, []))
    monkeypatch.setattr(service, "_export_chart_bundle", lambda **_kwargs: chart_manifest)
    monkeypatch.setattr(
        service,
        "_build_breadth_payload",
        lambda **_kwargs: (_ for _ in ()).throw(
            StaticSiteSectionUnavailableError(
                section="breadth",
                reason="No breadth snapshot is available for static-site export date 2026-04-02 (latest snapshot date: none).",
            )
        ),
    )
    monkeypatch.setattr(
        service,
        "_build_groups_payload",
        lambda **_kwargs: (_ for _ in ()).throw(
            StaticSiteSectionUnavailableError(
                section="groups",
                reason="No group rankings are available for static-site export date 2026-04-02.",
            )
        ),
    )

    output_dir = tmp_path / "static-data"
    result = service.export(output_dir)

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    breadth = json.loads((output_dir / "markets" / "us" / "breadth.json").read_text(encoding="utf-8"))
    groups = json.loads((output_dir / "markets" / "us" / "groups.json").read_text(encoding="utf-8"))
    home = json.loads((output_dir / "markets" / "us" / "home.json").read_text(encoding="utf-8"))

    assert result.manifest == manifest
    assert manifest["features"]["breadth"] is False
    assert manifest["features"]["groups"] is False
    assert manifest["markets"]["US"]["features"]["breadth"] is False
    assert manifest["markets"]["US"]["features"]["groups"] is False
    assert manifest["markets"]["US"]["market_rs_run_id"] == 42
    assert manifest["markets"]["US"]["rs_as_of_date"] == "2026-04-02"
    assert manifest["markets"]["US"]["rs_universe_size"] == 2
    assert len(manifest["warnings"]) == 3
    assert any("Static US rrg data unavailable" in warning for warning in manifest["warnings"])
    assert breadth["available"] is False
    assert breadth["expected_as_of_date"] == "2026-04-02"
    assert "No breadth snapshot is available" in breadth["message"]
    assert breadth["payload"] == {}
    assert groups["available"] is False
    assert groups["expected_as_of_date"] == "2026-04-02"
    assert "No group rankings are available" in groups["message"]
    assert groups["payload"] == {}
    assert home["freshness"]["breadth_latest_date"] is None
    assert home["freshness"]["groups_latest_date"] is None
    assert home["top_groups"] == []


def test_build_breadth_payload_rejects_market_without_breadth_capability(
    service_and_session_factory,
):
    """Break caught: unsupported markets reaching the breadth policy factory."""
    service, session_factory = service_and_session_factory

    with session_factory() as db, pytest.raises(
        StaticSiteSectionUnavailableError,
        match="Market AU does not support breadth",
    ):
        service._build_breadth_payload(  # noqa: SLF001 - regression coverage
            db=db,
            generated_at="2026-08-21T22:00:00Z",
            expected_as_of_date=date(2026, 8, 21),
            market="AU",
            serialized_rows=[{"symbol": "BHP.AX"}],
        )


def test_build_breadth_payload_requires_target_date(service_and_session_factory, monkeypatch):
    service, _session_factory = service_and_session_factory

    monkeypatch.setattr(
        service._ui_snapshot_service,
        "publish_breadth_bootstrap",
        lambda market="US": SimpleNamespace(
            to_dict=lambda: {
                "published_at": "2026-04-02T22:00:00Z",
                "source_revision": "breadth:2026-04-02",
                "payload": {"current": {"date": "2026-04-01"}},
            }
        ),
    )

    with pytest.raises(StaticSiteSectionUnavailableError, match="No breadth snapshot is available"):
        service._build_breadth_payload(  # noqa: SLF001 - intentional unit coverage
            generated_at="2026-04-02T22:00:00Z",
            expected_as_of_date=date(2026, 4, 2),
        )


def test_build_breadth_payload_serialized_rows_emit_market_benchmark_overlay(
    service_and_session_factory,
):
    _service, session_factory = service_and_session_factory
    _insert_common_stock_universe(
        session_factory,
        market="HK",
        symbols=("0700.HK",),
    )
    idx = pd.date_range("2026-03-01", "2026-04-24", freq="D")

    def history_frame(start_price: float) -> pd.DataFrame:
        closes = [start_price + index for index in range(len(idx))]
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 1 for value in closes],
                "Low": [value - 1 for value in closes],
                "Close": closes,
                "Adj Close": closes,
                "Volume": [1000] * len(idx),
            },
            index=idx,
        )

    histories = {
        "^HSI": history_frame(18000.0),
        "0700.HK": history_frame(100.0),
    }
    service = StaticSiteExportService(
        session_factory,
        price_cache=_FakePriceCache(
            lambda symbols, *, period: {
                symbol: histories.get(symbol) for symbol in symbols
            }
        ),
        fundamentals_cache=object(),
        benchmark_cache=_FakeBenchmarkCache("^HSI"),
        breadth_engine_input_factory=StaticBreadthEngineInputFactory(),
    )

    payload = service._build_breadth_payload(  # noqa: SLF001 - intentional unit coverage
        generated_at="2026-04-24T22:00:00Z",
        expected_as_of_date=date(2026, 4, 24),
        market="HK",
        serialized_rows=[{"symbol": "0700.HK"}],
    )

    breadth_payload = payload["payload"]
    assert breadth_payload["current"]["market"] == "HK"
    assert breadth_payload["summary"]["market"] == "HK"
    assert breadth_payload["benchmark_symbol"] == "^HSI"
    assert breadth_payload["benchmark_overlay"] == breadth_payload["spy_overlay"]
    assert breadth_payload["benchmark_overlay"][-1]["date"] == "2026-04-24"
    # Group attribution is US-only in the first cut.
    assert breadth_payload["group_attribution"]["available"] is False


def test_build_breadth_payload_uses_full_common_stock_universe_not_scan_rows(
    service_and_session_factory,
):
    _service, session_factory = service_and_session_factory
    idx = pd.date_range("2026-03-01", "2026-04-24", freq="D")
    close = pd.Series(100.0, index=idx)
    history = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Adj Close": close,
            "Volume": 100_000,
        },
        index=idx,
    )
    with session_factory() as db:
        db.add_all(
            [
                StockUniverse(symbol="AAA", name="AAA", market="US"),
                StockUniverse(symbol="BBB", name="BBB", market="US"),
                StockUniverse(
                    symbol="ETF",
                    name="ETF",
                    market="US",
                    is_common_stock=False,
                ),
            ]
        )
        db.commit()

    requested_periods = []

    def cached_histories(symbols, *, period):
        requested_periods.append((tuple(symbols), period))
        return {symbol: history for symbol in symbols}

    service = StaticSiteExportService(
        session_factory,
        price_cache=_FakePriceCache(cached_histories),
        fundamentals_cache=object(),
        benchmark_cache=_FakeBenchmarkCache(),
    )

    payload = service._build_breadth_payload(  # noqa: SLF001 - regression coverage
        generated_at="2026-04-24T22:00:00Z",
        expected_as_of_date=date(2026, 4, 24),
        market="US",
        serialized_rows=[{"symbol": "AAA"}],
    )

    current = payload["payload"]["current"]
    assert current["broad_universe_count"] == 2
    assert current["eligibility_signature"] == breadth_eligibility_signature(
        ("AAA", "BBB")
    )
    assert (("AAA", "BBB"), "2y") in requested_periods
    signatures = payload["_contributor_calculation_signatures"]
    assert len(signatures["2026-04-24"]) == 64


def test_build_breadth_payload_uses_builder_cache_dependencies_without_rebinding(
    service_and_session_factory,
):
    service, _session_factory = service_and_session_factory
    _insert_common_stock_universe(
        _session_factory,
        market="HK",
        symbols=("0700.HK",),
    )
    idx = pd.date_range("2026-03-01", "2026-04-24", freq="D")

    def history_frame(start_price: float) -> pd.DataFrame:
        closes = [start_price + index for index in range(len(idx))]
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 1 for value in closes],
                "Low": [value - 1 for value in closes],
                "Close": closes,
                "Adj Close": closes,
                "Volume": [1000] * len(idx),
            },
            index=idx,
        )

    histories = {
        "^HSI": history_frame(18000.0),
        "0700.HK": history_frame(100.0),
    }
    service._breadth_builder = StaticBreadthSectionBuilder(
        ui_snapshot_service=service._ui_snapshot_service,
        price_cache=_FakePriceCache(
            lambda symbols, *, period: {
                symbol: histories.get(symbol) for symbol in symbols
            }
        ),
        benchmark_cache=SimpleNamespace(
            get_benchmark_candidates=lambda market: ("^HSI",),
            get_benchmark_symbol=lambda market: "^HSI",
        ),
        engine_input_factory=StaticBreadthEngineInputFactory(),
    )

    payload = service._build_breadth_payload(  # noqa: SLF001 - regression coverage
        generated_at="2026-04-24T22:00:00Z",
        expected_as_of_date=date(2026, 4, 24),
        market="HK",
        serialized_rows=[{"symbol": "0700.HK"}],
    )

    assert payload["payload"]["benchmark_symbol"] == "^HSI"


def test_build_breadth_payload_includes_us_group_attribution(
    service_and_session_factory,
):
    _service, session_factory = service_and_session_factory
    _insert_common_stock_universe(
        session_factory,
        market="US",
        symbols=("AAPL", "BANK", "FLAT", "NOGRP", "PLTR"),
    )
    # Mirror a normal two-year cache with rows older than the canonical
    # calculation window and its feature warm-up.
    idx = pd.date_range(end="2026-04-24", periods=400, freq="D")

    def flat_frame(price: float) -> pd.DataFrame:
        closes = [price] * len(idx)
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 1 for value in closes],
                "Low": [value - 1 for value in closes],
                "Close": closes,
                "Adj Close": closes,
                "Volume": [100_000] * len(idx),
            },
            index=idx,
        )

    def gapping_frame(direction: str) -> pd.DataFrame:
        # Holds at 100 until the second-to-last day, then jumps ±10% on the
        # final session so only 2026-04-24 produces a mover.
        closes = [100.0] * len(idx)
        closes[-1] = 110.0 if direction == "up" else 90.0
        volume = [100_000] * len(idx)
        volume[-1] = 200_000
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 1 for value in closes],
                "Low": [value - 1 for value in closes],
                "Close": closes,
                "Adj Close": closes,
                "Volume": volume,
            },
            index=idx,
        )

    histories = {
        "PLTR": gapping_frame("up"),
        "AAPL": gapping_frame("up"),
        "BANK": gapping_frame("down"),
        "FLAT": flat_frame(100.0),  # No 4% move at all
        "NOGRP": gapping_frame("up"),
    }
    price_histories = {"SPY": flat_frame(400.0), **histories}
    service = StaticSiteExportService(
        session_factory,
        price_cache=_FakePriceCache(
            lambda symbols, *, period: {
                symbol: price_histories.get(symbol) for symbol in symbols
            }
        ),
        fundamentals_cache=object(),
        benchmark_cache=_FakeBenchmarkCache(),
    )

    serialized_rows = [
        {
            "symbol": "PLTR",
            "company_name": "Palantir Technologies",
            "ibd_industry_group": "Computer Software-Database",
        },
        {
            "symbol": "AAPL",
            "company_name": "Apple Inc.",
            "ibd_industry_group": "Computer Software-Database",
        },
        {
            "symbol": "BANK",
            "company_name": "Big Bank",
            "ibd_industry_group": "Banks-Money Center",
        },
        {
            "symbol": "FLAT",
            "company_name": "No Move Corp",
            "ibd_industry_group": "Retail-Apparel",
        },
        {
            "symbol": "NOGRP",
            "company_name": "Ungrouped Inc",
            "ibd_industry_group": None,
        },
    ]
    _insert_breadth_contributors(
        session_factory,
        calculation_date=date(2026, 4, 24),
        contributors=(
            ("PLTR", "Computer Software-Database", 10.0, "up_4pct"),
            ("AAPL", "Computer Software-Database", 10.0, "up_4pct"),
            ("BANK", "Banks-Money Center", -10.0, "down_4pct"),
            ("NOGRP", None, 10.0, "up_4pct"),
        ),
    )

    payload = service._build_breadth_payload(  # noqa: SLF001 - intentional unit coverage
        generated_at="2026-04-24T22:00:00Z",
        expected_as_of_date=date(2026, 4, 24),
        market="US",
        serialized_rows=serialized_rows,
    )

    attribution = payload["payload"]["group_attribution"]
    assert attribution["available"] is True, attribution
    assert attribution["market"] == "US"
    assert attribution["threshold_pct"] == 4.0
    assert attribution["latest_date"] == "2026-04-24"
    assert attribution["lookback_days"] == 10
    # history is newest-first
    latest = attribution["history"][0]
    assert latest["date"] == "2026-04-24"
    assert latest["stocks_up_4pct"] == 3  # PLTR, AAPL, NOGRP
    assert latest["stocks_down_4pct"] == 1  # BANK

    groups_by_name = {row["group"]: row for row in latest["groups"]}
    assert "Computer Software-Database" in groups_by_name
    assert groups_by_name["Computer Software-Database"]["up_count"] == 2
    assert {s["symbol"] for s in groups_by_name["Computer Software-Database"]["up_stocks"]} == {
        "PLTR",
        "AAPL",
    }
    assert groups_by_name["Banks-Money Center"]["down_count"] == 1
    assert groups_by_name["No Group"]["up_count"] == 1
    assert groups_by_name["No Group"]["up_stocks"][0]["symbol"] == "NOGRP"
    # FLAT didn't move 4%, so Retail-Apparel should not appear.
    assert "Retail-Apparel" not in groups_by_name


def test_group_attribution_queries_snapshots_for_the_exported_date_window(
    service_and_session_factory,
):
    """Catches newer snapshots hiding valid attribution for an older export."""
    service, session_factory = service_and_session_factory
    target_date = date(2026, 4, 1)
    _insert_breadth_contributors(
        session_factory,
        calculation_date=target_date,
        contributors=(("AAPL", "Computer Software-Database", 8.0, "up_4pct"),),
    )
    for offset in range(1, 11):
        _insert_breadth_contributors(
            session_factory,
            calculation_date=target_date + timedelta(days=offset),
            contributors=(),
        )

    with session_factory() as db:
        attribution = service._breadth_builder._build_group_attribution(  # noqa: SLF001
            db=db,
            market="US",
            ordered_dates=[target_date],
            metrics_by_date={
                target_date: {"stocks_up_4pct": 1, "stocks_down_4pct": 0}
            },
        )

    assert attribution["available"] is True
    assert attribution["latest_date"] == target_date.isoformat()
    assert attribution["history"][0]["stocks_up_4pct"] == 1


def test_group_attribution_is_unavailable_when_snapshot_counts_drift_from_static_history(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    target_date = date(2026, 4, 1)
    _insert_breadth_contributors(
        session_factory,
        calculation_date=target_date,
        contributors=(("AAPL", "Computer Software-Database", 8.0, "up_4pct"),),
    )

    with session_factory() as db:
        attribution = service._breadth_builder._build_group_attribution(  # noqa: SLF001
            db=db,
            market="US",
            ordered_dates=[target_date],
            metrics_by_date={
                target_date: {"stocks_up_4pct": 2, "stocks_down_4pct": 0}
            },
        )

    assert attribution["available"] is False
    assert "generated breadth history" in attribution["reason"].lower()


def test_group_attribution_rejects_equal_counts_from_different_contributors(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    target_date = date(2026, 4, 1)
    _insert_breadth_contributors(
        session_factory,
        calculation_date=target_date,
        contributors=(("AAA", "Software", 8.0, "up_4pct"),),
    )
    expected_signature = contributor_calculation_signature(
        (
            BreadthContributor(
                symbol="BBB",
                company_name=None,
                ibd_industry_group="No Group",
                daily_change_pct=8.0,
                signals=MappingProxyType({"up_4pct": 8.0}),
            ),
        )
    )

    with session_factory() as db:
        attribution = service._breadth_builder._build_group_attribution(  # noqa: SLF001
            db=db,
            market="US",
            ordered_dates=[target_date],
            metrics_by_date={
                target_date: {"stocks_up_4pct": 1, "stocks_down_4pct": 0}
            },
            expected_calculation_signatures={
                target_date.isoformat(): expected_signature
            },
        )

    assert attribution["available"] is False
    assert "generated breadth calculation" in attribution["reason"].lower()


def test_group_attribution_preserves_missing_zero_mover_dates(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    mover_date = date(2026, 4, 1)
    zero_mover_date = date(2026, 4, 2)
    _insert_breadth_contributors(
        session_factory,
        calculation_date=mover_date,
        contributors=(("AAPL", "Computer Software-Database", 8.0, "up_4pct"),),
    )

    with session_factory() as db:
        attribution = service._breadth_builder._build_group_attribution(  # noqa: SLF001
            db=db,
            market="US",
            ordered_dates=[mover_date, zero_mover_date],
            metrics_by_date={
                mover_date: {"stocks_up_4pct": 1, "stocks_down_4pct": 0},
                zero_mover_date: {"stocks_up_4pct": 0, "stocks_down_4pct": 0},
            },
        )

    assert attribution["available"] is True
    assert attribution["latest_date"] == zero_mover_date.isoformat()
    assert [day["date"] for day in attribution["history"]] == [
        zero_mover_date.isoformat(),
        mover_date.isoformat(),
    ]
    assert attribution["history"][0] == {
        "date": zero_mover_date.isoformat(),
        "stocks_up_4pct": 0,
        "stocks_down_4pct": 0,
        "groups": [],
    }


def test_build_breadth_payload_marks_attribution_unavailable_when_no_movers(
    service_and_session_factory,
):
    """History rows can be present yet all-zero — that must still flag unavailable."""
    _service, session_factory = service_and_session_factory
    _insert_common_stock_universe(
        session_factory,
        market="US",
        symbols=("FLAT1", "FLAT2"),
    )
    idx = pd.date_range("2026-03-01", "2026-04-24", freq="D")

    def flat_frame(price: float) -> pd.DataFrame:
        closes = [price] * len(idx)
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 1 for value in closes],
                "Low": [value - 1 for value in closes],
                "Close": closes,
                "Adj Close": closes,
                "Volume": [100_000] * len(idx),
            },
            index=idx,
        )

    service = StaticSiteExportService(
        session_factory,
        price_cache=_FakePriceCache(
            lambda symbols, *, period: {
                symbol: flat_frame(400.0 if symbol == "SPY" else 100.0)
                for symbol in symbols
            }
        ),
        fundamentals_cache=object(),
        benchmark_cache=_FakeBenchmarkCache(),
    )
    _insert_breadth_contributors(
        session_factory,
        calculation_date=date(2026, 4, 24),
        contributors=(),
    )

    payload = service._build_breadth_payload(  # noqa: SLF001 - intentional unit coverage
        generated_at="2026-04-24T22:00:00Z",
        expected_as_of_date=date(2026, 4, 24),
        market="US",
        serialized_rows=[
            {"symbol": "FLAT1", "ibd_industry_group": "Software"},
            {"symbol": "FLAT2", "ibd_industry_group": "Banks"},
        ],
    )

    attribution = payload["payload"]["group_attribution"]
    assert attribution["available"] is False
    assert "no 4%+ movers" in attribution["reason"].lower()


def test_export_rejects_legacy_unscoped_run_for_market_bundle(
    service_and_session_factory,
    tmp_path,
):
    service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=21,
            as_of_date=date(2026, 4, 3),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 3, 21, 30, 0),
        ),
        pointer_run_id=21,
    )

    with pytest.raises(NoPublishedStaticMarketArtifact) as exc_info:
        service.export(tmp_path / "static-data", markets=("IN",))

    assert exc_info.value.markets == ("IN",)
    assert "No market-scoped published feature runs" in str(exc_info.value)


def test_serialize_history_bars_clamps_to_end_date_and_skips_nan_rows(service_and_session_factory):
    _service, _session_factory = service_and_session_factory
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, float("nan"), 104.0],
            "High": [101.0, 102.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 103.5, 104.5],
            "Volume": [1000, 1100, 1200, 1300],
        },
        index=pd.to_datetime(["2026-03-01", "2026-04-01", "2026-04-02", "2026-04-03"]),
    )

    payload = StaticBreadthSectionBuilder._serialize_history_bars(  # noqa: SLF001
        frame,
        period_days=10,
        end_date=date(2026, 4, 2),
    )

    assert payload == [
        {
            "date": "2026-04-01",
            "open": 101.0,
            "high": 102.0,
            "low": 100.0,
            "close": 101.5,
            "volume": 1100,
        },
    ]


def test_select_market_run_series_normalizes_market_to_uppercase(service_and_session_factory):
    _, session_factory = service_and_session_factory
    run_us_latest = FeatureRun(
        id=31,
        as_of_date=date(2026, 4, 3),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 3, 21, 30, 0),
        config_json={"universe": {"market": "US"}},
    )
    run_us_previous = FeatureRun(
        id=30,
        as_of_date=date(2026, 4, 2),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 2, 21, 30, 0),
        config_json={"universe": {"market": "US"}},
    )
    run_hk = FeatureRun(
        id=29,
        as_of_date=date(2026, 4, 1),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 1, 21, 30, 0),
        config_json={"universe": {"market": "HK"}},
    )
    _insert_runs(session_factory, run_us_latest, run_us_previous, run_hk)

    with session_factory() as db:
        market_runs = select_market_run_series(
            db,
            market="us",
            latest_run=run_us_latest,
            min_runs=2,
        )

    assert [run.id for run in market_runs] == [31, 30]


def test_select_market_run_series_deduplicates_same_day_reruns(service_and_session_factory):
    _, session_factory = service_and_session_factory
    latest_us_run = FeatureRun(
        id=41,
        as_of_date=date(2026, 4, 3),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 3, 22, 30, 0),
        config_json={"universe": {"market": "US"}},
    )
    rerun_same_day = FeatureRun(
        id=40,
        as_of_date=date(2026, 4, 3),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 3, 21, 30, 0),
        config_json={"universe": {"market": "US"}},
    )
    previous_day = FeatureRun(
        id=39,
        as_of_date=date(2026, 4, 2),
        run_type="daily_snapshot",
        status="published",
        published_at=datetime(2026, 4, 2, 21, 30, 0),
        config_json={"universe": {"market": "US"}},
    )
    _insert_runs(session_factory, latest_us_run, rerun_same_day, previous_day)

    with session_factory() as db:
        market_runs = select_market_run_series(
            db,
            market="US",
            latest_run=latest_us_run,
            min_runs=2,
        )

    assert [run.id for run in market_runs] == [41, 39]


def test_compute_breadth_metrics_uses_full_history_for_shifted_ranges(service_and_session_factory):
    _service, _session_factory = service_and_session_factory
    all_dates = pd.date_range("2025-10-01", periods=200, freq="D")
    canonical_dates = [ts.date() for ts in all_dates[-120:]]
    closes = [100.0 * (1.02 ** index) for index, _ in enumerate(all_dates)]
    close = pd.Series(closes, index=all_dates)
    price_data = {
        "AAA": pd.DataFrame(
            {
                "Open": close,
                "High": close + 1.0,
                "Low": close - 1.0,
                "Close": close,
                "Adj Close": close,
                "Volume": 100_000,
            },
            index=all_dates,
        ),
    }

    builder = StaticBreadthSectionBuilder(
        ui_snapshot_service=object(),
        price_cache=object(),
        benchmark_cache=object(),
    )
    metrics = builder._compute_breadth_metrics_by_date(  # noqa: SLF001
        canonical_dates,
        price_data,
    )

    oldest_history_date = canonical_dates[30]
    assert metrics[oldest_history_date]["stocks_up_25pct_quarter"] == 1
    assert metrics[oldest_history_date]["stocks_up_25pct_month"] == 1


def test_build_groups_payload_has_explicit_feature_run_contract(service_and_session_factory):
    service, _session_factory = service_and_session_factory

    params = signature(service._build_groups_payload).parameters  # noqa: SLF001 - intentional contract coverage

    assert "current_rows" not in params
    assert params["market"].default is Parameter.empty
    assert params["latest_run"].default is Parameter.empty
    assert params["formula_version"].default is Parameter.empty
    assert params["serialized_rows"].default is Parameter.empty
    assert "compute_group_rankings_from_serialized_rows" not in getsource(
        StaticSiteExportService
    )


def test_build_groups_rrg_payload_emits_available_scopes(service_and_session_factory, monkeypatch):
    _service, session_factory = service_and_session_factory

    class _FakeRRGService:
        def get_rrg_scopes(self, db, *, market, scopes, as_of_date=None):  # noqa: ARG002
            assert market == "HK"
            assert scopes == ("groups", "sectors")
            assert as_of_date == date(2026, 4, 18)
            return {
                "groups": {
                    "date": "2026-04-18",
                    "market": "HK",
                    "scope": "groups",
                    "groups": [
                        {
                            "industry_group": "Internet Services",
                            "rank": 1,
                            "num_stocks": 9,
                            "avg_rs_rating": 82.0,
                            "quadrant": "Leading",
                            "is_provisional": False,
                            "current": {"date": "2026-04-12", "x": 104.0, "y": 103.0},
                            "tail": [{"date": "2026-04-12", "x": 104.0, "y": 103.0}],
                        }
                    ],
                },
                "sectors": {
                    "date": "2026-04-18",
                    "market": "HK",
                    "scope": "sectors",
                    "groups": [],
                },
            }

    monkeypatch.setattr(
        StaticGroupsRRGPayloadBuilder,
        "_preflight_tables",
        lambda self, db, market: None,  # noqa: ARG005
    )
    builder = StaticGroupsRRGPayloadBuilder(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        rrg_service=_FakeRRGService(),
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
    )

    with session_factory() as db:
        payload = builder.build(
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            expected_as_of_date=date(2026, 4, 18),
            market="HK",
        )

    assert payload["available_scopes"] == ["groups"]
    assert payload["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
    assert payload["payload"]["groups"]["groups"][0]["industry_group"] == "Internet Services"


def test_build_groups_rrg_payload_rejects_date_mismatch(
    service_and_session_factory,
    monkeypatch,
):
    _service, session_factory = service_and_session_factory

    class _FakeRRGService:
        def get_rrg_scopes(self, db, *, market, scopes, as_of_date=None):  # noqa: ARG002
            assert as_of_date == date(2026, 4, 18)
            return {
                "groups": {
                    "date": "2026-04-19",
                    "market": "HK",
                    "scope": "groups",
                    "groups": [
                        {
                            "industry_group": "Internet Services",
                            "rank": 1,
                            "num_stocks": 9,
                            "avg_rs_rating": 82.0,
                            "quadrant": "Leading",
                            "is_provisional": False,
                            "current": {"date": "2026-04-19", "x": 104.0, "y": 103.0},
                            "tail": [{"date": "2026-04-19", "x": 104.0, "y": 103.0}],
                        }
                    ],
                },
                "sectors": {
                    "date": "2026-04-19",
                    "market": "HK",
                    "scope": "sectors",
                    "groups": [],
                },
            }

    monkeypatch.setattr(
        StaticGroupsRRGPayloadBuilder,
        "_preflight_tables",
        lambda self, db, market: None,  # noqa: ARG005
    )
    builder = StaticGroupsRRGPayloadBuilder(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        rrg_service=_FakeRRGService(),
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
    )

    with session_factory() as db, pytest.raises(
        StaticGroupsRRGUnavailableError,
        match="2026-04-18",
    ):
        builder.build(
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            expected_as_of_date=date(2026, 4, 18),
            market="HK",
        )


def test_build_groups_rrg_payload_requests_only_market_supported_scopes(
    service_and_session_factory,
    monkeypatch,
):
    _service, session_factory = service_and_session_factory

    class _FakeRRGService:
        def get_rrg_scopes(self, db, *, market, scopes, as_of_date=None):  # noqa: ARG002
            assert market == "TW"
            assert scopes == ("groups",)
            assert as_of_date == date(2026, 4, 18)
            return {
                "groups": {
                    "date": "2026-04-18",
                    "market": "TW",
                    "scope": "groups",
                    "groups": [
                        {
                            "industry_group": "Semiconductors",
                            "rank": 1,
                            "num_stocks": 12,
                            "avg_rs_rating": 82.0,
                            "quadrant": "Leading",
                            "is_provisional": False,
                            "current": {"date": "2026-04-12", "x": 104.0, "y": 103.0},
                            "tail": [{"date": "2026-04-12", "x": 104.0, "y": 103.0}],
                        }
                    ],
                },
            }

    monkeypatch.setattr(
        StaticGroupsRRGPayloadBuilder,
        "_preflight_tables",
        lambda self, db, market: None,  # noqa: ARG005
    )
    builder = StaticGroupsRRGPayloadBuilder(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        rrg_service=_FakeRRGService(),
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
    )

    with session_factory() as db:
        payload = builder.build(
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            expected_as_of_date=date(2026, 4, 18),
            market="TW",
        )

    assert payload["available_scopes"] == ["groups"]
    assert set(payload["payload"]) == {"groups"}


@pytest.mark.parametrize("market", ["HK", "IN", "JP", "TW"])
def test_static_rrg_preflight_needs_no_database_tables_for_group_only_markets(market):
    builder = StaticGroupsRRGPayloadBuilder(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        rrg_service=object(),
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
    )

    assert builder._required_table_names(market) == ()  # noqa: SLF001


def test_static_groups_rrg_builder_propagates_sql_errors_after_preflight(
    service_and_session_factory,
    monkeypatch,
):
    _service, session_factory = service_and_session_factory

    class _FakeRRGService:
        def get_rrg_scopes(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise SQLAlchemyError("no such table: feature_runs")

    monkeypatch.setattr(
        StaticGroupsRRGPayloadBuilder,
        "_preflight_tables",
        lambda self, db, market: None,  # noqa: ARG005
    )
    builder = StaticGroupsRRGPayloadBuilder(
        schema_version=STATIC_SITE_SCHEMA_VERSION,
        rrg_service=_FakeRRGService(),
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
    )

    with session_factory() as db, pytest.raises(SQLAlchemyError, match="feature_runs"):
        builder.build(
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            expected_as_of_date=date(2026, 4, 18),
            market="HK",
        )


def test_rrg_payload_source_propagates_non_missing_table_sql_errors(
    service_and_session_factory,
):
    _service, session_factory = service_and_session_factory

    class _FakeSource:
        def build(self, **kwargs):  # noqa: ANN003
            raise SQLAlchemyError("connection failed")

    service = StaticSiteExportService(
        session_factory,
        rrg_payload_source=_FakeSource(),
    )

    with session_factory() as db, pytest.raises(SQLAlchemyError, match="connection failed"):
        service._rrg_payload_source.build(  # noqa: SLF001
            db=db,
            generated_at="2026-04-18T22:00:00Z",
            expected_as_of_date=date(2026, 4, 18),
            market="HK",
            formula_version=BALANCED_RS_FORMULA_VERSION,
        )


def test_export_chart_bundle_writes_top_ranked_payloads_with_sidebar_metadata(
    service_and_session_factory,
    tmp_path,
):
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=17,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=17,
    )

    def make_price_frame(closes: list[float]) -> pd.DataFrame:
        dates = _recent_chart_dates(len(closes))
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [close + 1 for close in closes],
                "Low": [close - 1 for close in closes],
                "Close": closes,
                "Volume": [1000000 + index for index, _ in enumerate(closes)],
            },
            index=dates,
        )

    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            "NVDA": make_price_frame([101.0, 102.5, 103.0]),
            "MSFT": make_price_frame([201.0, 202.0, 204.0]),
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {
            "NVDA": {"symbol": "NVDA", "description": "AI chip leader", "pe_ratio": 45.2},
            "MSFT": {"symbol": "MSFT", "description": "Enterprise software", "pe_ratio": 31.4},
        }
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
    )

    rows = [
        SimpleNamespace(
            symbol="NVDA",
            composite_score=97.5,
            rating="Strong Buy",
            current_price=103.0,
            screeners_run=["minervini", "setup_engine"],
            extended_fields={
                "company_name": "NVIDIA Corporation",
                "ibd_industry_group": "Semiconductors",
                "ibd_group_rank": 1,
                "gics_sector": "Technology",
                "gics_industry": "Semiconductors",
                "adr_percent": 3.8,
                "eps_rating": 94,
                "rs_rating": 96.0,
                "rs_rating_1m": 95.0,
                "rs_rating_3m": 94.0,
                "rs_rating_12m": 97.0,
                "rs_trend": 1,
                "stage": 2,
                "market_cap": 3000000000000,
                "ma_alignment": True,
                "passes_template": True,
                "eps_growth_qq": 62.0,
                "sales_growth_qq": 44.0,
            },
        ),
        SimpleNamespace(
            symbol="MSFT",
            composite_score=92.1,
            rating="Buy",
            current_price=204.0,
            screeners_run=["minervini"],
            extended_fields={
                "company_name": "Microsoft Corporation",
                "ibd_industry_group": "Software",
                "ibd_group_rank": 7,
                "gics_sector": "Technology",
                "gics_industry": "Software",
                "adr_percent": 2.1,
                "eps_rating": 88,
                "rs_rating": 91.0,
                "rs_rating_1m": 90.0,
                "rs_rating_3m": 89.0,
                "rs_rating_12m": 93.0,
                "rs_trend": 1,
                "stage": 2,
                "market_cap": 2800000000000,
                "ma_alignment": True,
                "passes_template": True,
                "eps_growth_qq": 18.0,
                "sales_growth_qq": 13.0,
            },
        ),
    ]

    with session_factory() as db:
        run = db.get(FeatureRun, 17)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))
    nvda_payload = json.loads((tmp_path / "charts" / "NVDA.json").read_text(encoding="utf-8"))

    assert manifest["available"] is True
    assert manifest["symbols_total"] == 2
    assert index_payload["symbols"][0]["symbol"] == "NVDA"
    assert index_payload["symbols"][0]["path"] == "charts/NVDA.json"
    assert nvda_payload["stock_data"]["company_name"] == "NVIDIA Corporation"
    assert nvda_payload["stock_data"]["ibd_group_rank"] == 1
    assert nvda_payload["fundamentals"]["description"] == "AI chip leader"
    assert nvda_payload["bars"][-1]["close"] == 103.0


def test_export_chart_bundle_backfills_past_skipped_symbols_to_fill_limit(
    service_and_session_factory,
    tmp_path,
):
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=18,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=18,
    )

    def make_price_frame(close: float) -> pd.DataFrame:
        dates = _recent_chart_dates(2)
        return pd.DataFrame(
            {
                "Open": [close - 1, close],
                "High": [close, close + 1],
                "Low": [close - 2, close - 1],
                "Close": [close - 0.5, close],
                "Volume": [1000000, 1100000],
            },
            index=dates,
        )

    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            "NVDA": None,
            "MSFT": make_price_frame(204.0),
            "AAPL": make_price_frame(175.0),
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {symbol: {"symbol": symbol} for symbol in symbols}
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        chart_config=StaticChartBundleConfig(chart_limit=2, lookup_batch_size=2),
    )

    rows = [
        SimpleNamespace(symbol="NVDA", composite_score=99.0, rating="Strong Buy", current_price=0.0, screeners_run=[], extended_fields={}),
        SimpleNamespace(symbol="MSFT", composite_score=98.0, rating="Buy", current_price=0.0, screeners_run=[], extended_fields={}),
        SimpleNamespace(symbol="AAPL", composite_score=97.0, rating="Buy", current_price=0.0, screeners_run=[], extended_fields={}),
    ]

    with session_factory() as db:
        run = db.get(FeatureRun, 18)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))

    assert manifest["symbols_total"] == 2
    assert [entry["symbol"] for entry in index_payload["symbols"]] == ["MSFT", "AAPL"]
    assert [entry["rank"] for entry in index_payload["symbols"]] == [2, 3]
    assert index_payload["skipped_symbols"] == ["NVDA"]


def test_export_chart_bundle_uses_sorted_scan_order_for_primary_chart_selection(
    service_and_session_factory,
    tmp_path,
):
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=21,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=21,
    )

    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            symbol: _make_chart_price_frame(100.0 + index)
            for index, symbol in enumerate(symbols)
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {s: {"symbol": s} for s in symbols}
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        chart_config=StaticChartBundleConfig(chart_limit=1, lookup_batch_size=2),
    )

    rows = [
        SimpleNamespace(
            symbol="LOW",
            composite_score=10.0,
            rating="Watch",
            current_price=90.0,
            screeners_run=[],
            extended_fields={},
        ),
        SimpleNamespace(
            symbol="HIGH",
            composite_score=99.0,
            rating="Strong Buy",
            current_price=120.0,
            screeners_run=[],
            extended_fields={},
        ),
    ]
    serialized_rows = [
        {"symbol": "HIGH", "composite_score": 99.0, "scan_mode": "full"},
        {"symbol": "LOW", "composite_score": 10.0, "scan_mode": "full"},
    ]

    with session_factory() as db:
        run = db.get(FeatureRun, 21)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
            serialized_rows=serialized_rows,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))

    assert manifest["symbols_total"] == 1
    assert [entry["symbol"] for entry in index_payload["symbols"]] == ["HIGH"]
    assert [entry["rank"] for entry in index_payload["symbols"]] == [1]


def _recent_chart_dates(periods: int) -> pd.DatetimeIndex:
    # The chart exporter keeps bars within STATIC_CHART_PERIOD_DAYS of the
    # wall clock, so fixed fixture dates silently age out of the window.
    return pd.date_range(end=pd.Timestamp.now().normalize(), periods=periods, freq="D")


def _make_chart_price_frame(close: float = 100.0) -> pd.DataFrame:
    dates = _recent_chart_dates(2)
    return pd.DataFrame(
        {
            "Open": [close - 1, close],
            "High": [close, close + 1],
            "Low": [close - 2, close - 1],
            "Close": [close - 0.5, close],
            "Volume": [1_000_000, 1_100_000],
        },
        index=dates,
    )


def test_export_chart_bundle_expands_coverage_for_preset_screens(
    service_and_session_factory,
    tmp_path,
):
    """Pass 2 should export charts for preset top-N matches that fall
    outside the composite-score top-N covered by Pass 1, so selective or
    orthogonally-ranked presets (e.g. 97 Club) get full chart coverage.
    """
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=19,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=19,
    )

    # Tight Pass 1 limit forces the GAIN* rows to rely on Pass 2 expansion.
    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            symbol: _make_chart_price_frame(100.0 + i)
            for i, symbol in enumerate(symbols)
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {s: {"symbol": s} for s in symbols}
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        chart_config=StaticChartBundleConfig(
            chart_limit=1,
            lookup_batch_size=5,
            preset_top_n=5,
        ),
    )

    # NVDA has the highest composite score but a small perfDay (won't match
    # the 4% Gainers preset). GAIN* rows invert that — they rely on Pass 2.
    rows = [
        SimpleNamespace(
            symbol="NVDA",
            composite_score=99.0,
            rating="Strong Buy",
            current_price=100.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 2.0},
        ),
        SimpleNamespace(
            symbol="GAIN1",
            composite_score=50.0,
            rating="Buy",
            current_price=101.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 12.0},
        ),
        SimpleNamespace(
            symbol="GAIN2",
            composite_score=49.0,
            rating="Buy",
            current_price=102.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 9.0},
        ),
        SimpleNamespace(
            symbol="GAIN3",
            composite_score=48.0,
            rating="Hold",
            current_price=103.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 7.0},
        ),
    ]

    serialized_rows = [
        {"symbol": "NVDA", "composite_score": 99.0, "price_change_1d": 2.0},
        {"symbol": "GAIN1", "composite_score": 50.0, "price_change_1d": 12.0},
        {"symbol": "GAIN2", "composite_score": 49.0, "price_change_1d": 9.0},
        {"symbol": "GAIN3", "composite_score": 48.0, "price_change_1d": 7.0},
    ]

    with session_factory() as db:
        run = db.get(FeatureRun, 19)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
            serialized_rows=serialized_rows,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))
    symbols_in_order = [entry["symbol"] for entry in index_payload["symbols"]]

    assert symbols_in_order[0] == "NVDA"
    assert index_payload["symbols"][0]["rank"] == 1
    assert set(symbols_in_order[1:]) == {"GAIN1", "GAIN2", "GAIN3"}
    for entry in index_payload["symbols"][1:]:
        assert entry["rank"] is None

    assert manifest["symbols_total"] == 4
    assert manifest["available"] is True
    gain1_payload = json.loads((tmp_path / "charts" / "GAIN1.json").read_text(encoding="utf-8"))
    assert gain1_payload["rank"] is None
    assert gain1_payload["symbol"] == "GAIN1"


def test_export_chart_bundle_skips_preset_symbols_without_cached_prices(
    service_and_session_factory,
    tmp_path,
):
    """Symbols skipped in Pass 1 for lack of cached prices should not be
    re-attempted in Pass 2 (they're already tracked in skipped_symbols).
    """
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=20,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=20,
    )

    # NOCACHE has no cached prices but matches the 4% Gainers preset —
    # Pass 2 must honor the skipped_symbols exclusion and not re-attempt.
    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            "NVDA": _make_chart_price_frame(),
            "NOCACHE": None,
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {s: {"symbol": s} for s in symbols}
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        chart_config=StaticChartBundleConfig(
            chart_limit=5,
            lookup_batch_size=5,
            preset_top_n=5,
        ),
    )

    rows = [
        SimpleNamespace(
            symbol="NVDA",
            composite_score=99.0,
            rating="Strong Buy",
            current_price=100.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 1.0},
        ),
        SimpleNamespace(
            symbol="NOCACHE",
            composite_score=10.0,
            rating="Hold",
            current_price=50.0,
            screeners_run=[],
            extended_fields={"price_change_1d": 15.0},
        ),
    ]
    serialized_rows = [
        {"symbol": "NVDA", "composite_score": 99.0, "price_change_1d": 1.0},
        {"symbol": "NOCACHE", "composite_score": 10.0, "price_change_1d": 15.0},
    ]

    with session_factory() as db:
        run = db.get(FeatureRun, 20)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
            serialized_rows=serialized_rows,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))
    exported = [e["symbol"] for e in index_payload["symbols"]]

    assert exported == ["NVDA"]
    assert index_payload["skipped_symbols"] == ["NOCACHE"]
    assert manifest["symbols_total"] == 1


def test_export_chart_bundle_expands_coverage_for_top_groups_constituents(
    service_and_session_factory,
    tmp_path,
):
    """Pass 3 should export charts for every constituent of the top-N IBD
    industry groups even when those symbols fall outside the composite-score
    top-N from Pass 1 and the preset-screen expansion from Pass 2.
    """
    _service, session_factory = service_and_session_factory
    _insert_runs(
        session_factory,
        FeatureRun(
            id=21,
            as_of_date=date(2026, 4, 2),
            run_type="daily_snapshot",
            status="published",
            published_at=datetime(2026, 4, 2, 21, 30, 0),
        ),
        pointer_run_id=21,
    )

    price_cache = _FakePriceCache(
        get_many_cached_only=lambda symbols, period="2y": {
            symbol: _make_chart_price_frame(100.0 + i)
            for i, symbol in enumerate(symbols)
        }
    )
    fundamentals_cache = SimpleNamespace(
        get_many_cached_only=lambda symbols: {s: {"symbol": s} for s in symbols}
    )
    service = _service_with_static_caches(
        session_factory,
        price_cache=price_cache,
        fundamentals_cache=fundamentals_cache,
        chart_config=StaticChartBundleConfig(
            chart_limit=1,
            lookup_batch_size=5,
            preset_top_n=0,
            top_group_count=2,
        ),
    )

    rows = [
        SimpleNamespace(
            symbol="NVDA",
            composite_score=99.0,
            rating="Strong Buy",
            current_price=100.0,
            screeners_run=[],
            extended_fields={},
        ),
        SimpleNamespace(
            symbol="GROUP_A1",
            composite_score=20.0,
            rating="Hold",
            current_price=50.0,
            screeners_run=[],
            extended_fields={},
        ),
        SimpleNamespace(
            symbol="GROUP_B1",
            composite_score=15.0,
            rating="Hold",
            current_price=40.0,
            screeners_run=[],
            extended_fields={},
        ),
        SimpleNamespace(
            symbol="OUTSIDE_TOP",
            composite_score=10.0,
            rating="Hold",
            current_price=30.0,
            screeners_run=[],
            extended_fields={},
        ),
    ]
    serialized_rows = [
        {"symbol": "NVDA", "composite_score": 99.0},
        {"symbol": "GROUP_A1", "composite_score": 20.0},
        {"symbol": "GROUP_B1", "composite_score": 15.0},
        {"symbol": "OUTSIDE_TOP", "composite_score": 10.0},
    ]

    groups_payload = {
        "available": True,
        "payload": {
            "group_details": {
                "Group A": {
                    "current_rank": 1,
                    "stocks": [{"symbol": "NVDA"}, {"symbol": "GROUP_A1"}],
                },
                "Group B": {
                    "current_rank": 2,
                    "stocks": [{"symbol": "GROUP_B1"}],
                },
                "Group C": {
                    "current_rank": 3,
                    "stocks": [{"symbol": "OUTSIDE_TOP"}],
                },
            },
        },
    }

    with session_factory() as db:
        run = db.get(FeatureRun, 21)
        manifest = service._export_chart_bundle(  # noqa: SLF001 - intentional unit coverage
            output_dir=tmp_path,
            generated_at="2026-04-02T22:00:00Z",
            run=run,
            rows=rows,
            serialized_rows=serialized_rows,
            groups_payload=groups_payload,
        )

    index_payload = json.loads((tmp_path / "charts" / "index.json").read_text(encoding="utf-8"))
    exported = {entry["symbol"] for entry in index_payload["symbols"]}

    assert exported == {"NVDA", "GROUP_A1", "GROUP_B1"}
    assert "OUTSIDE_TOP" not in exported
    assert manifest["symbols_total"] == 3


def test_build_key_market_entries_skips_change_when_latest_close_is_null(service_and_session_factory):
    # Shared DB-backed builder used by the live Daily Snapshot endpoint;
    # must mirror the exporter's null-close semantics.
    from datetime import timedelta

    _service, session_factory = service_and_session_factory

    with session_factory() as db:
        db.add_all(
            [
                # Within the builder's calendar window (it looks back ~60 days).
                StockPrice(symbol="SPY", date=date.today() - timedelta(days=2), close=500.0),
                StockPrice(symbol="SPY", date=date.today() - timedelta(days=1), close=None),
            ]
        )
        db.commit()

        markets = build_key_market_entries(db, "US")

    spy = next(item for item in markets if item["symbol"] == "SPY")
    assert spy["latest_close"] is None
    assert spy["change_1d"] is None


def test_key_market_entries_include_india_defaults(service_and_session_factory):
    _service, session_factory = service_and_session_factory

    markets = _empty_key_market_entries(session_factory, "IN")

    assert [item["symbol"] for item in markets] == ["^NSEI", "NIFTYBEES.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
    assert all(item["currency"] == "INR" for item in markets)


def test_key_market_entries_include_canada_defaults(service_and_session_factory):
    _service, session_factory = service_and_session_factory

    markets = _empty_key_market_entries(session_factory, "CA")

    assert [item["symbol"] for item in markets] == ["^GSPTSE", "XIU.TO", "RY.TO", "SHOP.TO", "CNR.TO"]
    assert all(item["currency"] == "CAD" for item in markets)


def test_key_market_entries_include_singapore_defaults(service_and_session_factory):
    _service, session_factory = service_and_session_factory

    markets = _empty_key_market_entries(session_factory, "SG")

    assert [item["symbol"] for item in markets] == [
        "^STI",
        "ES3.SI",
        "D05.SI",
        "C6L.SI",
        "Z74.SI",
        "O39.SI",
        "U11.SI",
    ]
    assert all(item["currency"] == "SGD" for item in markets)


def _balanced_feature_run(
    *,
    run_id: int = 3,
    as_of_date: date = date(2026, 4, 10),
    market_rs_run_id: int = 42,
) -> FeatureRun:
    return FeatureRun(
        id=run_id,
        as_of_date=as_of_date,
        run_type="daily_snapshot",
        status="published",
        published_at=datetime.combine(as_of_date, datetime.min.time()),
        config_json={
            "universe": {"market": "US"},
            "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
            "market_rs_run_id": market_rs_run_id,
            "rs_as_of_date": as_of_date.isoformat(),
            "rs_universe_size": 5000,
        },
    )


def _market_rs_run(*, run_id: int, as_of_date: date) -> MarketRsRun:
    return MarketRsRun(
        id=run_id,
        market="US",
        as_of_date=as_of_date,
        formula_version=BALANCED_RS_FORMULA_VERSION,
        status="completed",
        benchmark_symbol="SPY",
        benchmark_as_of_date=as_of_date,
        universe_hash=f"universe-{run_id}",
        expected_symbol_count=5000,
        eligible_symbol_count=5000,
        excluded_symbol_count=0,
        diagnostics_json={
            "price_basis": BALANCED_RS_PRICE_BASIS,
            "rs_snapshot_schema_version": BALANCED_RS_SNAPSHOT_SCHEMA_VERSION,
        },
    )


def _group_rank(
    *,
    group: str,
    ranking_date: date,
    rank: int,
    avg_rs: float,
    run_id: int,
    avg_rs_1m: float = 34.5,
    avg_rs_3m: float = 57.75,
) -> IBDGroupRank:
    return IBDGroupRank(
        market="US",
        industry_group=group,
        date=ranking_date,
        rank=rank,
        avg_rs_rating=avg_rs,
        avg_rs_rating_1m=avg_rs_1m,
        avg_rs_rating_3m=avg_rs_3m,
        median_rs_rating=avg_rs,
        weighted_avg_rs_rating=avg_rs,
        rs_std_dev=1.5,
        num_stocks=4,
        num_stocks_rs_above_80=2,
        top_symbol="AAA",
        top_rs_rating=98,
        rs_formula_version=BALANCED_RS_FORMULA_VERSION,
        market_rs_run_id=run_id,
    )


def _build_balanced_groups_payload(service, db, latest_run):
    return service._build_groups_payload(  # noqa: SLF001 - intentional unit coverage
        db=db,
        generated_at="2026-04-10T22:00:00Z",
        expected_as_of_date=latest_run.as_of_date,
        market="US",
        latest_run=latest_run,
        formula_version=BALANCED_RS_FORMULA_VERSION,
        serialized_rows=[
            {
                "symbol": "AAA",
                "company_name": "AAA Corp",
                "ibd_industry_group": "Semiconductors",
                "rs_rating": 3.0,
                "rs_rating_1m": 2.0,
                "rs_rating_3m": 1.0,
                "composite_score": 90.0,
            }
        ],
    )


def test_build_groups_payload_uses_exact_stored_snapshot_and_matches_live(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    latest_run = _balanced_feature_run()
    with session_factory() as db:
        db.add_all(
            [
                _market_rs_run(run_id=41, as_of_date=date(2026, 4, 9)),
                _market_rs_run(run_id=42, as_of_date=date(2026, 4, 10)),
                _group_rank(
                    group="Semiconductors",
                    ranking_date=date(2026, 4, 9),
                    rank=1,
                    avg_rs=70.0,
                    run_id=41,
                ),
                _group_rank(
                    group="Semiconductors",
                    ranking_date=date(2026, 4, 10),
                    rank=1,
                    avg_rs=81.25,
                    run_id=42,
                ),
                StockUniverse(symbol="AAA", name="AAA Corp", market="US"),
            ]
        )
        db.commit()

        live = export_module.get_group_rank_service().get_current_rankings(
            db,
            market="US",
            calculation_date=date(2026, 4, 10),
        )
        artifact = _build_balanced_groups_payload(service, db, latest_run)

    assert artifact["schema_version"] == "static-site-v3"
    assert artifact["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
    assert artifact["market_rs_run_id"] == 42
    assert artifact["rs_as_of_date"] == "2026-04-10"
    assert artifact["rs_universe_size"] == 5000
    static = artifact["payload"]["rankings"]["rankings"]
    parity_fields = (
        "industry_group",
        "rank",
        "avg_rs_rating",
        "avg_rs_rating_1m",
        "avg_rs_rating_3m",
        "num_stocks",
        "top_symbol",
        "rs_formula_version",
        "market_rs_run_id",
    )
    assert [tuple(row[field] for field in parity_fields) for row in static] == [
        tuple(row[field] for field in parity_fields) for row in live
    ]
    assert static[0]["avg_rs_rating"] == 81.25
    assert static[0]["avg_rs_rating_1m"] == 34.5
    assert static[0]["avg_rs_rating_3m"] == 57.75
    assert artifact["payload"]["group_details"]["Semiconductors"]["history"] == [
        {
            "date": "2026-04-10",
            "rank": 1,
            "avg_rs_rating": 81.25,
            "avg_rs_rating_1m": 34.5,
            "avg_rs_rating_3m": 57.75,
            "num_stocks": 4,
        },
        {
            "date": "2026-04-09",
            "rank": 1,
            "avg_rs_rating": 70.0,
            "avg_rs_rating_1m": 34.5,
            "avg_rs_rating_3m": 57.75,
            "num_stocks": 4,
        },
    ]


def test_build_groups_payload_rejects_missing_exact_snapshot(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    latest_run = _balanced_feature_run()
    with session_factory() as db:
        db.add(_market_rs_run(run_id=42, as_of_date=date(2026, 4, 10)))
        db.commit()
        with pytest.raises(StaticSiteSectionUnavailableError, match="exact.*2026-04-10") as exc_info:
            _build_balanced_groups_payload(service, db, latest_run)

    assert exc_info.value.section == "groups"


def test_build_groups_payload_rejects_mixed_market_rs_runs(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    latest_run = _balanced_feature_run()
    with session_factory() as db:
        db.add_all(
            [
                _market_rs_run(run_id=42, as_of_date=date(2026, 4, 10)),
                _market_rs_run(run_id=43, as_of_date=date(2026, 4, 9)),
                _group_rank(
                    group="Semiconductors",
                    ranking_date=date(2026, 4, 10),
                    rank=1,
                    avg_rs=81.25,
                    run_id=42,
                ),
                _group_rank(
                    group="Software",
                    ranking_date=date(2026, 4, 10),
                    rank=2,
                    avg_rs=75.0,
                    run_id=43,
                ),
            ]
        )
        db.commit()
        with pytest.raises(StaticSiteSectionUnavailableError, match="mix Market RS run IDs") as exc_info:
            _build_balanced_groups_payload(service, db, latest_run)

    assert exc_info.value.section == "groups"


def test_build_groups_payload_rejects_market_rs_run_date_mismatch(
    service_and_session_factory,
):
    service, session_factory = service_and_session_factory
    latest_run = _balanced_feature_run()
    with session_factory() as db:
        db.add_all(
            [
                _market_rs_run(run_id=42, as_of_date=date(2026, 4, 9)),
                _group_rank(
                    group="Semiconductors",
                    ranking_date=date(2026, 4, 10),
                    rank=1,
                    avg_rs=81.25,
                    run_id=42,
                ),
            ]
        )
        db.commit()
        with pytest.raises(StaticSiteSectionUnavailableError, match="wrong Market RS run") as exc_info:
            _build_balanced_groups_payload(service, db, latest_run)

    assert exc_info.value.section == "groups"


def test_build_dashboard_sections_breaks_symbol_ties_in_code_point_order_at_cutoff():
    from app.services.static_home_dashboard_sections import build_dashboard_sections

    lead_rows = [
        {
            "symbol": f"A{i:02d}",
            "composite_score": 99.0 - i * 0.1,
            "minervini_score": 80.0,
            "volume": 200_000_000,
        }
        for i in range(19)
    ]
    tied_rows = [
        {"symbol": "BRK_B", "composite_score": 90.0, "minervini_score": 80.0, "volume": 200_000_000},
        {"symbol": "BRK.B", "composite_score": 90.0, "minervini_score": 80.0, "volume": 200_000_000},
        {"symbol": "BRK-B", "composite_score": 90.0, "minervini_score": 80.0, "volume": 200_000_000},
    ]

    sections = build_dashboard_sections(
        serialized_rows=[*lead_rows, *tied_rows],
        scan_manifest={"default_filters": {"minVolume": 100_000_000}, "preset_screens": []},
    )

    assert len(sections["top_candidates"]["default"]) == 20
    assert sections["top_candidates"]["default"][-1] == "BRK-B"

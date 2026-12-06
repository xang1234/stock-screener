from contextlib import contextmanager
from datetime import date

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

from app.database import Base
from app.domain.feature_store.models import RunStatus
from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.infra.db.repositories.feature_store_repo import SqlFeatureStoreRepository
from app.models.industry import IBDIndustryGroup
from app.services.feature_run_group_enrichment import (
    FeatureRunGroupEnrichmentService,
)
from app.services.group_rank_snapshot_reader import GroupSnapshotUnavailable
from app.services.market_taxonomy_service import MarketTaxonomyEntry
from app.use_cases.feature_store.build_daily_snapshot import (
    BuildDailyFeatureSnapshotUseCase,
    BuildDailySnapshotCommand,
)
from tests.unit.use_cases.conftest import (
    FakeCancellationToken,
    FakeFeatureRunRepository,
    FakeFeatureStoreRepository,
    FakeProgressSink,
    FakeScanner,
    FakeUnitOfWork,
    FakeUniverseRepository,
)


AS_OF = date(2026, 4, 10)


class _Taxonomy:
    def get(self, *args, **kwargs):
        raise AssertionError("US enrichment must use the stored IBD taxonomy")


class _EmptyTaxonomy:
    def get(self, symbol, *, market, exchange=None):
        return None


def _tables(engine):
    Base.metadata.create_all(
        engine,
        tables=[
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
            IBDIndustryGroup.__table__,
        ],
    )


def _row(*, run_id: int, details: dict, symbol: str = "AAA") -> StockFeatureDaily:
    return StockFeatureDaily(
        run_id=run_id,
        symbol=symbol,
        as_of_date=AS_OF,
        composite_score=90.0,
        overall_rating=5,
        passes_count=4,
        details_json=details,
    )


def test_enrichment_reads_the_feature_runs_exact_formula_snapshot():
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add_all([
            FeatureRun(
                id=31,
                as_of_date=AS_OF,
                run_type="daily_snapshot",
                status="published",
                config_json={
                    "market": "US",
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": 42,
                    "rs_as_of_date": AS_OF.isoformat(),
                    "rs_universe_size": 1,
                },
            ),
            _row(run_id=31, details={"ibd_group_rank": 99}),
            IBDIndustryGroup(symbol="AAA", industry_group="Software"),
        ])
        db.commit()

    publications = []

    class _Reader:
        def load_publication(self, db, *, publication, include_top_symbol_names):
            publications.append(publication)
            return [{"industry_group": "Software", "rank": 7}]

    stats = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_Taxonomy(),
        snapshot_reader=_Reader(),
        batch_size=10,
    ).enrich(feature_run_id=31, ranking_date=AS_OF)

    with factory() as db:
        stored = db.query(StockFeatureDaily).filter_by(run_id=31, symbol="AAA").one()
        # Group filters and peer lookups read this copy, not details_json.
        stored_table = stored.table_details_json
    assert publications[0].snapshot.formula_version == BALANCED_RS_FORMULA_VERSION
    assert publications[0].market_rs_run_id == 42
    assert publications[0].universe_size == 1
    assert stored.details_json["ibd_group_rank"] == 7
    assert stored_table["ibd_group_rank"] == 7
    assert stored_table["ibd_industry_group"] == "Software"
    assert stats["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
    engine.dispose()


def test_missing_exact_snapshot_rolls_back_without_erasing_previous_rank():
    rollback_calls = []

    class _TrackingSession(Session):
        def rollback(self):
            rollback_calls.append(True)
            return super().rollback()

    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine, class_=_TrackingSession)
    with factory() as db:
        db.add_all([
            FeatureRun(
                id=32,
                as_of_date=AS_OF,
                run_type="daily_snapshot",
                status="published",
                config_json={
                    "market": "US",
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": 42,
                    "rs_as_of_date": AS_OF.isoformat(),
                    "rs_universe_size": 1,
                },
            ),
            _row(
                run_id=32,
                details={
                    "ibd_industry_group": "Software",
                    "ibd_group_rank": 4,
                    "ibd_group_rank_date": "2026-04-09",
                },
            ),
            IBDIndustryGroup(symbol="AAA", industry_group="Software"),
        ])
        db.commit()

    class _MissingReader:
        def load_publication(self, db, *, publication, include_top_symbol_names):
            assert publication.market_rs_run_id == 42
            raise GroupSnapshotUnavailable(publication.snapshot)

    service = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_Taxonomy(),
        snapshot_reader=_MissingReader(),
        batch_size=10,
    )
    with pytest.raises(GroupSnapshotUnavailable):
        service.enrich(feature_run_id=32, ranking_date=AS_OF)

    with factory() as db:
        stored = db.query(StockFeatureDaily).filter_by(run_id=32, symbol="AAA").one()
    assert rollback_calls
    assert stored.details_json["ibd_group_rank"] == 4
    assert stored.details_json["ibd_group_rank_date"] == "2026-04-09"
    engine.dispose()


def test_group_less_market_enriches_classifier_group_without_rank():
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add_all(
            [
                FeatureRun(
                    id=33,
                    as_of_date=AS_OF,
                    run_type="daily_snapshot",
                    status="published",
                    config_json={
                        "market": "DE",
                        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                        "market_rs_run_id": 42,
                        "rs_as_of_date": AS_OF.isoformat(),
                        "rs_universe_size": 1,
                    },
                ),
                _row(
                    run_id=33,
                    details={
                        "ibd_industry_group": None,
                        "ibd_group_rank": 4,
                        "ibd_group_rank_date": "2026-04-09",
                    },
                ),
                IBDIndustryGroup(
                    symbol="AAA",
                    industry_group="Classifier Software",
                    market="DE",
                    source="llm",
                ),
            ]
        )
        db.commit()

    class _UnexpectedReader:
        @staticmethod
        def load_publication(*_args, **_kwargs):
            raise AssertionError("group snapshot must not be loaded")

    stats = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_EmptyTaxonomy(),
        snapshot_reader=_UnexpectedReader(),
        batch_size=10,
    ).enrich(feature_run_id=33, ranking_date=AS_OF)

    with factory() as db:
        stored = db.query(StockFeatureDaily).filter_by(run_id=33, symbol="AAA").one()
    assert stats["status"] == "skipped"
    assert stats["reason"] == "group_rankings_not_supported"
    assert stats["total_rows"] == 1
    assert stats["updated_rows"] == 1
    assert stored.details_json["ibd_industry_group"] == "Classifier Software"
    assert stored.details_json["ibd_group_rank"] is None
    assert stored.details_json["ibd_group_rank_date"] is None
    engine.dispose()


def test_non_us_taxonomy_group_wins_over_classifier_gap_fill():
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add_all([
            FeatureRun(
                id=34,
                as_of_date=AS_OF,
                run_type="daily_snapshot",
                status="published",
                config_json={
                    "market": "HK",
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": 11,
                    "rs_as_of_date": AS_OF.isoformat(),
                    "rs_universe_size": 1,
                },
            ),
            _row(run_id=34, symbol="0700.HK", details={}),
            IBDIndustryGroup(
                symbol="0700.HK",
                industry_group="Classifier Software",
                market="HK",
                source="llm",
            ),
        ])
        db.commit()

    class _Reader:
        def load_publication(self, db, *, publication, include_top_symbol_names):
            return [{"industry_group": "Taxonomy Internet", "rank": 3}]

    class _HkTaxonomy:
        def get(self, symbol, *, market, exchange=None):
            return MarketTaxonomyEntry(
                market=market,
                symbol=symbol,
                industry_group="Taxonomy Internet",
                sector="Consumer Services",
                industry="Internet Retail",
                themes=("Platform",),
            )

    stats = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_HkTaxonomy(),
        snapshot_reader=_Reader(),
        batch_size=10,
    ).enrich(feature_run_id=34, ranking_date=AS_OF)

    with factory() as db:
        stored = db.query(StockFeatureDaily).filter_by(run_id=34, symbol="0700.HK").one()
    assert stats["updated_rows"] == 1
    assert stats["missing_industry_rows"] == 0
    assert stored.details_json["ibd_industry_group"] == "Taxonomy Internet"
    assert stored.details_json["ibd_group_rank"] == 3
    assert stored.details_json["gics_sector"] == "Consumer Services"
    assert stored.details_json["gics_industry"] == "Internet Retail"
    assert stored.details_json["market_themes"] == ["Platform"]
    engine.dispose()


def test_non_us_classifier_fills_missing_taxonomy_group():
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add_all([
            FeatureRun(
                id=35,
                as_of_date=AS_OF,
                run_type="daily_snapshot",
                status="published",
                config_json={
                    "market": "HK",
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": 12,
                    "rs_as_of_date": AS_OF.isoformat(),
                    "rs_universe_size": 1,
                },
            ),
            _row(run_id=35, symbol="9999.HK", details={}),
            IBDIndustryGroup(
                symbol="9999.HK",
                industry_group="Classifier Retail",
                market="HK",
                source="embedding",
            ),
        ])
        db.commit()

    class _Reader:
        def load_publication(self, db, *, publication, include_top_symbol_names):
            return [{"industry_group": "Classifier Retail", "rank": 9}]

    stats = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_EmptyTaxonomy(),
        snapshot_reader=_Reader(),
        batch_size=10,
    ).enrich(feature_run_id=35, ranking_date=AS_OF)

    with factory() as db:
        stored = db.query(StockFeatureDaily).filter_by(run_id=35, symbol="9999.HK").one()
    assert stats["updated_rows"] == 1
    assert stats["missing_industry_rows"] == 0
    assert stored.details_json["ibd_industry_group"] == "Classifier Retail"
    assert stored.details_json["ibd_group_rank"] == 9
    assert stored.details_json["market_themes"] == []
    engine.dispose()


# ---------------------------------------------------------------------------
# Snapshot rows carry their group fields when the run is published
# ---------------------------------------------------------------------------


def _rs_config(market: str) -> dict:
    return {
        "market": market,
        "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
        "market_rs_run_id": 42,
        "rs_as_of_date": AS_OF.isoformat(),
        "rs_universe_size": 3,
    }


class _Ranks:
    """A group snapshot the test can publish after the feature run starts."""

    def __init__(self, ranks: dict[str, int]) -> None:
        self.ranks = ranks

    def load_publication(self, db, *, publication, include_top_symbol_names):
        return [
            {"industry_group": group, "rank": rank}
            for group, rank in self.ranks.items()
        ]


class _HkTaxonomy:
    def get(self, symbol, *, market, exchange=None):
        if symbol != "0700.HK":
            return None
        return MarketTaxonomyEntry(
            market=market,
            symbol=symbol,
            industry_group="Taxonomy Internet",
            sector="Consumer Services",
            industry="Internet Retail",
            themes=("Platform",),
        )


_MARKETS = {
    "US": {
        "symbols": ["AAA", "BBB", "CCC"],
        "classifier": {"AAA": "Software", "BBB": "Retail"},
        "ranks": {"Software": 7},
        "taxonomy": _Taxonomy(),
        "ranked_symbol": ("AAA", "Software", 7),
    },
    "HK": {
        "symbols": ["0700.HK", "9999.HK", "0001.HK"],
        "classifier": {"0700.HK": "Classifier Software", "9999.HK": "Retail"},
        "ranks": {"Taxonomy Internet": 3, "Retail": 9},
        "taxonomy": _HkTaxonomy(),
        "ranked_symbol": ("0700.HK", "Taxonomy Internet", 3),
    },
}


def _seed_market(factory, market: str, *, run_ids: tuple[int, ...]) -> None:
    with factory() as db:
        db.add_all(
            [
                FeatureRun(
                    id=run_id,
                    as_of_date=AS_OF,
                    run_type="daily_snapshot",
                    status="running",
                    config_json=_rs_config(market),
                )
                for run_id in run_ids
            ]
        )
        db.add_all(
            [
                IBDIndustryGroup(symbol=symbol, industry_group=group, market=market)
                for symbol, group in _MARKETS[market]["classifier"].items()
            ]
        )
        db.commit()


def _stored_rows(factory, run_id: int) -> dict[str, dict]:
    """Every stored column of a run's rows, keyed by symbol."""
    with factory() as db:
        rows = db.execute(
            select(StockFeatureDaily.__table__).where(
                StockFeatureDaily.run_id == run_id
            )
        ).mappings()
        return {
            row["symbol"]: {
                column: value for column, value in row.items() if column != "run_id"
            }
            for row in rows
        }


class _MirroredFeatureStore(FakeFeatureStoreRepository):
    """The in-memory store, also writing each chunk through the real upsert."""

    def __init__(self, factory, sql_run_id: int) -> None:
        super().__init__()
        self._factory = factory
        self._sql_run_id = sql_run_id

    def upsert_snapshot_rows(self, run_id, rows):
        with self._factory() as db:
            SqlFeatureStoreRepository(db).upsert_snapshot_rows(self._sql_run_id, rows)
            db.commit()
        return super().upsert_snapshot_rows(run_id, rows)


class _RowsAtPublish(FakeFeatureRunRepository):
    """Records the stored rows at the moment the run goes live."""

    def __init__(self, factory, sql_run_id: int) -> None:
        super().__init__()
        self._factory = factory
        self._sql_run_id = sql_run_id
        self.rows = None

    def publish_atomically(self, run_id, pointer_key="latest_published"):
        self.rows = _stored_rows(self._factory, self._sql_run_id)
        return super().publish_atomically(run_id, pointer_key=pointer_key)


class _TradingCalendar:
    def is_trading_day(self, market, day):
        return True


def _build_snapshot(
    factory,
    *,
    market: str,
    sql_run_id: int,
    group_metadata_loader,
    skip_group_metadata_enrichment: bool = False,
):
    """Run the daily snapshot use case; the in-memory run is always id 1."""
    symbols = _MARKETS[market]["symbols"]
    feature_runs = _RowsAtPublish(factory, sql_run_id)
    uow = FakeUnitOfWork(
        universe=FakeUniverseRepository(symbols),
        feature_runs=feature_runs,
        feature_store=_MirroredFeatureStore(factory, sql_run_id),
    )
    scanner = FakeScanner(
        results={
            symbol: {
                "composite_score": 75.0,
                "rating": "Buy",
                "passes_template": True,
                "current_price": 100.0,
                "gics_sector": "Technology",
                "gics_industry": "Software",
            }
            for symbol in symbols
        }
    )
    result = BuildDailyFeatureSnapshotUseCase(
        scanner=scanner,
        market_calendar=_TradingCalendar(),
        group_metadata_loader=group_metadata_loader,
    ).execute(
        uow,
        BuildDailySnapshotCommand(
            as_of_date=AS_OF,
            screener_names=["minervini"],
            universe_def={"name": "test"},
            market=market,
            skip_group_metadata_enrichment=skip_group_metadata_enrichment,
        ),
        FakeProgressSink(),
        FakeCancellationToken(),
    )
    return result, feature_runs.rows


@contextmanager
def _statements(engine):
    """The SQL statements the engine runs inside the block."""
    statements: list[str] = []

    def record(_conn, _cursor, statement, *_args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", record)


@pytest.mark.parametrize("market", ["US", "HK"])
def test_published_snapshot_rows_match_post_publish_enrichment(market):
    """Break caught: rows going live without the group fields enrichment writes."""
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    # Run 1 is enriched before publication, run 2 after it, from the same scan.
    _seed_market(factory, market, run_ids=(1, 2))
    service = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_MARKETS[market]["taxonomy"],
        snapshot_reader=_Ranks(_MARKETS[market]["ranks"]),
        batch_size=2,
    )

    pre_publish, rows_at_publish = _build_snapshot(
        factory, market=market, sql_run_id=1, group_metadata_loader=service
    )
    post_publish, _ = _build_snapshot(
        factory, market=market, sql_run_id=2, group_metadata_loader=None
    )
    post_publish_stats = service.enrich(feature_run_id=2, ranking_date=AS_OF)

    assert pre_publish.status == RunStatus.PUBLISHED.value
    assert post_publish.status == RunStatus.PUBLISHED.value
    assert rows_at_publish == _stored_rows(factory, 2)
    assert pre_publish.group_metadata == {**post_publish_stats, "run_id": 1}
    symbol, group, rank = _MARKETS[market]["ranked_symbol"]
    assert rows_at_publish[symbol]["ibd_industry_group"] == group
    assert rows_at_publish[symbol]["details_json"]["ibd_group_rank"] == rank
    assert rows_at_publish[symbol]["table_details_json"]["ibd_group_rank"] == rank

    # Enriching the already-enriched run later changes nothing.
    with _statements(engine) as statements:
        repeat_stats = service.enrich(feature_run_id=1, ranking_date=AS_OF)
    assert repeat_stats["updated_rows"] == 0
    assert not [s for s in statements if s.lstrip().upper().startswith("UPDATE")]
    assert _stored_rows(factory, 1) == rows_at_publish
    engine.dispose()


def test_snapshot_publishes_before_group_ranks_exist_and_enrichment_fills_them_later():
    """Break caught: a bootstrap snapshot failing because its group ranks are not stored yet."""
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    _seed_market(factory, "US", run_ids=(1,))
    ranks = _Ranks({})
    service = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_Taxonomy(),
        snapshot_reader=ranks,
        batch_size=2,
    )

    result, rows_at_publish = _build_snapshot(
        factory, market="US", sql_run_id=1, group_metadata_loader=service
    )

    assert result.status == RunStatus.PUBLISHED.value
    assert result.group_metadata is None
    assert "ibd_group_rank" not in rows_at_publish["AAA"]["details_json"]

    ranks.ranks = {"Software": 7}
    stats = service.enrich(feature_run_id=1, ranking_date=AS_OF)

    assert stats["updated_rows"] == 2
    stored = _stored_rows(factory, 1)
    assert stored["AAA"]["ibd_industry_group"] == "Software"
    assert stored["AAA"]["details_json"]["ibd_group_rank"] == 7
    engine.dispose()


def test_snapshot_loader_leaves_runs_without_rs_identity_to_enrichment():
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add(
            FeatureRun(
                id=1,
                as_of_date=AS_OF,
                run_type="daily_snapshot",
                status="running",
                config_json={"market": "US"},
            )
        )
        db.commit()

    metadata = FeatureRunGroupEnrichmentService(
        session_factory=factory,
        taxonomy_service=_Taxonomy(),
        snapshot_reader=_Ranks({"Software": 7}),
        batch_size=2,
    ).load_for_snapshot(feature_run_id=1, ranking_date=AS_OF)

    assert metadata is None
    engine.dispose()


def test_non_us_enrichment_reads_feature_rows_no_more_than_us_enrichment():
    """Break caught: a second full-row pass loading every details_json blob for its symbol."""
    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        for run_id, market in ((1, "US"), (2, "HK")):
            db.add(
                FeatureRun(
                    id=run_id,
                    as_of_date=AS_OF,
                    run_type="daily_snapshot",
                    status="published",
                    config_json=_rs_config(market),
                )
            )
            db.add_all(
                [
                    _row(run_id=run_id, symbol=f"{market}{index}", details={})
                    for index in range(5)
                ]
            )
        db.commit()

    def full_row_reads(market: str, run_id: int) -> int:
        with _statements(engine) as statements:
            FeatureRunGroupEnrichmentService(
                session_factory=factory,
                taxonomy_service=_EmptyTaxonomy() if market == "HK" else _Taxonomy(),
                snapshot_reader=_Ranks({"Software": 1}),
                batch_size=2,
            ).enrich(feature_run_id=run_id, ranking_date=AS_OF)
        return sum("stock_feature_daily.details_json" in s for s in statements)

    assert full_row_reads("HK", 2) == full_row_reads("US", 1)
    engine.dispose()


def test_skip_group_metadata_enrichment_skips_prepublish_loader():
    from unittest.mock import MagicMock

    engine = create_engine("sqlite:///:memory:")
    _tables(engine)
    factory = sessionmaker(bind=engine)
    loader = MagicMock()
    loader.load_for_snapshot.side_effect = AssertionError(
        "loader should not run when group metadata enrichment is deferred"
    )

    result, rows = _build_snapshot(
        factory,
        market="US",
        sql_run_id=1,
        group_metadata_loader=loader,
        skip_group_metadata_enrichment=True,
    )

    assert result.status == "published"
    assert result.group_metadata is None
    assert sorted(rows) == sorted(_MARKETS["US"]["symbols"])
    loader.load_for_snapshot.assert_not_called()
    engine.dispose()

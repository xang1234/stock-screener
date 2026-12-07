from __future__ import annotations

from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Query, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.domain.common.query import SortOrder, SortSpec
from app.domain.scanning.filter_expression_model import QuerySpec
from app.infra.db.composite_rank import composite_rank_order
from app.infra.db.models.feature_store import StockFeatureDaily
from app.infra.db.repositories.scan_result_repo import SqlScanResultRepository
from app.infra.query import feature_store_query, scan_result_query
from app.infra.query.feature_store_query import DetailsLevel
from app.infra.query.sql_filter_compiler import apply_sql_sort
from app.models.industry import IBDGroupPeerCache
from app.models.scan_result import Scan, ScanResult
from app.models.stock import StockFundamental, StockPrice
from app.models.stock_universe import StockUniverse

# (symbol, composite, minervini, canslim). IPO has only the IPO-uplifted
# composite; BEST and CANSLIM were scored by at least one core screener.
ROWS = (
    ("IPO", 72.0, None, None),
    ("BEST", 65.0, 65.0, 62.0),
    ("CANSLIM", 60.0, None, 60.0),
    ("UNSCORED", None, None, None),
)
RANKED = ["BEST", "CANSLIM", "IPO", "UNSCORED"]


@pytest.fixture
def session():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(
        engine,
        tables=[
            Scan.__table__,
            ScanResult.__table__,
            StockUniverse.__table__,
            StockFundamental.__table__,
            IBDGroupPeerCache.__table__,
        ],
    )
    db = sessionmaker(bind=engine)()
    db.add(Scan(scan_id="scan-1", status="completed"))
    db.add_all(
        ScanResult(
            scan_id="scan-1",
            symbol=symbol,
            composite_score=composite,
            minervini_score=minervini,
            canslim_score=canslim,
            ibd_industry_group="Software",
            gics_sector="Technology",
        )
        for symbol, composite, minervini, canslim in ROWS
    )
    db.commit()
    yield db
    db.close()
    engine.dispose()


def _page_symbols(session, sort: SortSpec) -> list[str]:
    page = SqlScanResultRepository(session).query("scan-1", QuerySpec(sort=sort))
    return [item.symbol for item in page.items]


def test_scan_page_composite_sort_ranks_fully_scored_rows_first(session):
    assert _page_symbols(session, SortSpec()) == RANKED


def test_scan_page_ascending_composite_sort_follows_the_score_alone(session):
    assert _page_symbols(
        session, SortSpec(field="composite_score", order=SortOrder.ASC)
    ) == ["CANSLIM", "BEST", "IPO", "UNSCORED"]


def test_peers_rank_fully_scored_rows_first(session):
    repo = SqlScanResultRepository(session)

    industry = repo.get_peers_by_industry("scan-1", "Software")
    sector = repo.get_peers_by_sector("scan-1", "Technology")

    assert [peer.symbol for peer in industry] == RANKED
    assert [peer.symbol for peer in sector] == RANKED


def test_peer_cache_top_symbol_is_the_best_fully_scored_row(session):
    from app.services.scan_execution import compute_industry_peer_metrics

    compute_industry_peer_metrics(session, "scan-1")

    cache = session.query(IBDGroupPeerCache).one()
    assert (cache.top_symbol, cache.top_score) == ("BEST", 65.0)


def _peer_cache_rows(session) -> set[tuple]:
    return {
        (row.industry_group, row.total_stocks, row.top_symbol, row.top_score)
        for row in session.query(IBDGroupPeerCache).filter_by(scan_id="scan-1")
    }


def test_rerunning_peer_metrics_replaces_the_scans_cached_groups(session):
    from app.services.scan_execution import compute_industry_peer_metrics

    session.add(
        ScanResult(
            scan_id="scan-1",
            symbol="HW",
            composite_score=50.0,
            minervini_score=50.0,
            ibd_industry_group="Hardware",
        )
    )
    session.commit()
    compute_industry_peer_metrics(session, "scan-1")

    # The retry sees a changed scan: IPO is now fully scored and leads its
    # group, and Hardware has no rows left.
    session.query(ScanResult).filter_by(symbol="IPO").update({"minervini_score": 72.0})
    session.query(ScanResult).filter_by(symbol="HW").delete()
    session.commit()
    compute_industry_peer_metrics(session, "scan-1")

    assert _peer_cache_rows(session) == {("Software", 4, "IPO", 72.0)}


def test_peer_metrics_query_count_does_not_grow_with_the_group_count(session):
    from sqlalchemy import event

    from app.services.scan_execution import compute_industry_peer_metrics

    session.add(Scan(scan_id="scan-2", status="completed"))
    session.add_all(
        ScanResult(
            scan_id="scan-2",
            symbol=f"S{index}",
            composite_score=50.0 + index,
            minervini_score=50.0,
            ibd_industry_group=f"Group {index}",
        )
        for index in range(5)
    )
    session.commit()
    selects: list[str] = []

    def record(_conn, _cursor, statement, *_rest):
        if statement.lstrip().upper().startswith("SELECT"):
            selects.append(statement)

    def selects_for(scan_id: str) -> int:
        selects.clear()
        compute_industry_peer_metrics(session, scan_id)
        return len(selects)

    event.listen(session.get_bind(), "before_cursor_execute", record)
    one_group, five_groups = selects_for("scan-1"), selects_for("scan-2")

    assert one_group == five_groups
    assert session.query(IBDGroupPeerCache).filter_by(scan_id="scan-2").count() == 5


class _DictRedis:
    def __init__(self):
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def setex(self, key, _ttl, value):
        self.values[key] = value

    def pipeline(self):
        redis, keys, writes = self, [], {}

        class _Pipeline:
            def get(self, key):
                keys.append(key)

            def setex(self, key, _ttl, value):
                writes[key] = value

            def execute(self, raise_on_error=True):
                redis.values.update(writes)
                return [redis.values.get(key) for key in keys]

        return _Pipeline()


def test_chart_prewarm_hydrates_the_top_rows_from_the_database(
    session, monkeypatch
):
    import app.services.price_cache_service as price_cache_module
    import app.tasks.cache_tasks as module
    from app.services.bulk_data_fetcher import BulkDataFetcher
    from app.wiring import bootstrap

    StockPrice.__table__.create(session.get_bind())
    session.add_all(
        StockPrice(
            symbol=symbol, date=date.today() - timedelta(days=offset),
            open=1.0, high=1.0, low=1.0, close=1.0, adj_close=1.0, volume=1,
        )
        for symbol, *_scores in ROWS
        for offset in range(60)
    )
    session.query(Scan).filter(Scan.scan_id == "scan-1").update({"universe_market": "HK"})
    session.commit()

    def provider_fetch(*_args, **_kwargs):
        pytest.fail("the chart prewarm called a price provider")

    redis = _DictRedis()
    monkeypatch.setattr(BulkDataFetcher, "fetch_prices_in_batches", provider_fetch)
    monkeypatch.setattr(price_cache_module, "get_bulk_redis_client", lambda: None)
    price_cache = price_cache_module.PriceCacheService(
        redis_client=redis, session_factory=sessionmaker(bind=session.get_bind())
    )
    monkeypatch.setattr(bootstrap, "get_price_cache", lambda: price_cache)
    monkeypatch.setattr(module, "SessionLocal", lambda: session)

    module.prewarm_chart_cache_for_scan.run("scan-1", top_n=2)

    assert sorted(key for key in redis.values if key.endswith(":recent")) == [
        "price:BEST:recent",
        "price:CANSLIM:recent",
    ]


def _tier(table: str) -> str:
    return (
        f"CASE WHEN ({table}.minervini_score IS NOT NULL OR {table}.canslim_score IS NOT NULL) "
        "THEN 0 ELSE 1 END"
    )


def _postgres_order_by(query: Query) -> str:
    """SQLite already sorts NULLs last on DESC; only PostgreSQL needs NULLS LAST."""
    compiled = query.statement.compile(
        dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
    )
    return " ".join(str(compiled).split()).partition(" ORDER BY ")[2]


@pytest.mark.parametrize(
    ("model", "table"),
    [(ScanResult, "scan_results"), (StockFeatureDaily, "stock_feature_daily")],
)
def test_composite_rank_order_puts_nulls_last_on_postgres(model, table):
    query = Query(model).order_by(*composite_rank_order(model))

    assert _postgres_order_by(query) == f"{_tier(table)}, {table}.composite_score DESC NULLS LAST"


@pytest.mark.parametrize(
    ("model", "resolver", "tier"),
    [
        (ScanResult, scan_result_query._FILTER_FIELD_RESOLVER, True),
        (StockFeatureDaily, feature_store_query._resolver(DetailsLevel.TYPED), True),
        # Older runs leave the typed score columns NULL, so their sort has no tier.
        (StockFeatureDaily, feature_store_query._resolver(DetailsLevel.TABLE), False),
        (StockFeatureDaily, feature_store_query._resolver(DetailsLevel.LEGACY), False),
    ],
)
def test_descending_composite_sort_puts_nulls_last_on_postgres(model, resolver, tier):
    table = model.__tablename__
    query = apply_sql_sort(Query(model), SortSpec(field="composite_score"), resolver)

    leading = f"{_tier(table)}, " if tier else ""
    assert _postgres_order_by(query) == (
        f"{leading}{table}.composite_score DESC NULLS LAST, {table}.symbol ASC"
    )

"""Tests for SqlFeatureStoreRepository using in-memory SQLite.

Uses a real SQLAlchemy engine against :memory: SQLite to verify
UPSERT behavior, batching, pointer-based queries, pagination,
DQ inputs, FilterSpec, sort ordering, and N+1 detection.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from app.domain.common.errors import EntityNotFoundError
from app.domain.common.query import (
    FilterMode,
    FilterSpec,
    PageSpec,
    SortOrder,
    SortSpec,
)
from app.domain.feature_store.models import FeaturePage, FeatureRow, FeatureRowWrite
from app.domain.feature_store.quality import DQInputs
from app.domain.scanning.filter_expression_model import FilterExpression, QuerySpec
from app.infra.db.models.feature_store import (
    FeatureRun,
    FeatureRunPointer,
    FeatureRunUniverseSymbol,
    StockFeatureDaily,
)
from app.infra.db.repositories.feature_store_repo import SqlFeatureStoreRepository
from sqlalchemy import null, update
from sqlalchemy.orm import Session

from .conftest import count_queries


def _create_run(session: Session, as_of_date: date = date(2026, 2, 17), status: str = "completed") -> int:
    """Insert a FeatureRun directly and return its id."""
    run = FeatureRun(
        as_of_date=as_of_date,
        run_type="daily_snapshot",
        status=status,
    )
    session.add(run)
    session.flush()
    return run.id


def _set_pointer(session: Session, run_id: int) -> None:
    """Set the 'latest_published' pointer."""
    pointer = FeatureRunPointer(key="latest_published", run_id=run_id)
    session.add(pointer)
    session.flush()


def _make_row(symbol: str, as_of_date: date = date(2026, 2, 17), score: float = 80.0) -> FeatureRowWrite:
    return FeatureRowWrite(
        symbol=symbol,
        as_of_date=as_of_date,
        composite_score=score,
        overall_rating=3,
        passes_count=2,
        details={"minervini_score": score, "rs_rating": 85.0},
    )


@pytest.fixture
def repo(session: Session) -> SqlFeatureStoreRepository:
    return SqlFeatureStoreRepository(session)


class TestUpsertSnapshotRows:
    def test_persists_rows(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        rows = [_make_row("AAPL"), _make_row("MSFT", score=90.0)]

        count = repo.upsert_snapshot_rows(run_id, rows)

        assert count == 2
        db_count = session.query(StockFeatureDaily).filter_by(run_id=run_id).count()
        assert db_count == 2

    def test_updates_on_conflict(self, repo: SqlFeatureStoreRepository, session: Session):
        """Re-inserting the same (run_id, symbol) should update, not error."""
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL", score=80.0)])

        # Upsert same symbol with different score
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL", score=95.0)])

        rows = session.query(StockFeatureDaily).filter_by(run_id=run_id, symbol="AAPL").all()
        assert len(rows) == 1
        assert rows[0].composite_score == 95.0

    def test_persists_rs_line_leadership_columns_and_scan_result_mapping(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        row = FeatureRowWrite(
            symbol="AAPL",
            as_of_date=date(2026, 2, 17),
            composite_score=91.0,
            overall_rating=5,
            passes_count=3,
            details={
                "rating": "Strong Buy",
                "current_price": 125.0,
                "rs_line_new_high": True,
                "rs_line_new_high_before_price": True,
                "rs_line_blue_dot_recent": True,
                "rs_line_new_high_date": "2026-01-06",
            },
        )

        repo.upsert_snapshot_rows(run_id, [row])

        stored = session.query(StockFeatureDaily).filter_by(run_id=run_id, symbol="AAPL").one()
        assert stored.rs_line_new_high is True
        assert stored.rs_line_new_high_before_price is True
        assert stored.rs_line_blue_dot_recent is True
        assert stored.rs_line_new_high_date == "2026-01-06"

        result = repo.query_run_as_scan_results(run_id, QuerySpec())
        item = result.items[0]
        assert item.extended_fields["rs_line_new_high"] is True
        assert item.extended_fields["rs_line_new_high_before_price"] is True
        assert item.extended_fields["rs_line_blue_dot_recent"] is True
        assert item.extended_fields["rs_line_new_high_date"] == "2026-01-06"

    def test_missing_rs_line_leadership_fields_default_false(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)

        repo.upsert_snapshot_rows(run_id, [_make_row("MSFT")])

        stored = session.query(StockFeatureDaily).filter_by(run_id=run_id, symbol="MSFT").one()
        assert stored.rs_line_new_high is False
        assert stored.rs_line_new_high_before_price is False
        assert stored.rs_line_blue_dot_recent is False
        assert stored.rs_line_new_high_date is None

        result = repo.query_run_as_scan_results(run_id, QuerySpec())
        item = result.items[0]
        assert item.extended_fields["rs_line_new_high"] is False
        assert item.extended_fields["rs_line_new_high_before_price"] is False
        assert item.extended_fields["rs_line_blue_dot_recent"] is False
        assert item.extended_fields["rs_line_new_high_date"] is None

    def test_large_batch_succeeds(self, repo: SqlFeatureStoreRepository, session: Session):
        """More than 500 rows should work (verifies internal batching)."""
        run_id = _create_run(session)
        rows = [_make_row(f"SYM{i:04d}", score=float(i)) for i in range(600)]

        count = repo.upsert_snapshot_rows(run_id, rows)

        assert count == 600
        db_count = session.query(StockFeatureDaily).filter_by(run_id=run_id).count()
        assert db_count == 600

    def test_normalizes_numpy_scalars_inside_details_json(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        row = FeatureRowWrite(
            symbol="PYPL",
            as_of_date=date(2026, 3, 18),
            composite_score=np.float64(47.3),
            overall_rating=np.int64(2),
            passes_count=np.int64(0),
            details={
                "passes_template": np.bool_(False),
                "setup_engine": {
                    "is_valid": np.bool_(True),
                    "score": np.float32(72.5),
                },
            },
        )

        repo.upsert_snapshot_rows(run_id, [row])

        stored = session.query(StockFeatureDaily).filter_by(run_id=run_id, symbol="PYPL").one()
        assert stored.composite_score == pytest.approx(47.3)
        assert stored.overall_rating == 2
        assert stored.passes_count == 0
        assert stored.details_json == {
            "passes_template": False,
            "setup_engine": {
                "is_valid": True,
                "score": pytest.approx(72.5),
            },
        }


class TestSaveRunUniverseSymbols:
    def test_persists_symbols(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        repo.save_run_universe_symbols(run_id, ["AAPL", "MSFT", "GOOG"])

        count = session.query(FeatureRunUniverseSymbol).filter_by(run_id=run_id).count()
        assert count == 3


class TestCountByRunId:
    def test_returns_count(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL"), _make_row("MSFT")])

        assert repo.count_by_run_id(run_id) == 2

    def test_returns_zero_for_empty_run(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        assert repo.count_by_run_id(run_id) == 0


class TestQueryRun:
    def test_returns_paginated_results(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        rows = [_make_row(f"SYM{i}", score=float(i)) for i in range(10)]
        repo.upsert_snapshot_rows(run_id, rows)

        result = repo.query_run(run_id, page=PageSpec(page=1, per_page=5))

        assert isinstance(result, FeaturePage)
        assert len(result.items) == 5
        assert result.total == 10
        assert result.total_pages == 2

    def test_nonexistent_raises_not_found(self, repo: SqlFeatureStoreRepository):
        with pytest.raises(EntityNotFoundError):
            repo.query_run(9999)

    def test_items_are_feature_rows(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL", score=85.0)])

        result = repo.query_run(run_id)
        assert len(result.items) == 1
        item = result.items[0]
        assert isinstance(item, FeatureRow)
        assert item.symbol == "AAPL"
        assert item.composite_score == 85.0
        assert item.run_id == run_id
        assert item.details == {"minervini_score": 85.0, "rs_rating": 85.0}


class TestQueryLatest:
    def test_uses_pointer(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session, status="published")
        _set_pointer(session, run_id)
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL"), _make_row("MSFT")])

        result = repo.query_latest()

        assert result.total == 2
        symbols = {item.symbol for item in result.items}
        assert symbols == {"AAPL", "MSFT"}

    def test_returns_empty_when_no_pointer(self, repo: SqlFeatureStoreRepository):
        result = repo.query_latest()

        assert result.total == 0
        assert result.items == ()
        assert result.page == 1


# ---------------------------------------------------------------------------
# TestGetRunDqInputs
# ---------------------------------------------------------------------------


class TestGetRunDqInputs:
    def test_builds_dq_inputs_from_persisted_data(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row("AAPL", score=80.0), _make_row("MSFT", score=90.0), _make_row("GOOG", score=70.0)],
        )
        repo.save_run_universe_symbols(run_id, ["AAPL", "MSFT", "GOOG"])

        dq = repo.get_run_dq_inputs(run_id)

        assert isinstance(dq, DQInputs)
        assert dq.expected_row_count == 3
        assert dq.actual_row_count == 3
        assert dq.null_score_count == 0
        assert dq.total_row_count == 3
        assert dq.score_mean == pytest.approx(80.0)
        assert dq.distinct_rating_count == 1
        assert set(dq.universe_symbols) == {"AAPL", "MSFT", "GOOG"}
        assert set(dq.result_symbols) == {"AAPL", "MSFT", "GOOG"}

    def test_counts_null_scores(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        rows = [
            _make_row("AAPL", score=80.0),
            FeatureRowWrite(
                symbol="NULL_SYM",
                as_of_date=date(2026, 2, 17),
                composite_score=None,
                overall_rating=None,
                passes_count=0,
                details=None,
            ),
        ]
        repo.upsert_snapshot_rows(run_id, rows)

        dq = repo.get_run_dq_inputs(run_id)

        assert dq.null_score_count == 1
        assert dq.actual_row_count == 2
        # Null score is excluded from the aggregate score mean.
        assert dq.score_mean == pytest.approx(80.0)

    def test_empty_run_returns_zeros(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)

        dq = repo.get_run_dq_inputs(run_id)

        assert dq.expected_row_count == 0
        assert dq.actual_row_count == 0
        assert dq.null_score_count == 0
        assert dq.score_mean is None
        assert dq.distinct_rating_count == 0
        assert dq.universe_symbols == ()
        assert dq.result_symbols == ()

    def test_universe_without_results(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        repo.save_run_universe_symbols(run_id, ["AAPL", "MSFT"])

        dq = repo.get_run_dq_inputs(run_id)

        assert dq.expected_row_count == 2
        assert dq.actual_row_count == 0

    def test_results_without_universe(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [_make_row("AAPL"), _make_row("MSFT")])

        dq = repo.get_run_dq_inputs(run_id)

        assert dq.expected_row_count == 0
        assert dq.actual_row_count == 2


# ---------------------------------------------------------------------------
# TestFilterSpec
# ---------------------------------------------------------------------------


class TestFilterSpec:
    def test_range_filter_on_composite_score(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        scores = [10.0, 30.0, 50.0, 70.0, 90.0]
        rows = [_make_row(f"SYM{i}", score=s) for i, s in enumerate(scores)]
        repo.upsert_snapshot_rows(run_id, rows)

        filters = FilterSpec()
        filters.add_range("composite_score", min_value=40.0, max_value=80.0)
        result = repo.query_run(run_id, filters=filters)

        assert result.total == 2
        result_scores = {item.composite_score for item in result.items}
        assert result_scores == {50.0, 70.0}

    def test_range_filter_on_json_field(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        """Verifies the JSON field binding uses json_extract + CAST."""
        run_id = _create_run(session)
        rows = [
            FeatureRowWrite(
                symbol="LOW", as_of_date=date(2026, 2, 17),
                composite_score=50.0, overall_rating=2, passes_count=1,
                details={"minervini_score": 20.0, "rs_rating": 40.0},
            ),
            FeatureRowWrite(
                symbol="HIGH", as_of_date=date(2026, 2, 17),
                composite_score=80.0, overall_rating=4, passes_count=3,
                details={"minervini_score": 85.0, "rs_rating": 95.0},
            ),
        ]
        repo.upsert_snapshot_rows(run_id, rows)

        filters = FilterSpec()
        filters.add_range("minervini_score", min_value=50.0)
        result = repo.query_run(run_id, filters=filters)

        assert result.total == 1
        assert result.items[0].symbol == "HIGH"

    def test_categorical_filter_include(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        for sym in ["AAPL", "MSFT", "GOOG", "TSLA"]:
            repo.upsert_snapshot_rows(run_id, [_make_row(sym)])

        filters = FilterSpec()
        filters.add_categorical("symbol", ("AAPL", "MSFT"))
        result = repo.query_run(run_id, filters=filters)

        assert result.total == 2
        symbols = {item.symbol for item in result.items}
        assert symbols == {"AAPL", "MSFT"}

    def test_text_search_on_symbol(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        for sym in ["AAPL", "MSFT", "GOOG"]:
            repo.upsert_snapshot_rows(run_id, [_make_row(sym)])

        filters = FilterSpec()
        filters.add_text_search("symbol", "AA")
        result = repo.query_run(run_id, filters=filters)

        assert result.total == 1
        assert result.items[0].symbol == "AAPL"


class TestJoinedColumnFilters:
    """Verify filters on StockUniverse + StockFundamental columns work end-to-end.

    Regression coverage for asia.8.3: feature_store_query._FIELD_BINDINGS must
    contain entries for `market`/`market_cap_usd`/`adv_usd` and the SQL
    queries must apply the matching outer joins, otherwise USD/market filters
    silently drop on feature-store-backed scans.
    """

    def _seed(self, repo, session):
        from app.domain.scanning.filter_expression_model import QuerySpec
        from app.models.stock import StockFundamental
        from app.models.stock_universe import StockUniverse

        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row("0700.HK"), _make_row("AAPL"), _make_row("7203.T")],
        )
        session.add_all([
            StockUniverse(symbol="0700.HK", name="Tencent", market="HK", currency="HKD"),
            StockUniverse(symbol="AAPL", name="Apple", market="US", currency="USD"),
            StockUniverse(symbol="7203.T", name="Toyota", market="JP", currency="JPY"),
        ])
        session.add_all([
            StockFundamental(symbol="0700.HK", market_cap_usd=500_000_000_000, adv_usd=12_000_000),
            StockFundamental(symbol="AAPL", market_cap_usd=2_700_000_000_000, adv_usd=8_000_000_000),
            StockFundamental(symbol="7203.T", market_cap_usd=250_000_000_000, adv_usd=4_500_000),
        ])
        session.flush()
        return run_id, QuerySpec

    def test_markets_categorical_filter_resolves_through_joined_column(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id, QuerySpec = self._seed(repo, session)

        filters = FilterSpec()
        filters.add_categorical("market", ("HK", "JP"))
        spec = QuerySpec.from_filter_spec(filters, sort=SortSpec(), page=PageSpec())

        result = repo.query_run_as_scan_results(run_id, spec)

        symbols = {item.symbol for item in result.items}
        assert symbols == {"0700.HK", "7203.T"}
        assert result.total == 2

    def test_market_cap_usd_range_filter_excludes_low_cap_rows(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id, QuerySpec = self._seed(repo, session)

        filters = FilterSpec()
        filters.add_range("market_cap_usd", min_value=400_000_000_000)
        spec = QuerySpec.from_filter_spec(filters, sort=SortSpec(), page=PageSpec())

        result = repo.query_run_as_scan_results(run_id, spec)

        symbols = {item.symbol for item in result.items}
        assert symbols == {"0700.HK", "AAPL"}

    def test_extended_fields_carry_market_identity_and_usd_values(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id, QuerySpec = self._seed(repo, session)
        spec = QuerySpec.from_filter_spec(FilterSpec(), sort=SortSpec(), page=PageSpec())

        result = repo.query_run_as_scan_results(run_id, spec)

        by_symbol = {item.symbol: item for item in result.items}
        tencent = by_symbol["0700.HK"]
        assert tencent.extended_fields["market"] == "HK"
        assert tencent.extended_fields["currency"] == "HKD"
        assert tencent.extended_fields["market_cap_usd"] == 500_000_000_000
        assert tencent.extended_fields["adv_usd"] == 12_000_000

    def test_young_ipo_partial_metrics_survive_scan_result_mapping(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        row = FeatureRowWrite(
            symbol="NEWIPO",
            as_of_date=date(2026, 2, 17),
            composite_score=None,
            overall_rating=0,
            passes_count=0,
            details={
                "rating": "Insufficient Data",
                "current_price": 10.0,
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
        repo.upsert_snapshot_rows(run_id, [row])

        result = repo.query_run_as_scan_results(run_id, QuerySpec())

        item = result.items[0]
        assert item.composite_score is None
        assert item.extended_fields["scan_mode"] == "listing_only"
        assert item.extended_fields["price_sparkline_data"] == [1.0, 1.01, 1.02]
        assert item.extended_fields["rs_sparkline_data"] == [1.0, 0.99, 1.03]
        assert item.extended_fields["price_change_1d"] == 2.5
        assert item.extended_fields["adr_percent"] == 10.0
        assert item.extended_fields["rs_rating_1m"] == 50.0
        assert item.extended_fields["rs_rating"] is None

    def test_all_scan_results_can_skip_setup_engine_payload(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol="AAPL",
                    as_of_date=date(2026, 2, 17),
                    composite_score=90.0,
                    overall_rating=5,
                    passes_count=3,
                    details={
                        "rating": "Strong Buy",
                        "setup_engine": {
                            "setup_score": 82.0,
                            "explain": {"summary": "large payload"},
                            "candidates": [{"pattern": "base"}],
                        },
                    },
                )
            ],
        )

        [item] = repo.query_all_as_scan_results(
            run_id,
            FilterExpression(),
            SortSpec(field="composite_score", order=SortOrder.DESC),
            include_setup_payload=False,
        )

        assert item.extended_fields["se_setup_score"] == 82.0
        assert "se_explain" not in item.extended_fields
        assert "se_candidates" not in item.extended_fields

    @pytest.mark.parametrize("run_state", ["table_details", "legacy"])
    def test_all_scan_results_strips_setup_payload_in_sql_projection(
        self, repo: SqlFeatureStoreRepository, session: Session, engine, run_state
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol="AAPL",
                    as_of_date=date(2026, 2, 17),
                    composite_score=90.0,
                    overall_rating=5,
                    passes_count=3,
                    details={
                        "rating": "Strong Buy",
                        "setup_engine": {
                            "setup_score": 82.0,
                            "pattern_primary": "VCP",
                            "explain": {"summary": "x" * 10_000},
                            "candidates": [{"pattern": "base"} for _ in range(200)],
                        },
                    },
                )
            ],
        )
        if run_state == "legacy":
            # A row written before 20261011_0064 has no stored copy.
            session.execute(
                update(StockFeatureDaily).values(table_details_json=null())
            )

        with count_queries(engine) as counter:
            [item] = repo.query_all_as_scan_results(
                run_id,
                FilterExpression(),
                SortSpec(field="composite_score", order=SortOrder.DESC),
                include_setup_payload=False,
            )

        [feature_select] = [
            statement.lower()
            for statement in counter["statements"]
            if "from stock_feature_daily" in statement.lower()
            and "order by" in statement.lower()
        ]
        # The payload never leaves the database: the stored copy omits it, and
        # a legacy run strips it in the projection.
        if run_state == "table_details":
            assert "table_details_json as details_json" in feature_select
        else:
            assert "json_remove" in feature_select
        assert item.extended_fields["se_setup_score"] == 82.0
        assert item.extended_fields["se_pattern_primary"] == "VCP"
        assert "se_explain" not in item.extended_fields
        assert "se_candidates" not in item.extended_fields


# ---------------------------------------------------------------------------
# TestSortOrdering
# ---------------------------------------------------------------------------


class TestSortOrdering:
    def test_sort_composite_score_ascending(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row("C", score=30.0), _make_row("A", score=10.0), _make_row("B", score=20.0)],
        )

        result = repo.query_run(
            run_id, sort=SortSpec(field="composite_score", order=SortOrder.ASC)
        )

        scores = [item.composite_score for item in result.items]
        assert scores == [10.0, 20.0, 30.0]

    def test_sort_composite_score_descending(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row("C", score=30.0), _make_row("A", score=10.0), _make_row("B", score=20.0)],
        )

        result = repo.query_run(
            run_id, sort=SortSpec(field="composite_score", order=SortOrder.DESC)
        )

        scores = [item.composite_score for item in result.items]
        assert scores == [30.0, 20.0, 10.0]

    def test_sort_composite_score_descending_places_null_scores_last(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                _make_row("HIGH", score=90.0),
                FeatureRowWrite(
                    symbol="NEWIPO",
                    as_of_date=date(2026, 2, 17),
                    composite_score=None,
                    overall_rating=None,
                    passes_count=0,
                    details={"rating": "Insufficient Data"},
                ),
                _make_row("MID", score=40.0),
            ],
        )

        result = repo.query_run(
            run_id, sort=SortSpec(field="composite_score", order=SortOrder.DESC)
        )

        assert [item.symbol for item in result.items] == ["HIGH", "MID", "NEWIPO"]

    def test_sort_composite_score_descending_ranks_fully_scored_rows_first(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, _ranking_rows())

        descending = repo.query_run(run_id, sort=SortSpec(field="composite_score"))
        ascending = repo.query_run(
            run_id, sort=SortSpec(field="composite_score", order=SortOrder.ASC)
        )

        assert [item.symbol for item in descending.items] == ["BEST", "CANSLIM", "IPO"]
        assert [item.symbol for item in ascending.items] == ["CANSLIM", "BEST", "IPO"]


def _ranking_rows() -> list[FeatureRowWrite]:
    """IPO carries only the IPO-uplifted composite; the others a core score."""
    group = {"ibd_industry_group": "Software", "gics_sector": "Technology"}
    return [
        FeatureRowWrite(
            symbol="IPO",
            as_of_date=date(2026, 2, 17),
            composite_score=72.0,
            overall_rating=4,
            passes_count=1,
            details={**group, "ipo_score": 65.0, "scan_mode": "ipo_weighted"},
        ),
        FeatureRowWrite(
            symbol="BEST",
            as_of_date=date(2026, 2, 17),
            composite_score=65.0,
            overall_rating=4,
            passes_count=2,
            details={**group, "minervini_score": 65.0, "canslim_score": 62.0},
        ),
        FeatureRowWrite(
            symbol="CANSLIM",
            as_of_date=date(2026, 2, 17),
            composite_score=60.0,
            overall_rating=3,
            passes_count=1,
            details={**group, "canslim_score": 60.0},
        ),
    ]


class TestGetFilterOptionsForRun:
    def test_includes_insufficient_data_rating_from_details_when_overall_rating_is_null(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                _make_row("AAPL", score=85.0),
                FeatureRowWrite(
                    symbol="0100.HK",
                    as_of_date=date(2026, 2, 17),
                    composite_score=None,
                    overall_rating=None,
                    passes_count=0,
                    details={
                        "rating": "Insufficient Data",
                        "ibd_industry_group": "Software",
                        "gics_sector": "Technology",
                    },
                ),
            ],
        )

        options = repo.get_filter_options_for_run(run_id)

        assert "Watch" in options.ratings
        assert "Insufficient Data" in options.ratings


class TestPeerOrdering:
    def test_industry_peers_place_null_scores_last(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol="HIGH",
                    as_of_date=date(2026, 2, 17),
                    composite_score=90.0,
                    overall_rating=4,
                    passes_count=2,
                    details={"ibd_industry_group": "Software", "gics_sector": "Technology"},
                ),
                FeatureRowWrite(
                    symbol="NULLIPO",
                    as_of_date=date(2026, 2, 17),
                    composite_score=None,
                    overall_rating=None,
                    passes_count=0,
                    details={
                        "ibd_industry_group": "Software",
                        "gics_sector": "Technology",
                        "rating": "Insufficient Data",
                    },
                ),
                FeatureRowWrite(
                    symbol="MID",
                    as_of_date=date(2026, 2, 17),
                    composite_score=40.0,
                    overall_rating=3,
                    passes_count=1,
                    details={"ibd_industry_group": "Software", "gics_sector": "Technology"},
                ),
            ],
        )

        peers = repo.get_peers_by_industry_for_run(run_id, "Software")

        assert [peer.symbol for peer in peers] == ["HIGH", "MID", "NULLIPO"]

    def test_industry_peers_bound_by_limit_and_exclusion_keep_rank_order(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol=f"S{score}",
                    as_of_date=date(2026, 2, 17),
                    composite_score=float(score),
                    overall_rating=4,
                    passes_count=2,
                    details={"ibd_industry_group": "Software"},
                )
                for score in (90, 80, 70, 60)
            ],
        )

        bounded = repo.get_peers_by_industry_for_run(
            run_id, "Software", limit=2, exclude_symbol="S90"
        )
        everyone = repo.get_peers_by_industry_for_run(run_id, "Software")

        assert [peer.symbol for peer in bounded] == ["S80", "S70"]
        assert [peer.symbol for peer in everyone] == ["S90", "S80", "S70", "S60"]

    def test_industry_peers_can_include_sparklines(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol="HIGH",
                    as_of_date=date(2026, 2, 17),
                    composite_score=90.0,
                    overall_rating=4,
                    passes_count=2,
                    details={
                        "ibd_industry_group": "Software",
                        "gics_sector": "Technology",
                        "price_sparkline_data": [1.0, 1.1],
                        "rs_sparkline_data": [1.0, 1.2],
                    },
                ),
            ],
        )

        peers = repo.get_peers_by_industry_for_run(
            run_id,
            "Software",
            include_sparklines=True,
        )

        assert peers[0].extended_fields["price_sparkline_data"] == [1.0, 1.1]
        assert peers[0].extended_fields["rs_sparkline_data"] == [1.0, 1.2]

    def test_sector_peers_place_null_scores_last(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                FeatureRowWrite(
                    symbol="HIGH",
                    as_of_date=date(2026, 2, 17),
                    composite_score=90.0,
                    overall_rating=4,
                    passes_count=2,
                    details={"ibd_industry_group": "Software", "gics_sector": "Technology"},
                ),
                FeatureRowWrite(
                    symbol="NULLIPO",
                    as_of_date=date(2026, 2, 17),
                    composite_score=None,
                    overall_rating=None,
                    passes_count=0,
                    details={
                        "ibd_industry_group": "Software",
                        "gics_sector": "Technology",
                        "rating": "Insufficient Data",
                    },
                ),
                FeatureRowWrite(
                    symbol="MID",
                    as_of_date=date(2026, 2, 17),
                    composite_score=40.0,
                    overall_rating=3,
                    passes_count=1,
                    details={"ibd_industry_group": "Semiconductors", "gics_sector": "Technology"},
                ),
            ],
        )

        peers = repo.get_peers_by_sector_for_run(run_id, "Technology")

        assert [peer.symbol for peer in peers] == ["HIGH", "MID", "NULLIPO"]

    def test_peers_rank_fully_scored_rows_first(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, _ranking_rows())

        industry = repo.get_peers_by_industry_for_run(run_id, "Software")
        sector = repo.get_peers_by_sector_for_run(run_id, "Technology")

        assert [peer.symbol for peer in industry] == ["BEST", "CANSLIM", "IPO"]
        assert [peer.symbol for peer in sector] == ["BEST", "CANSLIM", "IPO"]


# ---------------------------------------------------------------------------
# TestPagination
# ---------------------------------------------------------------------------


class TestPagination:
    def test_page_beyond_total_returns_empty_items(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row("A"), _make_row("B"), _make_row("C")],
        )

        result = repo.query_run(run_id, page=PageSpec(page=5, per_page=10))

        assert result.items == ()
        assert result.total == 3


# ---------------------------------------------------------------------------
# TestQueryRunNoNPlusOne
# ---------------------------------------------------------------------------


class TestQueryRunNoNPlusOne:
    def test_query_run_uses_constant_queries(
        self, repo: SqlFeatureStoreRepository, session: Session, engine
    ):
        """Verify query_run executes at most 3 SQL statements (GET + COUNT + SELECT)."""
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [_make_row(f"SYM{i}") for i in range(20)],
        )

        with count_queries(engine) as counter:
            repo.query_run(run_id, page=PageSpec(page=1, per_page=10))

        # 1 = session.get(FeatureRun, run_id), 2 = COUNT(*), 3 = SELECT...LIMIT
        assert counter["count"] <= 3, f"Expected <=3 queries, got {counter['count']}"

    def test_published_run_is_probed_once_per_session(
        self, repo: SqlFeatureStoreRepository, session: Session, engine
    ):
        published = _create_run(session, status="published")
        running = _create_run(session, status="running")
        for run_id in (published, running):
            repo.upsert_snapshot_rows(run_id, [_make_row("A"), _make_row("B")])

        def probes(run_id: int) -> int:
            with count_queries(engine) as counter:
                for _ in range(3):
                    repo.query_run_as_scan_results(
                        run_id, QuerySpec(), include_counts=False
                    )
            return counter["count"] - 3  # one page query per call

        assert probes(published) == 1
        assert probes(running) == 3

        repo.upsert_snapshot_rows(published, [_make_row("C")])
        assert probes(published) == 1

    def test_scan_results_without_counts_skip_the_count_query(
        self, repo: SqlFeatureStoreRepository, session: Session, engine
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [_make_row(f"SYM{i}") for i in range(5)])
        spec = QuerySpec(page=PageSpec(page=1, per_page=2))

        with count_queries(engine) as counted:
            full = repo.query_run_as_scan_results(run_id, spec)
        with count_queries(engine) as uncounted:
            rows_only = repo.query_run_as_scan_results(
                run_id, spec, include_counts=False
            )

        assert full.total == 5
        assert rows_only.total == 2
        assert [item.symbol for item in rows_only.items] == [
            item.symbol for item in full.items
        ]
        assert uncounted["count"] == counted["count"] - 1


# ---------------------------------------------------------------------------
# TestUpsertSnapshotRows (extension)
# ---------------------------------------------------------------------------


class TestUpsertSnapshotRowsExtended:
    def test_empty_rows_returns_zero(self, repo: SqlFeatureStoreRepository, session: Session):
        run_id = _create_run(session)
        assert repo.upsert_snapshot_rows(run_id, []) == 0


# ---------------------------------------------------------------------------
# TestQueryRunDetails — backs the feature-store-first compile path.
# ---------------------------------------------------------------------------


class TestQueryRunDetails:
    """``query_run_details`` returns ``(symbol, details_json)`` tuples that
    flow straight into ``ScanResultRepository.persist_orchestrator_results``.
    """

    def _row(
        self,
        symbol: str,
        score: float,
        details: dict | None = None,
    ) -> FeatureRowWrite:
        return FeatureRowWrite(
            symbol=symbol,
            as_of_date=date(2026, 2, 17),
            composite_score=score,
            overall_rating=3,
            passes_count=1,
            details=details or {"custom_score": score, "current_price": 100.0},
        )

    def test_returns_all_rows_with_no_filters(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [self._row("AAPL", 85.0), self._row("MSFT", 90.0)],
        )

        result = repo.query_run_details(run_id)

        assert sorted(symbol for symbol, _ in result) == ["AAPL", "MSFT"]
        for _, details in result:
            assert isinstance(details, dict)
            assert "custom_score" in details

    def test_applies_range_filter_on_json_field(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                self._row("AAPL", 85.0),
                self._row("MSFT", 65.0),  # below threshold
                self._row("GOOGL", 95.0),
            ],
        )

        spec = FilterSpec().add_range("custom_score", min_value=70.0)
        result = repo.query_run_details(run_id, spec)

        assert sorted(symbol for symbol, _ in result) == ["AAPL", "GOOGL"]

    def test_intersects_with_symbol_allow_list(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                self._row("AAPL", 85.0),
                self._row("MSFT", 80.0),
                self._row("GOOGL", 90.0),
            ],
        )

        result = repo.query_run_details(run_id, symbols=["AAPL", "GOOGL"])

        assert sorted(symbol for symbol, _ in result) == ["AAPL", "GOOGL"]

    def test_normalizes_symbol_allow_list(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [self._row("AAPL", 85.0)])

        result = repo.query_run_details(run_id, symbols=["  aapl ", "AAPL"])

        assert [symbol for symbol, _ in result] == ["AAPL"]

    def test_empty_allow_list_returns_no_rows(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(run_id, [self._row("AAPL", 85.0)])

        assert repo.query_run_details(run_id, symbols=[]) == []

    def test_exclude_filter_keeps_null_json_values(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        """CustomScanner passes missing industry values for exclusions."""
        run_id = _create_run(session)
        repo.upsert_snapshot_rows(
            run_id,
            [
                self._row(
                    "AAPL",
                    85.0,
                    {"custom_score": 85.0, "gics_industry": None},
                ),
                self._row(
                    "MSFT",
                    90.0,
                    {"custom_score": 90.0, "gics_industry": "Software"},
                ),
                self._row(
                    "MO",
                    75.0,
                    {"custom_score": 75.0, "gics_industry": "Tobacco"},
                ),
            ],
        )

        spec = FilterSpec().add_categorical(
            "gics_industry",
            ("Tobacco",),
            mode=FilterMode.EXCLUDE,
        )
        result = repo.query_run_details(run_id, spec)

        assert sorted(symbol for symbol, _ in result) == ["AAPL", "MSFT"]

    def test_raises_for_unknown_run(self, repo: SqlFeatureStoreRepository):
        with pytest.raises(EntityNotFoundError):
            repo.query_run_details(99999)


class TestRefreshPlannerStats:
    def test_skips_non_postgresql_backends(
        self, repo: SqlFeatureStoreRepository, session: Session
    ):
        from sqlalchemy import event

        statements: list[str] = []
        engine = session.get_bind()

        def _capture(_c, _cur, stmt, *_a):
            statements.append(stmt)

        event.listen(engine, "before_cursor_execute", _capture)
        try:
            repo.refresh_planner_stats()
        finally:
            event.remove(engine, "before_cursor_execute", _capture)

        assert statements == []

    def test_executes_targeted_analyze_on_postgresql_engine(self, monkeypatch):
        from contextlib import contextmanager
        from types import SimpleNamespace

        from app.infra.db.repositories import feature_store_repo as mod

        executed: list[str] = []
        committed = False

        class _FakeConn:
            def execute(self, stmt):
                executed.append(str(stmt))

        class _FakeEngine:
            dialect = SimpleNamespace(name="postgresql")

            @contextmanager
            def begin(self):
                nonlocal committed
                yield _FakeConn()
                committed = True

        monkeypatch.setattr(mod, "Engine", _FakeEngine)
        fake_session = SimpleNamespace(get_bind=lambda: _FakeEngine())

        SqlFeatureStoreRepository(fake_session).refresh_planner_stats()

        assert committed is True
        assert executed == [
            "SET LOCAL lock_timeout = '900ms'",
            "SET LOCAL statement_timeout = '30s'",
            "ANALYZE stock_feature_daily (run_id)",
        ]

    def test_skips_non_engine_connection_binds(self):
        from types import SimpleNamespace

        executed: list[str] = []

        class _FakeConnection:
            dialect = SimpleNamespace(name="postgresql")

            def execute(self, stmt):
                executed.append(str(stmt))

        fake_session = SimpleNamespace(get_bind=lambda: _FakeConnection())
        SqlFeatureStoreRepository(fake_session).refresh_planner_stats()

        assert executed == []

    def test_logs_warning_and_does_not_raise_when_get_bind_fails(self, caplog):
        from types import SimpleNamespace

        from app.infra.db.repositories import feature_store_repo as mod

        def _unbound():
            raise RuntimeError("Session is not bound")

        fake_session = SimpleNamespace(get_bind=_unbound)
        with caplog.at_level("WARNING", logger=mod.logger.name):
            SqlFeatureStoreRepository(fake_session).refresh_planner_stats()

        assert "ANALYZE stock_feature_daily (run_id) failed" in caplog.text

    def test_logs_warning_and_does_not_raise_when_analyze_fails(
        self, monkeypatch, caplog
    ):
        from contextlib import contextmanager
        from types import SimpleNamespace

        from app.infra.db.repositories import feature_store_repo as mod

        class _FailingEngine:
            dialect = SimpleNamespace(name="postgresql")

            @contextmanager
            def begin(self):
                raise RuntimeError("lock timeout exceeded")
                yield  # pragma: no cover

        monkeypatch.setattr(mod, "Engine", _FailingEngine)
        fake_session = SimpleNamespace(get_bind=lambda: _FailingEngine())

        with caplog.at_level("WARNING", logger=mod.logger.name):
            SqlFeatureStoreRepository(fake_session).refresh_planner_stats()

        assert "ANALYZE stock_feature_daily (run_id) failed" in caplog.text

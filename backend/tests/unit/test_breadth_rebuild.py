from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import app.services.breadth.rebuild as rebuild_module
from app.database import Base
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.models.breadth_contributor import (
    MarketBreadthContributor,
    MarketBreadthContributorSnapshot,
)
from app.models.market_breadth import MarketBreadth
from app.models.stock_universe import StockUniverse
from app.scripts.rebuild_market_breadth import (
    EXIT_CONFIRMATION_REQUIRED,
    EXIT_VALIDATION_REQUIRED,
    main,
)
from app.services.breadth.rebuild import BreadthRebuildService
from app.services.point_in_time_universe_service import (
    PointInTimeUniverse,
    PointInTimeUniverseMember,
    hash_point_in_time_universe_symbols,
)


class _FakeRebuildService:
    def __init__(self, *, valid: bool = False) -> None:
        self.valid = valid
        self.calls: list[tuple] = []

    def build(self, **kwargs):
        self.calls.append(("build", kwargs))
        return {"processed": 1}

    def validate(self, **kwargs):
        self.calls.append(("validate", kwargs))
        return {"valid": self.valid, "errors": [] if self.valid else ["invalid"]}

    def activate(self):
        self.calls.append(("activate", {}))
        return {"activated": 1}

    def cleanup(self):
        self.calls.append(("cleanup", {}))


def test_table_inspection_uses_the_session_connection(monkeypatch):
    db = MagicMock()
    session_connection = object()
    db.connection.return_value = session_connection
    inspector = MagicMock()
    inspector.has_table.return_value = True
    inspect_mock = MagicMock(return_value=inspector)
    monkeypatch.setattr(rebuild_module, "inspect", inspect_mock)
    service = BreadthRebuildService(db, required_markets=("US",))

    assert service._has_table("market_breadth_rebuild") is True
    inspect_mock.assert_called_once_with(session_connection)


def test_activate_requires_explicit_confirmation():
    service = _FakeRebuildService(valid=True)

    result = main(["activate"], service_factory=lambda: service)

    assert result == EXIT_CONFIRMATION_REQUIRED
    assert service.calls == []


def test_activate_refuses_unvalidated_staging_data():
    service = _FakeRebuildService(valid=False)

    assert (
        main(
            ["activate", "--confirm-replace"],
            service_factory=lambda: service,
        )
        == EXIT_VALIDATION_REQUIRED
    )
    assert [call[0] for call in service.calls] == ["validate"]


def test_build_dispatches_market_and_date_range():
    service = _FakeRebuildService()

    result = main(
        ["build", "--market", "US", "--start-date", "2026-01-01"],
        service_factory=lambda: service,
    )

    assert result == 0
    assert service.calls[0][0] == "build"
    assert service.calls[0][1]["markets"] == ("US",)
    assert service.calls[0][1]["start_date"] == date(2026, 1, 1)


def test_rebuild_does_not_stage_a_date_with_partial_supported_cache_coverage():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            StockUniverse.__table__,
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
        ],
    )
    db = sessionmaker(bind=engine)()
    calculation_date = date(2026, 8, 21)
    index = pd.bdate_range(end=calculation_date, periods=2)
    prices = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.0,
            "Adj Close": 100.0,
            "Volume": 1_000_000,
        },
        index=index,
    )

    class _UniverseService:
        def resolve(self, _db, *, market, as_of_date):
            symbols = ("AAA", "MISSING")
            return PointInTimeUniverse(
                market=market,
                as_of_date=as_of_date,
                symbols=symbols,
                universe_hash=hash_point_in_time_universe_symbols(symbols),
                members=tuple(
                    PointInTimeUniverseMember(symbol=symbol, currency="USD")
                    for symbol in symbols
                ),
            )

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": prices,
        "MISSING": None,
    }
    calendar = SimpleNamespace(
        is_trading_day=lambda _market, day: day == calculation_date,
    )
    service = BreadthRebuildService(
        db,
        price_cache=price_cache,
        universe_service=_UniverseService(),
        calendar_service=calendar,
        required_markets=("US",),
    )

    result = service.build(
        markets=("US",),
        start_date=calculation_date,
        end_date=calculation_date,
    )

    staged_count = db.execute(
        text("SELECT COUNT(*) FROM market_breadth_rebuild")
    ).scalar_one()
    assert result["processed"] == 0
    assert result["markets"]["US"]["error_dates"] == ["2026-08-21"]
    assert staged_count == 0


def test_rebuild_reads_delisted_history_at_its_last_membership_date():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            StockUniverse.__table__,
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
        ],
    )
    db = sessionmaker(bind=engine)()
    calculation_date = date(2026, 8, 21)
    prices = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.0,
            "Adj Close": 100.0,
            "Volume": 1_000_000,
        },
        index=pd.bdate_range(end=calculation_date, periods=2),
    )

    class _UniverseService:
        def resolve(self, _db, *, market, as_of_date):
            symbols = ("DELISTED",)
            return PointInTimeUniverse(
                market=market,
                as_of_date=as_of_date,
                symbols=symbols,
                universe_hash=hash_point_in_time_universe_symbols(symbols),
                members=(
                    PointInTimeUniverseMember(
                        symbol="DELISTED",
                        currency="USD",
                    ),
                ),
            )

    price_cache = MagicMock()

    def cached_histories(
        symbols,
        period,
        *,
        required_as_of_date=None,
        minimum_rows,
    ):
        assert symbols == ["DELISTED"]
        assert period == "2y"
        assert minimum_rows == 1
        return {
            "DELISTED": (prices if required_as_of_date == calculation_date else None)
        }

    price_cache.get_many_cached_only_fresh.side_effect = cached_histories
    service = BreadthRebuildService(
        db,
        price_cache=price_cache,
        universe_service=_UniverseService(),
        calendar_service=SimpleNamespace(
            is_trading_day=lambda _market, day: day == calculation_date,
        ),
        required_markets=("US",),
    )

    result = service.build(
        markets=("US",),
        start_date=calculation_date,
        end_date=calculation_date,
    )

    assert result["processed"] == 1
    assert (
        db.execute(text("SELECT COUNT(*) FROM market_breadth_rebuild")).scalar_one()
        == 1
    )
    assert len(
        db.execute(
            text(
                "SELECT contributor_calculation_signature "
                "FROM market_breadth_rebuild"
            )
        ).scalar_one()
    ) == 64
    price_cache.get_many_cached_only_fresh.assert_called_once_with(
        ["DELISTED"],
        period="2y",
        required_as_of_date=calculation_date,
        minimum_rows=1,
    )


def _staged_one_symbol_rebuild():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            StockUniverse.__table__,
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
        ],
    )
    db = sessionmaker(bind=engine)()
    calculation_date = date(2026, 8, 21)
    prices = pd.DataFrame(
        {
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.0,
            "Adj Close": 100.0,
            "Volume": 1_000_000,
        },
        index=pd.bdate_range(end=calculation_date, periods=2),
    )

    class _UniverseService:
        def resolve(self, _db, *, market, as_of_date):
            return PointInTimeUniverse(
                market=market,
                as_of_date=as_of_date,
                symbols=("AAA",),
                universe_hash=hash_point_in_time_universe_symbols(("AAA",)),
                members=(PointInTimeUniverseMember(symbol="AAA", currency="USD"),),
            )

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {"AAA": prices}
    service = BreadthRebuildService(
        db,
        price_cache=price_cache,
        universe_service=_UniverseService(),
        calendar_service=SimpleNamespace(
            is_trading_day=lambda _market, day: day == calculation_date,
        ),
        required_markets=("US",),
    )
    service.build(markets=("US",), start_date=calculation_date, end_date=calculation_date)
    return db, service


def test_rebuild_stages_participation_and_accepts_an_empty_sma200_denominator():
    db, service = _staged_one_symbol_rebuild()

    row = db.execute(
        text(
            "SELECT sma200_eligible_count, above_sma200_pct, "
            "off_high_eligible_count, down_20pct_from_high_pct "
            "FROM market_breadth_rebuild"
        )
    ).one()

    assert tuple(row) == (0, None, 1, 0.0)
    assert service.validate()["valid"] is True


def test_rebuild_validation_rejects_a_participation_pct_that_does_not_reconcile():
    db, service = _staged_one_symbol_rebuild()
    db.execute(text("UPDATE market_breadth_rebuild SET down_20pct_from_high_pct = 50.0"))

    result = service.validate()

    assert result["valid"] is False
    assert any(
        error.startswith("pct_reconciliation:down_20pct_from_high_pct")
        for error in result["errors"]
    )


def test_rebuild_stages_short_term_participation_and_template_entries():
    db, service = _staged_one_symbol_rebuild()

    row = db.execute(
        text(
            "SELECT sma20_eligible_count, above_sma20_pct, sma50_eligible_count, "
            "above_sma50_pct, trend_template_entry_eligible_count, "
            "trend_template_entry_count FROM market_breadth_rebuild"
        )
    ).one()

    assert tuple(row) == (0, None, 0, None, 0, 0)
    assert service.validate()["valid"] is True


@pytest.mark.parametrize(
    ("assignment", "error_prefix"),
    [
        ("above_sma50_pct = 50.0", "pct_reconciliation:above_sma50_pct"),
        (
            "trend_template_entry_count = 1",
            "count_exceeds_eligibility:trend_template_entry_count",
        ),
        (
            "trend_template_entry_count = -1",
            "count_exceeds_eligibility:trend_template_entry_count",
        ),
        (
            "trend_template_entry_count = NULL",
            "count_exceeds_eligibility:trend_template_entry_count",
        ),
        (
            "up_4pct_near_high_count = -1",
            "count_exceeds_eligibility:up_4pct_near_high_count",
        ),
    ],
)
def test_rebuild_validation_rejects_short_term_fields_that_do_not_reconcile(
    assignment, error_prefix
):
    db, service = _staged_one_symbol_rebuild()
    db.execute(text(f"UPDATE market_breadth_rebuild SET {assignment}"))

    result = service.validate()

    assert result["valid"] is False
    assert any(error.startswith(error_prefix) for error in result["errors"])


def test_rebuild_bulk_stages_contributors_for_retained_sessions_only():
    from sqlalchemy import event

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(
        engine,
        tables=[
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            StockUniverse.__table__,
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
        ],
    )
    db = sessionmaker(bind=engine)()
    sessions = tuple(
        value.date() for value in pd.bdate_range(end=date(2026, 8, 21), periods=25)
    )
    index = pd.bdate_range(end=sessions[-1], periods=80)
    close = [100.0 * (1.05 if position % 2 else 1.0) for position in range(80)]
    prices = pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Adj Close": close,
            "Volume": [1_000_000.0 + 1_000.0 * position for position in range(80)],
        },
        index=index,
    )
    symbols = ("AAA", "BBB", "CCC")

    class _UniverseService:
        def resolve(self, _db, *, market, as_of_date):
            return PointInTimeUniverse(
                market=market,
                as_of_date=as_of_date,
                symbols=symbols,
                universe_hash=hash_point_in_time_universe_symbols(symbols),
                members=tuple(
                    PointInTimeUniverseMember(symbol=symbol, currency="USD")
                    for symbol in symbols
                ),
            )

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(symbols, prices)
    service = BreadthRebuildService(
        db,
        price_cache=price_cache,
        universe_service=_UniverseService(),
        calendar_service=SimpleNamespace(
            is_trading_day=lambda _market, day: day in sessions,
        ),
        required_markets=("US",),
    )
    contributor_inserts: list[int] = []

    def record(_conn, _cursor, statement, parameters, _context, executemany):
        if statement.startswith("INSERT INTO market_breadth_contributors_rebuild"):
            contributor_inserts.append(len(parameters) if executemany else 1)

    event.listen(engine, "before_cursor_execute", record)
    try:
        result = service.build(
            markets=("US",), start_date=sessions[0], end_date=sessions[-1]
        )
    finally:
        event.remove(engine, "before_cursor_execute", record)

    retained = [value.isoformat() for value in sessions[-20:]]
    assert result["processed"] == 25
    assert db.execute(
        text("SELECT COUNT(*) FROM market_breadth_rebuild")
    ).scalar_one() == 25
    assert contributor_inserts == [len(symbols) * 20]
    assert [
        str(value)
        for value in db.execute(
            text(
                "SELECT DISTINCT date FROM market_breadth_contributors_rebuild "
                "ORDER BY date"
            )
        ).scalars()
    ] == retained
    assert [
        str(value)
        for value in db.execute(
            text(
                "SELECT date FROM market_breadth_contributor_snapshots_rebuild "
                "ORDER BY date"
            )
        ).scalars()
    ] == retained


def test_stage_results_deduplicates_duplicate_dates_and_respects_retained_filter():
    from app.services.breadth.persistence import BreadthPersistence

    db, service = _staged_one_symbol_rebuild()
    target_date = date(2026, 3, 25)
    row = db.execute(
        text(
            "SELECT market, date, stocks_up_4pct, stocks_down_4pct, ratio_5day, "
            "ratio_10day, stocks_up_25pct_quarter, stocks_down_25pct_quarter, "
            "stocks_up_25pct_month, stocks_down_25pct_month, stocks_up_50pct_month, "
            "stocks_down_50pct_month, stocks_up_13pct_34days, stocks_down_13pct_34days, "
            "total_stocks_scanned, above_sma50_count, sma50_eligible_count, "
            "above_sma50_pct, above_sma200_count, sma200_eligible_count, "
            "above_sma200_pct, trend_template_entry_count, up_4pct_near_high_count "
            "FROM market_breadth_rebuild"
        )
    ).mappings().one()
    from app.services.breadth.types import (
        BreadthContributorSnapshotResult,
        BreadthDailyResult,
        BreadthEligibilityCounts,
        BreadthIndicatorValues,
        CURRENT_BREADTH_CALCULATION_REVISION,
    )

    daily = BreadthDailyResult(
        market=row["market"],
        calculation_date=target_date,
        values=BreadthIndicatorValues(
            stocks_up_4pct=row["stocks_up_4pct"],
            stocks_down_4pct=row["stocks_down_4pct"],
            ratio_5day=row["ratio_5day"],
            ratio_10day=row["ratio_10day"],
            stocks_up_25pct_quarter=row["stocks_up_25pct_quarter"],
            stocks_down_25pct_quarter=row["stocks_down_25pct_quarter"],
            stocks_up_25pct_month=row["stocks_up_25pct_month"],
            stocks_down_25pct_month=row["stocks_down_25pct_month"],
            stocks_up_50pct_month=row["stocks_up_50pct_month"],
            stocks_down_50pct_month=row["stocks_down_50pct_month"],
            stocks_up_13pct_34days=row["stocks_up_13pct_34days"],
            stocks_down_13pct_34days=row["stocks_down_13pct_34days"],
            above_sma50_count=row["above_sma50_count"],
            above_sma50_pct=row["above_sma50_pct"],
            above_sma200_count=row["above_sma200_count"],
            above_sma200_pct=row["above_sma200_pct"],
            trend_template_entry_count=row["trend_template_entry_count"],
            up_4pct_near_high_count=row["up_4pct_near_high_count"],
        ),
        eligibility=BreadthEligibilityCounts(
            sma50_eligible_count=row["sma50_eligible_count"],
            sma200_eligible_count=row["sma200_eligible_count"],
        ),
        broad_universe_count=row["total_stocks_scanned"],
        eligibility_signature="sig-elig",
        stockbee_eligibility_signature="sig-stockbee",
        calculation_revision=CURRENT_BREADTH_CALCULATION_REVISION,
    )
    schema_id = db.execute(
        text("SELECT schema_id FROM market_breadth_contributor_snapshots_rebuild")
    ).scalar_one()

    snap = BreadthContributorSnapshotResult(
        market=row["market"],
        calculation_date=target_date,
        calculation_revision=CURRENT_BREADTH_CALCULATION_REVISION,
        schema_id=schema_id,
        contributors=(),
    )

    staged = service.stage_results(
        [daily, daily],
        contributor_snapshots_by_date={target_date: snap},
    )
    assert staged == 1

    # Persisting when DB retention expands beyond retained_snapshot_dates must abort and roll back
    # rather than writing an un-enriched snapshot (letting the backfill executor refresh metadata).
    from app.services.breadth.persistence import BreadthRetentionWindowExpanded

    persistence = BreadthPersistence(db)
    with pytest.raises(BreadthRetentionWindowExpanded) as exc_info:
        persistence.upsert_many(
            [daily],
            contributor_snapshots_by_date={target_date: snap},
            retained_snapshot_dates=frozenset(),
        )
    assert exc_info.value.missing_dates == frozenset({target_date})
    assert (
        db.execute(
            text("SELECT COUNT(*) FROM market_breadth_contributor_snapshots")
        ).scalar_one()
        == 0
    )

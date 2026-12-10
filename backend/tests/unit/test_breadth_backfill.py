from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import app.services.breadth_backfill as breadth_backfill_module
from app.database import Base
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.models.breadth_contributor import (
    MarketBreadthContributor,
    MarketBreadthContributorSnapshot,
)
from app.models.market_breadth import MarketBreadth
from app.models.stock_universe import UNIVERSE_STATUS_ACTIVE, StockUniverse
from app.services.breadth.contributors import contributor_calculation_signature
from app.services.breadth.types import BreadthUniverseMember, BreadthUniverseSnapshot
from app.services.breadth.universe import breadth_eligibility_signature
from app.services.breadth_backfill import (
    BreadthBackfillExecutor,
    BreadthBackfillPlan,
    BreadthContributorBackfillIncomplete,
)
from app.services.breadth_calculator_service import BreadthCalculatorService
from app.services.derived_data_execution_policy import (
    DerivedDataExecutionMode,
    DerivedDataExecutionPolicy,
    DerivedDataTargetKind,
)
from app.services.static_breadth_eligibility import (
    static_breadth_eligibility_signature,
)


def _flat_price_df(
    end_date: date,
    close: float = 100.0,
    periods: int = 80,
) -> pd.DataFrame:
    index = pd.bdate_range(end=end_date, periods=periods)
    closes = [close] * len(index)
    return pd.DataFrame(
        {
            "Open": closes,
            "High": closes,
            "Low": closes,
            "Close": closes,
            "Adj Close": closes,
            "Volume": [1_000_000] * len(index),
        },
        index=index,
    )


def _make_db_session(*, enforce_foreign_keys: bool = False):
    engine = create_engine("sqlite:///:memory:")
    if enforce_foreign_keys:
        # As PostgreSQL does: deleting a snapshot cascades to its contributors.
        event.listen(engine, "connect", lambda conn, _record: conn.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(
        engine,
        tables=[
            StockUniverse.__table__,
            MarketBreadth.__table__,
            MarketBreadthContributorSnapshot.__table__,
            MarketBreadthContributor.__table__,
            FeatureRun.__table__,
            StockFeatureDaily.__table__,
        ],
    )
    return sessionmaker(bind=engine)()


@pytest.fixture(autouse=True)
def _use_current_rows_as_default_backfill_universe(monkeypatch):
    """Keep legacy unit tests focused on calculation rather than lifecycle data."""

    def snapshots(db, market, dates):
        rows = sorted(
            db.query(StockUniverse)
            .filter(
                StockUniverse.market == market,
                StockUniverse.is_active == True,
                StockUniverse.is_common_stock.is_(True),
            )
            .all(),
            key=lambda row: row.symbol,
        )
        members = tuple(BreadthUniverseMember(row.symbol, row.currency) for row in rows)
        signature = breadth_eligibility_signature(member.symbol for member in members)
        return {
            calculation_date: BreadthUniverseSnapshot(
                calculation_date=calculation_date,
                members=members,
                broad_signature=signature,
            )
            for calculation_date in dates
        }

    monkeypatch.setattr(
        breadth_backfill_module,
        "build_breadth_universe_snapshots",
        snapshots,
    )


def test_backfill_plan_canonicalizes_symbols_and_derives_signature():
    calculation_date = date(2026, 3, 20)
    expected_signature = static_breadth_eligibility_signature(("AAA", "BBB"))

    plan = BreadthBackfillPlan.from_legacy(
        dates=[calculation_date],
        eligible_symbols_by_date={
            calculation_date: ("BBB", "AAA", "AAA"),
        },
        eligibility_signatures_by_date={
            calculation_date: expected_signature,
        },
    )

    universe = plan.universe_for(calculation_date)
    assert universe is not None
    assert universe.symbols == ("AAA", "BBB")
    assert universe.eligibility_signature == expected_signature


@pytest.mark.parametrize(
    ("eligible_symbols_by_date", "eligibility_signatures_by_date"),
    [
        ({date(2026, 3, 20): ("AAA",)}, None),
        (None, {date(2026, 3, 20): "signature"}),
    ],
)
def test_backfill_plan_rejects_half_supplied_legacy_contract(
    eligible_symbols_by_date,
    eligibility_signatures_by_date,
):
    with pytest.raises(ValueError, match="must be supplied together"):
        BreadthBackfillPlan.from_legacy(
            dates=[date(2026, 3, 20)],
            eligible_symbols_by_date=eligible_symbols_by_date,
            eligibility_signatures_by_date=eligibility_signatures_by_date,
        )


def test_backfill_plan_rejects_missing_requested_date():
    with pytest.raises(ValueError, match="missing for 2026-03-21"):
        BreadthBackfillPlan.from_legacy(
            dates=[date(2026, 3, 20), date(2026, 3, 21)],
            eligible_symbols_by_date={
                date(2026, 3, 20): ("AAA",),
            },
            eligibility_signatures_by_date={
                date(2026, 3, 20): static_breadth_eligibility_signature(("AAA",)),
            },
        )


def test_backfill_plan_rejects_signature_for_different_symbols():
    calculation_date = date(2026, 3, 20)

    with pytest.raises(ValueError, match="signature does not match"):
        BreadthBackfillPlan.from_legacy(
            dates=[calculation_date],
            eligible_symbols_by_date={calculation_date: ("AAA",)},
            eligibility_signatures_by_date={
                calculation_date: static_breadth_eligibility_signature(("BBB",)),
            },
        )


def test_backfill_plan_without_explicit_eligibility_preserves_legacy_mode():
    calculation_date = date(2026, 3, 20)

    plan = BreadthBackfillPlan.from_legacy(
        dates=[calculation_date],
        eligible_symbols_by_date=None,
        eligibility_signatures_by_date=None,
    )

    assert plan.dates == (calculation_date,)
    assert plan.universe_for(calculation_date) is None


def test_backfill_without_explicit_universes_resolves_membership_per_date(
    monkeypatch,
):
    db = _make_db_session()
    first_date = date(2026, 3, 19)
    second_date = date(2026, 3, 20)
    db.add_all(
        [
            StockUniverse(
                symbol="AAA",
                market="US",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
            ),
            StockUniverse(
                symbol="RECENT",
                market="US",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
            ),
        ]
    )
    db.commit()

    def point_in_time_snapshots(_db, market, dates):
        assert market == "US"
        assert tuple(dates) == (first_date, second_date)
        return {
            first_date: BreadthUniverseSnapshot(
                calculation_date=first_date,
                members=(BreadthUniverseMember("AAA", "USD"),),
                broad_signature="first",
            ),
            second_date: BreadthUniverseSnapshot(
                calculation_date=second_date,
                members=(
                    BreadthUniverseMember("AAA", "USD"),
                    BreadthUniverseMember("RECENT", "USD"),
                ),
                broad_signature="second",
            ),
        }

    monkeypatch.setattr(
        breadth_backfill_module,
        "build_breadth_universe_snapshots",
        point_in_time_snapshots,
        raising=False,
    )
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": _flat_price_df(second_date),
        "RECENT": _flat_price_df(second_date),
    }

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        first_date,
        second_date,
        trading_dates=[first_date, second_date],
    )

    assert result["processed"] == 2
    stored = {
        row.date: row.broad_universe_count
        for row in db.query(MarketBreadth)
        .filter(MarketBreadth.date.in_((first_date, second_date)))
        .all()
    }
    assert stored == {first_date: 1, second_date: 2}
    assert db.query(MarketBreadthContributorSnapshot).count() == 2


def test_contributor_only_backfill_never_updates_aggregate_rows():
    db = _make_db_session()
    calculation_date = date(2026, 3, 20)
    db.add(
        StockUniverse(
            symbol="AAA",
            name="Alpha",
            market="US",
            currency="USD",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            is_common_stock=True,
        )
    )
    db.add(
        MarketBreadth(
            market="US",
            date=calculation_date,
            calculation_revision=3,
            stocks_up_4pct=0,
            stocks_down_4pct=0,
            stocks_up_25pct_quarter=0,
            stocks_down_25pct_quarter=0,
            stocks_up_25pct_month=0,
            stocks_down_25pct_month=0,
            stocks_up_50pct_month=0,
            stocks_down_50pct_month=0,
            stocks_up_13pct_34days=0,
            stocks_down_13pct_34days=0,
            atr_10x_extension_count=0,
            contributor_calculation_signature=(
                contributor_calculation_signature(())
            ),
            total_stocks_scanned=1,
        )
    )
    db.commit()
    aggregate = db.query(MarketBreadth).one()
    aggregate_id = aggregate.id
    original_created_at = aggregate.created_at
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": _flat_price_df(calculation_date),
    }
    calculator = BreadthCalculatorService(db, price_cache, market="US")
    policy = DerivedDataExecutionPolicy(
        mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
        target_kind=DerivedDataTargetKind.HISTORICAL,
    )

    result = (
        BreadthBackfillExecutor(calculator)
        .execute(
            BreadthBackfillPlan(dates=(calculation_date,)),
            policy=policy,
            require_complete_cache_coverage=True,
            contributor_only=True,
        )
        .to_legacy_dict()
    )

    db.expire_all()
    aggregate = db.query(MarketBreadth).one()
    assert result["processed"] == 1
    assert aggregate.id == aggregate_id
    assert aggregate.created_at == original_created_at
    assert aggregate.total_stocks_scanned == 1
    assert db.query(MarketBreadthContributorSnapshot).count() == 1


def test_contributor_only_backfill_fails_when_metadata_source_is_unavailable(
    monkeypatch,
):
    db = _make_db_session()
    calculation_date = date(2026, 3, 20)
    db.add(
        StockUniverse(
            symbol="AAA",
            name="Alpha",
            market="US",
            currency="USD",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            is_common_stock=True,
        )
    )
    db.add(
        MarketBreadth(
            market="US",
            date=calculation_date,
            calculation_revision=3,
            stocks_up_4pct=0,
            stocks_down_4pct=0,
            stocks_up_25pct_quarter=0,
            stocks_down_25pct_quarter=0,
            stocks_up_25pct_month=0,
            stocks_down_25pct_month=0,
            stocks_up_50pct_month=0,
            stocks_down_50pct_month=0,
            stocks_up_13pct_34days=0,
            stocks_down_13pct_34days=0,
            atr_10x_extension_count=0,
            total_stocks_scanned=1,
        )
    )
    db.commit()
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": _flat_price_df(calculation_date),
    }
    monkeypatch.setattr(
        breadth_backfill_module.BreadthContributorMetadataLoader,
        "historical",
        MagicMock(side_effect=RuntimeError("metadata database unavailable")),
    )
    calculator = BreadthCalculatorService(db, price_cache, market="US")

    with pytest.raises(
        BreadthContributorBackfillIncomplete,
        match="metadata",
    ):
        BreadthBackfillExecutor(calculator).execute(
            BreadthBackfillPlan(dates=(calculation_date,)),
            policy=DerivedDataExecutionPolicy(
                mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
                target_kind=DerivedDataTargetKind.HISTORICAL,
            ),
            require_complete_cache_coverage=True,
            contributor_only=True,
        )

    assert db.query(MarketBreadthContributorSnapshot).count() == 0


def test_aggregate_backfill_recovers_session_after_metadata_failure(monkeypatch):
    db = _make_db_session()
    calculation_date = date(2026, 3, 20)
    db.add(
        StockUniverse(
            symbol="AAA",
            name="Alpha",
            market="US",
            currency="USD",
            is_active=True,
            status=UNIVERSE_STATUS_ACTIVE,
            is_common_stock=True,
        )
    )
    db.commit()
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": _flat_price_df(calculation_date),
    }
    calculator = BreadthCalculatorService(db, price_cache, market="US")
    transaction = {"aborted": False, "rollbacks": 0}
    original_rollback = db.rollback

    def fail_metadata(*_args, **_kwargs):
        transaction["aborted"] = True
        raise RuntimeError("metadata database unavailable")

    def recover_session():
        transaction["rollbacks"] += 1
        transaction["aborted"] = False
        original_rollback()

    def load_ratio_context(_processed_dates):
        assert transaction["aborted"] is False, "session was not recovered"
        return []

    monkeypatch.setattr(
        breadth_backfill_module.BreadthContributorMetadataLoader,
        "historical",
        fail_metadata,
    )
    monkeypatch.setattr(db, "rollback", recover_session)
    monkeypatch.setattr(
        calculator,
        "_load_ratio_context_counts",
        load_ratio_context,
    )

    result = BreadthBackfillExecutor(calculator).execute(
        BreadthBackfillPlan(dates=(calculation_date,)),
        policy=DerivedDataExecutionPolicy(
            mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
            target_kind=DerivedDataTargetKind.HISTORICAL,
        ),
        require_complete_cache_coverage=True,
    )

    assert result.to_legacy_dict()["processed"] == 1
    assert transaction["rollbacks"] == 1
    assert db.query(MarketBreadth).count() == 1
    assert db.query(MarketBreadthContributorSnapshot).count() == 0


def test_implicit_backfill_loads_members_at_final_requested_membership_date(
    monkeypatch,
):
    db = _make_db_session()
    first_date = date(2026, 3, 19)
    second_date = date(2026, 3, 20)

    def point_in_time_snapshots(_db, market, dates):
        assert market == "US"
        assert tuple(dates) == (first_date, second_date)
        return {
            first_date: BreadthUniverseSnapshot(
                calculation_date=first_date,
                members=(BreadthUniverseMember("DELISTED", "USD"),),
                broad_signature="first",
            ),
            second_date: BreadthUniverseSnapshot(
                calculation_date=second_date,
                members=(BreadthUniverseMember("CURRENT", "USD"),),
                broad_signature="second",
            ),
        }

    monkeypatch.setattr(
        breadth_backfill_module,
        "build_breadth_universe_snapshots",
        point_in_time_snapshots,
        raising=False,
    )
    expected_date_by_symbol = {
        "DELISTED": first_date,
        "CURRENT": second_date,
    }

    def cached_prices(symbols, period, *, required_as_of_date=None):
        assert period == "2y"
        return {
            symbol: (
                _flat_price_df(expected_date_by_symbol[symbol])
                if required_as_of_date == expected_date_by_symbol[symbol]
                else None
            )
            for symbol in symbols
        }

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.side_effect = cached_prices
    price_cache.get_historical_data.return_value = None

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        first_date,
        second_date,
        trading_dates=[first_date, second_date],
    )

    assert result["processed"] == 2
    assert result["error_dates"] == []


def test_backfill_range_reuses_loaded_histories_and_computes_chronological_ratios(
    monkeypatch,
):
    db = _make_db_session()
    db.add_all(
        [
            StockUniverse(symbol="AAA", is_active=True, status=UNIVERSE_STATUS_ACTIVE),
            StockUniverse(symbol="BBB", is_active=True, status=UNIVERSE_STATUS_ACTIVE),
        ]
    )

    prior_dates = [date(2026, 3, day) for day in range(2, 12)]
    for prior_date in prior_dates:
        db.add(
            MarketBreadth(
                date=prior_date,
                stocks_up_4pct=2,
                stocks_down_4pct=1,
                ratio_5day=2.0,
                ratio_10day=2.0,
                stocks_up_25pct_quarter=0,
                stocks_down_25pct_quarter=0,
                stocks_up_25pct_month=0,
                stocks_down_25pct_month=0,
                stocks_up_50pct_month=0,
                stocks_down_50pct_month=0,
                stocks_up_13pct_34days=0,
                stocks_down_13pct_34days=0,
                total_stocks_scanned=2,
                broad_universe_count=2,
                calculation_revision=3,
            )
        )
    db.commit()

    aaa_df = _flat_price_df(date(2026, 3, 13))
    bbb_df = _flat_price_df(date(2026, 3, 13))
    aaa_df.loc[pd.Timestamp(date(2026, 3, 12)), ["Close", "Adj Close"]] = 105.0
    aaa_df.loc[pd.Timestamp(date(2026, 3, 13)), ["Close", "Adj Close"]] = 110.0
    bbb_df.loc[pd.Timestamp(date(2026, 3, 12)), ["Close", "Adj Close"]] = 95.0
    bbb_df.loc[pd.Timestamp(date(2026, 3, 13)), ["Close", "Adj Close"]] = 100.0
    for frame in (aaa_df, bbb_df):
        frame.loc[pd.Timestamp(date(2026, 3, 12)), "Volume"] = 1_100_000
        frame.loc[pd.Timestamp(date(2026, 3, 13)), "Volume"] = 1_200_000

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {"AAA": aaa_df, "BBB": None}
    price_cache.get_historical_data.return_value = bbb_df
    service = BreadthCalculatorService(db, price_cache)
    trading_dates = [date(2026, 3, 12), date(2026, 3, 13)]

    result = service.backfill_range(
        trading_dates[0], trading_dates[-1], trading_dates=trading_dates
    )

    assert result == {
        "total_dates": 2,
        "processed": 2,
        "errors": 0,
        "error_dates": [],
    }
    price_cache.get_many_cached_only_fresh.assert_called_once_with(
        ["AAA", "BBB"],
        period="2y",
        required_as_of_date=trading_dates[-1],
    )
    price_cache.get_many_cached_only.assert_not_called()
    price_cache.get_historical_data.assert_called_once_with(symbol="BBB", period="2y")

    stored = (
        db.query(MarketBreadth)
        .filter(MarketBreadth.date.in_(trading_dates))
        .order_by(MarketBreadth.date.asc())
        .all()
    )

    assert len(stored) == 2
    assert stored[0].stocks_up_4pct == 1
    assert stored[0].stocks_down_4pct == 1
    assert stored[0].ratio_5day == 1.8
    assert stored[0].ratio_10day == 1.9
    assert stored[1].stocks_up_4pct == 2
    assert stored[1].stocks_down_4pct == 0
    assert stored[1].ratio_5day == 2.25
    assert stored[1].ratio_10day == 2.11


def test_backfill_range_excludes_explicit_non_common_instruments():
    db = _make_db_session()
    calculation_date = date(2026, 3, 20)
    db.add_all(
        [
            StockUniverse(
                symbol="AAA",
                market="US",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                is_common_stock=True,
            ),
            StockUniverse(
                symbol="SPY",
                market="US",
                is_active=True,
                status=UNIVERSE_STATUS_ACTIVE,
                is_common_stock=False,
            ),
        ]
    )
    db.commit()
    price_cache = MagicMock()
    histories = {
        "AAA": _flat_price_df(calculation_date),
        "SPY": _flat_price_df(calculation_date),
    }
    price_cache.get_many_cached_only_fresh.side_effect = (
        lambda symbols, period, *, required_as_of_date: {
            symbol: histories[symbol]
            for symbol in symbols
            if required_as_of_date == calculation_date
        }
    )
    service = BreadthCalculatorService(db, price_cache)

    service.backfill_range(
        calculation_date,
        calculation_date,
        trading_dates=[calculation_date],
    )

    stored = (
        db.query(MarketBreadth).filter(MarketBreadth.date == calculation_date).one()
    )
    assert stored.broad_universe_count == 1
    price_cache.get_many_cached_only_fresh.assert_called_once_with(
        ["AAA"],
        period="2y",
        required_as_of_date=calculation_date,
    )


def test_backfill_range_scans_only_explicit_date_specific_eligible_symbols():
    db = _make_db_session()
    first_date = date(2026, 3, 19)
    second_date = date(2026, 3, 20)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "AAA": _flat_price_df(second_date),
        "BBB": _flat_price_df(second_date),
    }
    service = BreadthCalculatorService(db, price_cache)
    aaa_signature = static_breadth_eligibility_signature(("AAA",))
    bbb_signature = static_breadth_eligibility_signature(("BBB",))

    result = service.backfill_range(
        first_date,
        second_date,
        trading_dates=[first_date, second_date],
        eligible_symbols_by_date={
            first_date: ("AAA",),
            second_date: ("BBB",),
        },
        eligibility_signatures_by_date={
            first_date: aaa_signature,
            second_date: bbb_signature,
        },
    )

    price_cache.get_many_cached_only_fresh.assert_called_once_with(
        ["AAA", "BBB"], period="2y"
    )
    assert result["eligible_stocks_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }
    assert result["scanned_stocks_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }
    assert result["broad_universe_stocks_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }
    assert result["calculation_errors_by_date"] == {
        "2026-03-19": 0,
        "2026-03-20": 0,
    }
    stored = {
        row.date: row.eligibility_signature
        for row in db.query(MarketBreadth).filter(
            MarketBreadth.date.in_([first_date, second_date])
        )
    }
    assert stored == {first_date: aaa_signature, second_date: bbb_signature}


def test_backfill_range_validates_historical_symbols_on_their_eligible_date():
    db = _make_db_session()
    historical_date = date(2026, 3, 19)
    current_date = date(2026, 3, 20)
    eligible_date_by_symbol = {
        "CURRENT": current_date,
        "HISTORICAL": historical_date,
    }

    def cached_prices(symbols, period, *, required_as_of_date, minimum_rows):
        assert period == "2y"
        assert minimum_rows == 1
        return {
            symbol: (
                _flat_price_df(eligible_date_by_symbol[symbol])
                if required_as_of_date == eligible_date_by_symbol[symbol]
                else None
            )
            for symbol in symbols
        }

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.side_effect = cached_prices
    service = BreadthCalculatorService(db, price_cache)

    result = service.backfill_range(
        historical_date,
        current_date,
        trading_dates=[historical_date, current_date],
        cache_only=True,
        required_as_of_date=current_date,
        eligible_symbols_by_date={
            historical_date: ("HISTORICAL",),
            current_date: ("CURRENT",),
        },
        eligibility_signatures_by_date={
            historical_date: static_breadth_eligibility_signature(("HISTORICAL",)),
            current_date: static_breadth_eligibility_signature(("CURRENT",)),
        },
    )

    assert result["scanned_stocks_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }
    assert result["broad_universe_stocks_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }


def test_backfill_range_reports_malformed_history_on_every_applicable_date():
    db = _make_db_session()
    first_date = date(2026, 3, 19)
    second_date = date(2026, 3, 20)
    malformed = _flat_price_df(second_date).drop(columns=["Adj Close"])
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {"AAA": malformed}
    service = BreadthCalculatorService(db, price_cache)
    signature = static_breadth_eligibility_signature(("AAA",))

    result = service.backfill_range(
        first_date,
        second_date,
        trading_dates=[first_date, second_date],
        cache_only=True,
        eligible_symbols_by_date={
            first_date: ("AAA",),
            second_date: ("AAA",),
        },
        eligibility_signatures_by_date={
            first_date: signature,
            second_date: signature,
        },
    )

    assert result["calculation_errors_by_date"] == {
        "2026-03-19": 1,
        "2026-03-20": 1,
    }


def test_backfill_range_preserves_existing_failed_date_in_ratio_context():
    db = _make_db_session()
    failed_date = date(2026, 3, 19)
    processed_date = date(2026, 3, 20)
    for seed_date in pd.bdate_range(end="2026-03-18", periods=9).date:
        db.add(
            MarketBreadth(
                market="US",
                date=seed_date,
                stocks_up_4pct=1,
                stocks_down_4pct=1,
                total_stocks_scanned=1,
                broad_universe_count=1,
                calculation_revision=3,
            )
        )
    db.add(
        MarketBreadth(
            market="US",
            date=failed_date,
            stocks_up_4pct=0,
            stocks_down_4pct=10,
            total_stocks_scanned=10,
            broad_universe_count=10,
            calculation_revision=3,
        )
    )
    db.commit()

    history = _flat_price_df(processed_date)
    history = history.drop(index=pd.Timestamp(failed_date))
    history.loc[pd.Timestamp(processed_date), ["Close", "Adj Close"]] = 105.0
    history.loc[pd.Timestamp(processed_date), "Volume"] = 1_100_000
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {"AAA": history}
    service = BreadthCalculatorService(db, price_cache)
    signature = static_breadth_eligibility_signature(("AAA",))

    result = service.backfill_range(
        failed_date,
        processed_date,
        trading_dates=[failed_date, processed_date],
        cache_only=True,
        eligible_symbols_by_date={
            failed_date: ("AAA",),
            processed_date: ("AAA",),
        },
        eligibility_signatures_by_date={
            failed_date: signature,
            processed_date: signature,
        },
    )

    stored = db.query(MarketBreadth).filter(MarketBreadth.date == processed_date).one()
    assert result["error_dates"] == ["2026-03-19"]
    assert stored.ratio_5day == 0.31
    assert stored.ratio_10day == 0.5


def test_strict_backfill_rejects_date_with_supported_missing_target_session():
    db = _make_db_session()
    missing_date = date(2026, 3, 19)
    complete_date = date(2026, 3, 20)
    complete_history = _flat_price_df(complete_date)
    incomplete_history = complete_history.drop(index=pd.Timestamp(missing_date))
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = {
        "COMPLETE": complete_history,
        "INCOMPLETE": incomplete_history,
    }
    service = BreadthCalculatorService(db, price_cache)
    symbols = ("COMPLETE", "INCOMPLETE", "WARRANT-W")
    signature = static_breadth_eligibility_signature(symbols)
    plan = BreadthBackfillPlan.from_legacy(
        dates=(missing_date, complete_date),
        eligible_symbols_by_date={
            missing_date: symbols,
            complete_date: symbols,
        },
        eligibility_signatures_by_date={
            missing_date: signature,
            complete_date: signature,
        },
    )

    result = (
        BreadthBackfillExecutor(service)
        .execute(
            plan,
            policy=DerivedDataExecutionPolicy(
                mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
                target_kind=DerivedDataTargetKind.HISTORICAL,
            ),
            exclude_unsupported_price_symbols=True,
            required_as_of_date=complete_date,
            require_complete_cache_coverage=True,
        )
        .to_legacy_dict()
    )

    assert result["processed"] == 1
    assert result["error_dates"] == [missing_date.isoformat()]
    assert [row.date for row in db.query(MarketBreadth).all()] == [complete_date]


def test_backfill_range_rejects_signature_for_different_eligible_symbols():
    db = _make_db_session()
    calculation_date = date(2026, 3, 20)
    service = BreadthCalculatorService(db, MagicMock())

    with pytest.raises(ValueError, match="signature does not match"):
        service.backfill_range(
            calculation_date,
            calculation_date,
            trading_dates=[calculation_date],
            eligible_symbols_by_date={calculation_date: ("AAA",)},
            eligibility_signatures_by_date={calculation_date: "wrong"},
        )


def _walk_df(end_date: date, seed: int, periods: int = 320) -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end=end_date, periods=periods)
    close = 40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, len(index))))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.03,
            "Low": close * 0.97,
            "Close": close,
            "Adj Close": close,
            "Volume": rng.integers(500_000, 3_000_000, len(index)).astype(float),
        },
        index=index,
    )


_STREAM_SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE")


def _run_streaming_backfill(
    monkeypatch, trading_dates, *, batch_size, reread=None, price_cache_out=None
):
    """Backfill five symbols; return stored rows and add_prices batch sizes.

    ``reread(symbol, frame)`` replaces what a second read of a symbol returns.
    """
    monkeypatch.setattr(breadth_backfill_module, "PRICE_BATCH_SIZE", batch_size)
    db = _make_db_session()
    db.add_all(
        StockUniverse(symbol=symbol, is_active=True, status=UNIVERSE_STATUS_ACTIVE)
        for symbol in _STREAM_SYMBOLS
    )
    db.commit()
    frames = {
        symbol: _walk_df(date(2026, 3, 13), seed)
        for seed, symbol in enumerate(_STREAM_SYMBOLS)
    }
    reads: dict[str, int] = {}

    def read(symbols, **_):
        loaded = {}
        for symbol in symbols:
            reads[symbol] = reads.get(symbol, 0) + 1
            frame = frames[symbol]
            if reread is not None and reads[symbol] > 1:
                frame = reread(symbol, frame)
            loaded[symbol] = frame
        return loaded

    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.side_effect = read
    if price_cache_out is not None:
        price_cache_out.append(price_cache)
    service = BreadthCalculatorService(db, price_cache)
    accumulators = []
    make_accumulator = service.engine.accumulator

    def recording_accumulator(**kwargs):
        accumulator = make_accumulator(**kwargs)
        add_prices = accumulator.add_prices
        sizes = []

        def add(batch):
            sizes.append(len(batch))
            add_prices(batch)

        accumulator.add_prices = add
        accumulators.append((kwargs["dates"], sizes))
        return accumulator

    monkeypatch.setattr(service.engine, "accumulator", recording_accumulator)
    result = service.backfill_range(
        trading_dates[0], trading_dates[-1], trading_dates=trading_dates
    )
    rows = {
        row.date: {
            column.name: getattr(row, column.name)
            for column in MarketBreadth.__table__.columns
            if column.name not in {"id", "created_at", "updated_at"}
            and "duration" not in column.name
        }
        for row in db.query(MarketBreadth).all()
    }
    return result, rows, accumulators


def test_backfill_streams_prices_one_batch_at_a_time(monkeypatch):
    trading_dates = [date(2026, 3, 11), date(2026, 3, 12), date(2026, 3, 13)]

    streamed, streamed_rows, accumulators = _run_streaming_backfill(
        monkeypatch, trading_dates, batch_size=2
    )
    whole, whole_rows, _ = _run_streaming_backfill(
        monkeypatch, trading_dates, batch_size=500
    )

    assert streamed == whole
    assert streamed["processed"] == 3
    assert streamed_rows == whole_rows
    [(dates, sizes)] = accumulators
    assert dates == tuple(trading_dates)
    assert sizes == [2, 2, 1]


def test_rejected_leading_date_replays_from_cache_to_match_a_direct_request(
    monkeypatch,
):
    # The Saturday has no cached session, so it is not processed, but it
    # starts the warm-up window before sessions 3/9-3/11. Persisted rows must
    # not depend on it: the processed window is replayed from the cache only.
    saturday = date(2026, 3, 7)
    processed = [date(2026, 3, 12), date(2026, 3, 13)]
    caches = []

    result, rows, accumulators = _run_streaming_backfill(
        monkeypatch, [saturday, *processed], batch_size=2, price_cache_out=caches
    )
    _, direct_rows, _ = _run_streaming_backfill(
        monkeypatch, processed, batch_size=2
    )

    assert result["error_dates"] == [saturday.isoformat()]
    assert [dates for dates, _ in accumulators] == [
        (saturday, *processed),
        tuple(processed),
    ]
    [price_cache] = caches
    price_cache.get_historical_data.assert_not_called()
    replay_reads = price_cache.get_many_cached_only_fresh.call_args_list[3:]
    assert replay_reads and all(
        call.kwargs.get("minimum_rows") == 1 for call in replay_reads
    )
    assert rows == direct_rows
    assert set(rows) == set(processed)


def test_rejected_leading_date_without_earlier_sessions_needs_no_replay(
    monkeypatch,
):
    # Sunday 3/8 is followed directly by the first processed session, so the
    # warm-up window is already the processed one: prices load exactly once.
    sunday = date(2026, 3, 8)
    processed = [date(2026, 3, 9), date(2026, 3, 10)]

    _, rows, accumulators = _run_streaming_backfill(
        monkeypatch, [sunday, *processed], batch_size=2
    )
    _, direct_rows, _ = _run_streaming_backfill(
        monkeypatch, processed, batch_size=2
    )

    assert [dates for dates, _ in accumulators] == [(sunday, *processed)]
    assert rows == direct_rows


def test_failed_replay_persists_nothing_and_leaves_dates_for_gap_fill(
    monkeypatch, caplog
):
    saturday = date(2026, 3, 7)
    processed = [date(2026, 3, 12), date(2026, 3, 13)]

    def changed(symbol, frame):
        if symbol != "CCC":
            return frame
        frame = frame.copy()
        frame.iloc[-1, frame.columns.get_loc("Close")] *= 1.5
        return frame

    with caplog.at_level("WARNING"):
        result, rows, accumulators = _run_streaming_backfill(
            monkeypatch, [saturday, *processed], batch_size=2, reread=changed
        )

    # The first-pass values depend on the rejected Saturday and CCC could not
    # be re-read identically, so no row is written and every date is left as
    # an error for the next gap-fill to retry.
    assert len(accumulators) == 2
    assert "differs from the first pass" in caplog.text
    assert rows == {}
    assert result["processed"] == 0
    assert result["error_dates"] == [
        value.isoformat() for value in (saturday, *processed)
    ]
    assert result["warmup_replay_failed"] is True


def test_contributor_backfill_refuses_dates_without_a_universe(monkeypatch):
    db = _make_db_session()
    empty_date, good_date = date(2026, 3, 12), date(2026, 3, 13)

    def snapshots(_db, _market, dates):
        return {
            value: BreadthUniverseSnapshot(
                calculation_date=value,
                members=(
                    () if value == empty_date else (BreadthUniverseMember("AAA", "USD"),)
                ),
                broad_signature="sig",
            )
            for value in dates
        }

    monkeypatch.setattr(
        breadth_backfill_module, "build_breadth_universe_snapshots", snapshots
    )
    price_cache = MagicMock()
    calculator = BreadthCalculatorService(db, price_cache)

    with pytest.raises(BreadthContributorBackfillIncomplete, match="2026-03-12"):
        BreadthBackfillExecutor(calculator).execute(
            BreadthBackfillPlan(dates=(empty_date, good_date)),
            policy=DerivedDataExecutionPolicy(
                mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
                target_kind=DerivedDataTargetKind.HISTORICAL,
            ),
            require_complete_cache_coverage=True,
            contributor_only=True,
        )

    price_cache.get_many_cached_only_fresh.assert_not_called()
    assert db.query(MarketBreadthContributorSnapshot).count() == 0


def test_backfill_converts_each_history_session_a_bounded_number_of_times(
    monkeypatch,
):
    rows, symbols = 300, ("AAA", "BBB", "CCC")
    db = _make_db_session()
    db.add_all(
        StockUniverse(symbol=symbol, is_active=True, status=UNIVERSE_STATUS_ACTIVE)
        for symbol in symbols
    )
    db.commit()
    frames = {
        symbol: _walk_df(date(2026, 3, 13), seed, periods=rows)
        for seed, symbol in enumerate(symbols)
    }
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.side_effect = lambda batch, **_: {
        symbol: frames[symbol] for symbol in batch
    }
    trading_dates = [value.date() for value in frames["AAA"].index[-60:]]
    real_timestamp = pd.Timestamp
    conversions = 0

    class CountingTimestamp(real_timestamp):
        def __new__(cls, *args, **kwargs):
            nonlocal conversions
            conversions += 1
            return real_timestamp(*args, **kwargs)

    monkeypatch.setattr(pd, "Timestamp", CountingTimestamp)
    result = BreadthCalculatorService(db, price_cache).backfill_range(
        trading_dates[0], trading_dates[-1], trading_dates=trading_dates
    )

    assert result["processed"] == len(trading_dates)
    # Linear in sessions plus dates per symbol; one scan of the history per
    # requested date would be len(symbols) * rows * len(trading_dates).
    assert conversions <= 2 * len(symbols) * (rows + len(trading_dates))


def _mover_df(end_date: date, periods: int = 80) -> pd.DataFrame:
    """Alternating +5% / -4.8% sessions on rising volume: a 4% mover every day."""
    index = pd.bdate_range(end=end_date, periods=periods)
    close = [100.0 * (1.05 if position % 2 else 1.0) for position in range(periods)]
    return pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Adj Close": close,
            "Volume": [1_000_000.0 + 1_000.0 * position for position in range(periods)],
        },
        index=index,
    )


@pytest.fixture
def contributor_writes(monkeypatch):
    """Count contributor INSERT statements and the metadata dates loaded."""
    from sqlalchemy import event
    from sqlalchemy.engine import Engine

    from app.services.breadth.contributor_metadata import (
        BreadthContributorMetadataLoader,
    )

    writes = SimpleNamespace(statements=0, metadata_dates=[])
    real_historical = BreadthContributorMetadataLoader.historical

    def historical(db, market, symbols_by_date):
        writes.metadata_dates.append(tuple(sorted(symbols_by_date)))
        return real_historical(db, market, symbols_by_date)

    def record(_conn, _cursor, statement, *_):
        if statement.startswith("INSERT INTO market_breadth_contributors "):
            writes.statements += 1

    monkeypatch.setattr(
        BreadthContributorMetadataLoader, "historical", staticmethod(historical)
    )
    event.listen(Engine, "before_cursor_execute", record)
    yield writes
    event.remove(Engine, "before_cursor_execute", record)


def _mover_backfill_db(existing_snapshot_dates=(), *, enforce_foreign_keys=False):
    db = _make_db_session(enforce_foreign_keys=enforce_foreign_keys)
    db.add_all(
        StockUniverse(symbol=symbol, is_active=True, status=UNIVERSE_STATUS_ACTIVE)
        for symbol in _MOVERS
    )
    if existing_snapshot_dates:
        db.execute(
            MarketBreadthContributorSnapshot.__table__.insert(),
            [
                {
                    "market": "US",
                    "date": value,
                    "calculation_revision": 3,
                    "schema_id": "breadth-contributors-v1",
                }
                for value in existing_snapshot_dates
            ],
        )
    db.commit()
    return db


def _expected_mover_signature(frame: pd.DataFrame, calculation_date: date) -> str:
    closes = frame["Adj Close"]
    position = frame.index.get_loc(pd.Timestamp(calculation_date))
    change = (closes.iloc[position] / closes.iloc[position - 1] - 1.0) * 100.0
    signal = "up_4pct" if change > 0 else "down_4pct"
    return contributor_calculation_signature(
        SimpleNamespace(symbol=symbol, daily_change_pct=change, signals={signal: change})
        for symbol in _MOVERS
    )


_MOVERS = ("AAA", "BBB")
_MOVER_END = date(2026, 3, 13)
_MOVER_SESSIONS = tuple(value.date() for value in pd.bdate_range(end=_MOVER_END, periods=25))
_LATER_SESSIONS = tuple(
    value.date() for value in pd.bdate_range(start=date(2026, 3, 16), periods=10)
)
_EARLIER_SESSIONS = tuple(
    value.date() for value in pd.bdate_range(end=date(2026, 2, 6), periods=20)
)


@pytest.mark.parametrize(
    ("trading_dates", "existing", "written"),
    [
        (_MOVER_SESSIONS, (), _MOVER_SESSIONS[-20:]),
        (_MOVER_SESSIONS, _LATER_SESSIONS, _MOVER_SESSIONS[-10:]),
        (_MOVER_SESSIONS[-5:], (), _MOVER_SESSIONS[-5:]),
        (_MOVER_SESSIONS[-3:], _EARLIER_SESSIONS, _MOVER_SESSIONS[-3:]),
    ],
    ids=["empty", "newer-stored", "fewer-than-retention", "incremental"],
)
def test_backfill_writes_contributors_only_for_retained_sessions(
    contributor_writes, trading_dates, existing, written
):
    db = _mover_backfill_db(existing)
    frame = _mover_df(_MOVER_END)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(_MOVERS, frame)

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        trading_dates[0], trading_dates[-1], trading_dates=list(trading_dates)
    )

    retained = sorted({*existing, *trading_dates})[-20:]
    assert result["processed"] == len(trading_dates)
    assert contributor_writes.metadata_dates == [tuple(written)]
    assert contributor_writes.statements == len(written)
    assert db.query(MarketBreadthContributor).count() == len(_MOVERS) * len(written)
    assert [
        row.date
        for row in db.query(MarketBreadthContributorSnapshot).order_by(
            MarketBreadthContributorSnapshot.date
        )
    ] == retained
    assert {
        row.date: row.contributor_calculation_signature
        for row in db.query(MarketBreadth).all()
    } == {value: _expected_mover_signature(frame, value) for value in trading_dates}


def test_contributor_only_backfill_writes_only_retained_sessions(
    monkeypatch, contributor_writes
):
    db = _mover_backfill_db(enforce_foreign_keys=True)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )
    calculator = BreadthCalculatorService(db, price_cache)
    calculator.backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[-1], trading_dates=list(_MOVER_SESSIONS)
    )
    for snapshot in db.query(MarketBreadthContributorSnapshot).all():
        db.delete(snapshot)
    db.commit()
    contributor_writes.metadata_dates.clear()
    contributor_writes.statements = 0

    result = (
        BreadthBackfillExecutor(calculator)
        .execute(
            BreadthBackfillPlan(dates=_MOVER_SESSIONS),
            policy=DerivedDataExecutionPolicy(
                mode=DerivedDataExecutionMode.STRICT_CACHE_ONLY,
                target_kind=DerivedDataTargetKind.HISTORICAL,
            ),
            require_complete_cache_coverage=True,
            contributor_only=True,
        )
        .to_legacy_dict()
    )

    assert result["processed"] == len(_MOVER_SESSIONS)
    assert contributor_writes.metadata_dates == [_MOVER_SESSIONS[-20:]]
    assert contributor_writes.statements == 20
    assert db.query(MarketBreadthContributor).count() == len(_MOVERS) * 20
    assert [
        row.date
        for row in db.query(MarketBreadthContributorSnapshot).order_by(
            MarketBreadthContributorSnapshot.date
        )
    ] == list(_MOVER_SESSIONS[-20:])


def test_dates_outside_retention_keep_no_stale_snapshot_before_pruning(monkeypatch):
    from app.services.breadth.persistence import BreadthPersistence

    db = _mover_backfill_db(_MOVER_SESSIONS)
    monkeypatch.setattr(BreadthPersistence, "_prune_market", lambda self, market: None)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )

    BreadthCalculatorService(db, price_cache).backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[-1], trading_dates=list(_MOVER_SESSIONS)
    )

    signatures = {
        row.date: row.contributor_calculation_signature
        for row in db.query(MarketBreadth).all()
    }
    snapshots = db.query(MarketBreadthContributorSnapshot).all()
    assert sorted(snapshot.date for snapshot in snapshots) == list(_MOVER_SESSIONS[-20:])
    for snapshot in snapshots:
        assert contributor_calculation_signature(
            SimpleNamespace(
                symbol=row.symbol,
                daily_change_pct=row.daily_change_pct,
                signals=row.signals_json,
            )
            for row in snapshot.contributors
        ) == signatures[snapshot.date]


def test_aggregate_backfill_persists_when_retention_query_fails(monkeypatch):
    from app.services.breadth.persistence import BreadthPersistence

    db = _mover_backfill_db(_MOVER_SESSIONS[:3])
    monkeypatch.setattr(
        BreadthPersistence,
        "retained_contributor_dates",
        MagicMock(side_effect=RuntimeError("retention query failed")),
    )
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[2], trading_dates=list(_MOVER_SESSIONS[:3])
    )

    assert result["processed"] == 3
    assert db.query(MarketBreadth).count() == 3
    assert db.query(MarketBreadthContributorSnapshot).count() == 0


def test_backfill_refreshes_metadata_when_retention_window_expands_before_write(monkeypatch):
    from app.services.breadth.persistence import BreadthPersistence

    db = _mover_backfill_db(_MOVER_SESSIONS[:3])
    real_retained = BreadthPersistence.retained_contributor_dates
    call_count = {"n": 0}

    def _expanding_retention(self, market, candidate_dates):
        call_count["n"] += 1
        # First lookup excludes _MOVER_SESSIONS[0]; write-time lookup expands to include all 3.
        if call_count["n"] == 1:
            return frozenset(_MOVER_SESSIONS[1:3])
        return real_retained(self, market, candidate_dates)

    monkeypatch.setattr(BreadthPersistence, "retained_contributor_dates", _expanding_retention)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[2], trading_dates=list(_MOVER_SESSIONS[:3])
    )

    assert result["processed"] == 3
    snapshots = db.query(MarketBreadthContributorSnapshot).order_by(MarketBreadthContributorSnapshot.date).all()
    assert [snap.date for snap in snapshots] == list(_MOVER_SESSIONS[:3])
    assert all(len(snap.contributors) == len(_MOVERS) for snap in snapshots)


def test_aggregate_backfill_falls_back_when_write_time_retention_lookup_fails(monkeypatch):
    from app.services.breadth.persistence import BreadthPersistence

    db = _mover_backfill_db(_MOVER_SESSIONS[:3])
    real_retained = BreadthPersistence.retained_contributor_dates
    call_count = {"n": 0}

    def _fail_second_lookup(self, market, candidate_dates):
        call_count["n"] += 1
        if call_count["n"] >= 2:
            raise RuntimeError("second retention lookup failed")
        return real_retained(self, market, candidate_dates)

    monkeypatch.setattr(BreadthPersistence, "retained_contributor_dates", _fail_second_lookup)
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[2], trading_dates=list(_MOVER_SESSIONS[:3])
    )

    assert result["processed"] == 3
    assert db.query(MarketBreadth).count() == 3
    assert db.query(MarketBreadthContributorSnapshot).count() == 0


def test_evaluate_symbol_at_handles_empty_dataframe_without_key_error():
    from app.services.breadth.formulas import evaluate_symbol_at
    from app.services.breadth.types import (
        BreadthFormulaPolicy,
        BreadthMarketPolicy,
        SymbolBreadthSignals,
        SymbolMetricEligibility,
    )

    evaluation = evaluate_symbol_at(
        pd.DataFrame(),
        date(2026, 3, 13),
        BreadthFormulaPolicy(),
        BreadthMarketPolicy(
            market="US",
            currency="USD",
            min_adtv_local=1.0,
            min_daily_volume=100,
            min_month_reference_price_local=1.0,
        ),
    )
    assert evaluation.signals == SymbolBreadthSignals(eligibility=SymbolMetricEligibility())
    assert evaluation.daily_change_pct is None
    assert dict(evaluation.qualifying_values) == {}


def test_regular_backfill_persists_aggregates_after_repeated_retention_expansion(monkeypatch):
    from app.services.breadth.persistence import (
        BreadthPersistence,
        BreadthRetentionWindowExpanded,
    )

    db = _mover_backfill_db(_MOVER_SESSIONS[:3])
    real_replace = BreadthPersistence._replace_retained_snapshots_without_commit

    def _always_expand(self, snapshots, *, allowed_dates=None):
        if allowed_dates is not None:
            raise BreadthRetentionWindowExpanded(frozenset({_MOVER_SESSIONS[0]}))
        return real_replace(self, snapshots, allowed_dates=allowed_dates)

    monkeypatch.setattr(
        BreadthPersistence,
        "_replace_retained_snapshots_without_commit",
        _always_expand,
    )
    price_cache = MagicMock()
    price_cache.get_many_cached_only_fresh.return_value = dict.fromkeys(
        _MOVERS, _mover_df(_MOVER_END)
    )

    result = BreadthCalculatorService(db, price_cache).backfill_range(
        _MOVER_SESSIONS[0], _MOVER_SESSIONS[2], trading_dates=list(_MOVER_SESSIONS[:3])
    )

    assert result["processed"] == 3
    assert db.query(MarketBreadth).count() == 3
    assert db.query(MarketBreadthContributorSnapshot).count() == 0

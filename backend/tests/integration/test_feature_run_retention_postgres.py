"""Feature run retention against PostgreSQL: ``json``/``jsonb`` paths, the
window ranking, the row-value keyset and the cascades the unit tests stub
with SQLite, and what the readers see of compacted rows."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import null, select, update

from app.database import engine
from app.infra.db.models.feature_store import (
    FeatureRun,
    FeatureRunPointer,
    FeatureRunUniverseSymbol,
    StockFeatureDaily,
    derived_details_columns,
    table_details,
)
from app.models.scan_result import Scan
from app.services.feature_run_retention import (
    backfill_compact_table_details,
    compact_historical_feature_details,
    dedupe_setup_details,
    prune_feature_runs,
)
from app.services.group_matrix_repository import GroupMatrixRepository
from app.services.validation_service import ScanPickValidationSource

pytestmark = pytest.mark.skipif(
    engine.dialect.name != "postgresql", reason="exercises PostgreSQL JSON and cascades"
)

PAYLOAD = {"explain": {"summary": "x" * 200}, "candidates": [{"pattern": "vcp"}]}


def _details() -> dict:
    return {
        "rs_rating": 90,
        "setup_engine": {"setup_score": 7.0, **PAYLOAD},
        "details": {
            "screeners": {
                "setup_engine": {"details": {"setup_engine": {"setup_score": 7.0, **PAYLOAD}}},
                "minervini": {"details": {"full_analysis": {"vcp": {"num_bases": 2}}}},
            }
        },
    }


def _run(db_session, run_id: int, status: str, *, key: str, as_of: date, rows=None) -> None:
    db_session.add(
        FeatureRun(
            id=run_id,
            as_of_date=as_of,
            run_type="daily_snapshot",
            status=status,
            created_at=datetime.now(timezone.utc) - timedelta(days=30),
            config_json={"publish_pointer_key": key},
        )
    )
    db_session.flush()
    for symbol, details in (rows or {"AAA": _details(), "BBB": _details()}).items():
        db_session.add(FeatureRunUniverseSymbol(run_id=run_id, symbol=symbol))
        db_session.add(
            StockFeatureDaily(run_id=run_id, symbol=symbol, as_of_date=as_of, details_json=details)
        )
    db_session.flush()


def test_prune_deletes_unreferenced_runs_with_their_rows(db_session):
    us, hk = "latest_published_market:US", "latest_published_market:HK"
    _run(db_session, 1, "failed", key=us, as_of=date(2026, 1, 1))
    for run_id, day in ((2, 2), (3, 3), (4, 4)):
        _run(db_session, run_id, "published", key=us, as_of=date(2026, 1, day))
    _run(db_session, 5, "published", key=hk, as_of=date(2026, 1, 1))
    db_session.add(FeatureRunPointer(key="rollback", run_id=2))
    db_session.commit()

    report = prune_feature_runs(db_session, keep_published_per_universe=1, dry_run=False)
    db_session.commit()

    assert (report.failed_run_ids, report.published_run_ids) == ((1,), (3,))
    assert report.feature_rows == 4
    assert set(db_session.scalars(select(FeatureRun.id))) == {2, 4, 5}
    assert set(db_session.scalars(select(StockFeatureDaily.run_id))) == {2, 4, 5}
    assert set(db_session.scalars(select(FeatureRunUniverseSymbol.run_id))) == {2, 4, 5}


def test_backfill_strips_the_stored_setup_payload_in_batches(db_session):
    _run(db_session, 1, "published", key="latest_published_market:US", as_of=date(2026, 1, 1))
    db_session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "AAA")
        .values({column: null() for column in derived_details_columns(None)})
    )
    # BBB: the copy table_details() wrote before it dropped ``details``.
    db_session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "BBB")
        .values(
            table_details_json={
                "rs_rating": 90,
                "setup_engine": {"setup_score": 7.0},
                "details": {"screeners": {"setup_engine": {"details": {"setup_engine": {}}}}},
            }
        )
    )
    db_session.commit()

    assert backfill_compact_table_details(db_session) == 2
    assert backfill_compact_table_details(db_session, batch_size=1, dry_run=False) == 2
    assert backfill_compact_table_details(db_session) == 0

    expected = derived_details_columns(_details())
    assert expected["table_details_json"] == {
        "rs_rating": 90,
        "setup_engine": {"setup_score": 7.0},
        "vcp_num_bases": 2,
    }
    for row in db_session.scalars(select(StockFeatureDaily)):
        assert {column: getattr(row, column) for column in expected} == expected


def test_dedupe_drops_the_screener_setup_copy_in_batches(db_session):
    _run(db_session, 1, "published", key="latest_published_market:US", as_of=date(2026, 1, 1))
    # BBB: no promoted copy; the screener's is promoted.
    db_session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "BBB")
        .values(details_json={**_details(), "setup_engine": None})
    )
    db_session.commit()

    assert dedupe_setup_details(db_session) == 2
    assert dedupe_setup_details(db_session, batch_size=1, dry_run=False) == 2
    assert dedupe_setup_details(db_session) == 0

    expected = _details()
    del expected["details"]["screeners"]["setup_engine"]["details"]["setup_engine"]
    for row in db_session.scalars(select(StockFeatureDaily)):
        assert row.details_json == expected
        assert row.table_details_json == derived_details_columns(expected)["table_details_json"]


def test_compaction_cuts_only_cold_runs_down_to_their_table_details(db_session):
    us = "latest_published_market:US"
    today = datetime.now(timezone.utc).date()
    old = today - timedelta(days=60)
    for run_id, status, as_of in (
        (1, "published", old),
        (2, "published", old + timedelta(days=1)),
        (3, "published", old + timedelta(days=2)),
        (4, "failed", old + timedelta(days=3)),
        (5, "published", today - timedelta(days=14)),
        (6, "published", today),
    ):
        _run(db_session, run_id, status, key=us, as_of=as_of)
    _run(db_session, 7, "published", key="latest_published_market:HK", as_of=old)
    db_session.add(FeatureRunPointer(key="rollback", run_id=2))
    db_session.add(Scan(scan_id="scan-3", feature_run_id=3, status="completed"))
    db_session.commit()

    assert compact_historical_feature_details(db_session) == 2
    assert compact_historical_feature_details(db_session, batch_size=1, dry_run=False) == 2
    assert compact_historical_feature_details(db_session) == 0

    compact = table_details(_details())
    assert compact == {"rs_rating": 90, "setup_engine": {"setup_score": 7.0}, "vcp_num_bases": 2}
    expected = derived_details_columns(_details())
    db_session.expire_all()
    for row in db_session.scalars(select(StockFeatureDaily)):
        assert row.details_json == (compact if row.run_id == 1 else _details())
        assert {column: getattr(row, column) for column in expected} == expected


SCAN_PICK_KEYS = ("rating", "stage", "ibd_industry_group", "action_state", "setup_pattern")
MATRIX_KEYS = ("sector", "price_change_1d", "price_change_1w", "price_change_1m", "rs_rating")


def _reads(db_session) -> tuple[dict, dict]:
    events, _ = ScanPickValidationSource().collect(
        db_session, cutoff_date=date(2025, 1, 1), market="US"
    )
    picks = {
        (event.attributes["run_id"], event.symbol): {
            key: event.attributes[key] for key in SCAN_PICK_KEYS
        }
        for event in events
    }
    matrix = {
        row["symbol"]: {key: row[key] for key in MATRIX_KEYS}
        for row in GroupMatrixRepository().load_rows(db_session, run_id=1, market="US")
    }
    return picks, matrix


def _typed(values: dict) -> dict:
    return {
        symbol: {key: (value, type(value)) for key, value in row.items()}
        for symbol, row in values.items()
    }


def test_readers_see_the_same_values_on_legacy_and_compacted_rows(db_session):
    read = {
        "rating": "Buy",
        "stage": 2,
        "ibd_industry_group": "Semis",
        "action_state": "extended",
        "minervini_score": 80.0,
        "canslim_score": 70.0,
        "gics_sector": "Tech",
        "price_change_1d": 2,
        "perf_week": -1.25,
        "perf_month": None,
        "rs_rating": 81,
    }
    full = {**_details(), **read}
    full["setup_engine"] = {**full["setup_engine"], "pattern_primary": "vcp"}
    odd = {**full, "rs_rating": "81", "price_change_1d": 1.0, "perf_month": True, "gics_sector": ""}
    rows = {"AAA": full, "BBB": full, "CCC": odd, "DDD": [1, 2]}
    us = "latest_published_market:US"
    _run(db_session, 1, "published", key=us, as_of=date(2026, 1, 1), rows=rows)
    _run(db_session, 2, "published", key=us, as_of=date(2026, 1, 2), rows=rows)
    # BBB: written before 20261011_0064, with no table copy.
    db_session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "BBB")
        .values(table_details_json=null())
    )
    db_session.commit()

    pick = {
        "rating": "Buy",
        "stage": 2,
        "ibd_industry_group": "Semis",
        "action_state": "extended",
        "setup_pattern": "vcp",
    }
    cell = {
        "sector": "Tech",
        "price_change_1d": 2,
        "price_change_1w": -1.25,
        "price_change_1m": None,
        "rs_rating": 81,
    }
    expected_picks = {
        (run_id, symbol): pick for run_id in (1, 2) for symbol in ("AAA", "BBB", "CCC")
    }
    expected_matrix = _typed(
        {
            "AAA": cell,
            "BBB": cell,
            "CCC": {
                **cell,
                "sector": None,
                "price_change_1d": 1.0,
                "price_change_1m": True,
                "rs_rating": "81",
            },
            "DDD": dict.fromkeys(MATRIX_KEYS),
        }
    )

    picks, matrix = _reads(db_session)
    assert (picks, _typed(matrix)) == (expected_picks, expected_matrix)

    assert compact_historical_feature_details(db_session, dry_run=False) == 3

    picks, matrix = _reads(db_session)
    assert (picks, _typed(matrix)) == (expected_picks, expected_matrix)

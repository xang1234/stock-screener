"""Feature run retention against PostgreSQL: ``json``/``jsonb`` paths, the
window ranking, the row-value keyset and the cascades the unit tests stub
with SQLite."""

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
)
from app.services.feature_run_retention import (
    backfill_compact_table_details,
    dedupe_setup_details,
    prune_feature_runs,
)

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


def _run(db_session, run_id: int, status: str, *, key: str, as_of_day: int) -> None:
    db_session.add(
        FeatureRun(
            id=run_id,
            as_of_date=date(2026, 1, as_of_day),
            run_type="daily_snapshot",
            status=status,
            created_at=datetime.now(timezone.utc) - timedelta(days=30),
            config_json={"publish_pointer_key": key},
        )
    )
    db_session.flush()
    for symbol in ("AAA", "BBB"):
        db_session.add(FeatureRunUniverseSymbol(run_id=run_id, symbol=symbol))
        db_session.add(
            StockFeatureDaily(
                run_id=run_id,
                symbol=symbol,
                as_of_date=date(2026, 1, as_of_day),
                details_json=_details(),
            )
        )
    db_session.flush()


def test_prune_deletes_unreferenced_runs_with_their_rows(db_session):
    us, hk = "latest_published_market:US", "latest_published_market:HK"
    _run(db_session, 1, "failed", key=us, as_of_day=1)
    for run_id, day in ((2, 2), (3, 3), (4, 4)):
        _run(db_session, run_id, "published", key=us, as_of_day=day)
    _run(db_session, 5, "published", key=hk, as_of_day=1)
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
    _run(db_session, 1, "published", key="latest_published_market:US", as_of_day=1)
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
    _run(db_session, 1, "published", key="latest_published_market:US", as_of_day=1)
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

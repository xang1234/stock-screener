"""Feature run retention and table-details compaction (scripts/prune_feature_runs.py)."""

from __future__ import annotations

import copy
import importlib.util
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, func, null, select, update
from sqlalchemy.orm import sessionmaker

import app.infra.db.models.options_analytics  # noqa: F401  (registers the table)
from app.database import Base
from app.infra.db.models.feature_store import (
    FeatureRun,
    FeatureRunPointer,
    FeatureRunUniverseSymbol,
    StockFeatureDaily,
    derived_details_columns,
    table_details,
)
from app.infra.db.models.options_analytics import OptionsAnalyticsRun
from app.models.scan_result import Scan
from app.services.feature_run_retention import (
    FeatureRunPruneReport,
    backfill_compact_table_details,
    compact_historical_feature_details,
    dedupe_setup_details,
    prune_feature_runs,
)

NOW = datetime.now(timezone.utc)
US = "latest_published_market:US"
HK = "latest_published_market:HK"
PAYLOAD = {"explain": {"summary": "evidence"}, "candidates": [{"pattern": "vcp"}]}


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _foreign_keys(dbapi_conn, _record):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine)
    engine.dispose()


@pytest.fixture
def session(session_factory):
    with session_factory() as sess:
        yield sess


def _run(session, run_id, status, *, key=US, as_of=None, age_days=30, config=None, details=None):
    session.add(
        FeatureRun(
            id=run_id,
            as_of_date=as_of or date(2026, 1, 1) + timedelta(days=run_id),
            run_type="daily_snapshot",
            status=status,
            created_at=NOW - timedelta(days=age_days),
            config_json=config if config is not None else {"publish_pointer_key": key},
        )
    )
    session.flush()
    for symbol in ("AAPL", "MSFT"):
        session.add(FeatureRunUniverseSymbol(run_id=run_id, symbol=symbol))
        session.add(
            StockFeatureDaily(
                run_id=run_id,
                symbol=symbol,
                as_of_date=date(2026, 1, 1),
                details_json={"rs_rating": 90} if details is None else details,
            )
        )
    session.flush()


def _run_ids(session) -> set[int]:
    return set(session.scalars(select(FeatureRun.id)))


def _child_run_ids(session) -> set[int]:
    return set(session.scalars(select(StockFeatureDaily.run_id))) | set(
        session.scalars(select(FeatureRunUniverseSymbol.run_id))
    )


def _reference(session, kind: str, run_id: int) -> None:
    if kind == "pointer":
        session.add(FeatureRunPointer(key=f"pinned:{run_id}", run_id=run_id))
    elif kind == "scan":
        session.add(Scan(scan_id=f"scan-{run_id}", feature_run_id=run_id, status="completed"))
    else:
        session.add(
            OptionsAnalyticsRun(
                market="US",
                origin="daily",
                source_feature_run_id=run_id,
                calculation_version="v1",
                schema_version="v1",
                provider="test",
                input_signature=f"sig-{run_id}",
                attempt_number=1,
                status="published",
                as_of_date=date(2026, 1, 1),
                expected_count=0,
                current_count=0,
                continuity_count=0,
                completed_count=0,
                core_valid_current_count=0,
                failed_count=0,
                retried_count=0,
                coverage=0.0,
            )
        )
    session.flush()


# ── prune_feature_runs ──────────────────────────────────────────────────


def test_dry_run_reports_what_apply_would_delete_and_deletes_nothing(session):
    _run(session, 1, "failed", age_days=30)
    _run(session, 2, "published")
    _run(session, 3, "published")
    session.commit()

    report = prune_feature_runs(session, keep_published_per_universe=1)

    assert report == FeatureRunPruneReport(
        dry_run=True, failed_run_ids=(1,), published_run_ids=(2,), feature_rows=4
    )
    assert _run_ids(session) == {1, 2, 3}


def test_apply_deletes_the_runs_with_their_rows_and_converges(session):
    _run(session, 1, "failed", age_days=30)
    _run(session, 2, "published")
    _run(session, 3, "published")
    session.commit()

    report = prune_feature_runs(session, keep_published_per_universe=1, dry_run=False)
    session.commit()

    assert (report.failed_run_ids, report.published_run_ids) == ((1,), (2,))
    assert _run_ids(session) == {3}
    assert _child_run_ids(session) == {3}
    again = prune_feature_runs(session, keep_published_per_universe=1, dry_run=False)
    assert again == FeatureRunPruneReport(
        dry_run=False, failed_run_ids=(), published_run_ids=(), feature_rows=0
    )


@pytest.mark.parametrize("kind", ["pointer", "scan", "options"])
def test_a_referenced_run_is_never_deleted(session, kind):
    _run(session, 1, "failed", age_days=30)
    _run(session, 2, "published")
    _run(session, 3, "published")
    _reference(session, kind, 1)
    _reference(session, kind, 2)
    session.commit()

    report = prune_feature_runs(
        session, keep_published_per_universe=0, keep_failed_days=0, dry_run=False
    )
    session.commit()

    assert report.published_run_ids == (3,)
    assert _run_ids(session) == {1, 2}
    assert _child_run_ids(session) == {1, 2}


def test_keeps_the_newest_published_runs_of_each_universe(session):
    # Run 5 was published last but for the oldest session: a backfill.
    for run_id, as_of in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 1)):
        _run(session, run_id, "published", as_of=date(2026, 1, as_of))
    _run(session, 6, "published", key=HK)
    _run(session, 7, "published", key=None, config={"market": "HK"})
    _run(session, 8, "published", key=None, config={"universe": {"market": "HK"}})
    session.commit()

    report = prune_feature_runs(session, keep_published_per_universe=2)

    # US keeps its two newest sessions; the HK pointer lane and the older
    # HK runs written before configs recorded their pointer key keep theirs.
    assert report.published_run_ids == (1, 2, 5)


def test_failed_runs_stay_for_the_window(session):
    _run(session, 1, "failed", age_days=3)
    _run(session, 2, "failed", age_days=8)
    session.commit()

    assert prune_feature_runs(session, keep_failed_days=7).failed_run_ids == (2,)
    assert prune_feature_runs(session, keep_failed_days=0).failed_run_ids == (1, 2)


def test_unpublished_runs_and_none_keep_every_published_run(session):
    _run(session, 1, "published")
    _run(session, 2, "published")
    _run(session, 3, "running", age_days=30)
    _run(session, 4, "completed", age_days=30)
    _run(session, 5, "quarantined", age_days=30)
    session.commit()

    report = prune_feature_runs(
        session, keep_published_per_universe=None, keep_failed_days=0
    )

    assert (report.failed_run_ids, report.published_run_ids) == ((), ())


@pytest.mark.parametrize(
    "kwargs", [{"keep_published_per_universe": -1}, {"keep_failed_days": -1}]
)
def test_negative_windows_are_refused(session, kwargs):
    with pytest.raises(ValueError, match=">= 0"):
        prune_feature_runs(session, **kwargs)


# ── backfill_compact_table_details ───────────────────────────────────────


def _nested_details() -> dict:
    return {
        "rs_rating": 90,
        "setup_engine": {"setup_score": 7.0, **PAYLOAD},
        "details": {
            "screeners": {
                "setup_engine": {
                    "score": 7.0,
                    "details": {"setup_engine": {"setup_score": 7.0, **PAYLOAD}},
                }
            }
        },
    }


def _stored(session) -> dict[str, dict]:
    rows = session.execute(
        select(StockFeatureDaily).order_by(StockFeatureDaily.symbol)
    ).scalars()
    return {
        row.symbol: {column: getattr(row, column) for column in derived_details_columns(None)}
        for row in rows
    }


def test_backfill_rewrites_rows_written_before_the_strip_or_the_typed_columns(
    session_factory, session
):
    details = _nested_details()
    session.add(FeatureRun(id=1, as_of_date=date(2026, 1, 1), run_type="daily_snapshot", status="published"))
    session.flush()
    for symbol in ("AAA", "BBB", "CCC"):
        session.add(
            StockFeatureDaily(
                run_id=1, symbol=symbol, as_of_date=date(2026, 1, 1), details_json=details
            )
        )
    session.flush()
    # AAA: written before 20261013_0066 (no typed columns).
    session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "AAA")
        .values({column: null() for column in derived_details_columns(None)})
    )
    # BBB: written before the screener copy was stripped.
    session.execute(
        update(StockFeatureDaily)
        .where(StockFeatureDaily.symbol == "BBB")
        .values(table_details_json={**details, "setup_engine": {"setup_score": 7.0}})
    )
    session.commit()
    expected = derived_details_columns(details)

    assert backfill_compact_table_details(session) == 2
    assert _stored(session)["AAA"]["hot_fields_stored"] is None

    assert backfill_compact_table_details(session, batch_size=1, dry_run=False) == 2

    with session_factory() as fresh:
        assert _stored(fresh) == {symbol: expected for symbol in ("AAA", "BBB", "CCC")}
        assert backfill_compact_table_details(fresh, dry_run=False) == 0
        assert fresh.scalar(select(func.count()).select_from(StockFeatureDaily)) == 3


def test_backfill_compacts_rows_whose_copy_still_has_the_screener_breakdowns(
    session_factory, session
):
    """Rows written before table_details() dropped ``details``, payload or not."""
    details = _nested_details()
    session.add(FeatureRun(id=1, as_of_date=date(2026, 1, 1), run_type="daily_snapshot", status="published"))
    session.flush()
    session.add(
        StockFeatureDaily(run_id=1, symbol="AAA", as_of_date=date(2026, 1, 1), details_json=details)
    )
    session.flush()
    session.execute(
        update(StockFeatureDaily).values(
            table_details_json={**table_details(details), "details": {"screeners": {}}}
        )
    )
    session.commit()

    assert backfill_compact_table_details(session, dry_run=False) == 1

    with session_factory() as fresh:
        assert _stored(fresh)["AAA"] == derived_details_columns(details)
        assert "details" not in _stored(fresh)["AAA"]["table_details_json"]


def _details_rows(session) -> dict[str, dict]:
    return dict(
        session.execute(
            select(StockFeatureDaily.symbol, StockFeatureDaily.details_json).order_by(
                StockFeatureDaily.symbol
            )
        ).all()
    )


def test_dedupe_keeps_the_setup_payload_once_and_converges(session_factory, session):
    legacy = _nested_details()
    legacy["details"]["screeners"]["setup_engine"]["details"]["reason"] = "kept"
    deduped = copy.deepcopy(legacy)
    del deduped["details"]["screeners"]["setup_engine"]["details"]["setup_engine"]
    session.add(FeatureRun(id=1, as_of_date=date(2026, 1, 1), run_type="daily_snapshot", status="published"))
    session.flush()
    for symbol, details in (
        ("AAA", legacy),
        # Written without the promoted copy: the screener's is promoted.
        ("BBB", {key: value for key, value in legacy.items() if key != "setup_engine"}),
        ("CCC", deduped),
    ):
        session.add(
            StockFeatureDaily(
                run_id=1, symbol=symbol, as_of_date=date(2026, 1, 1), details_json=details
            )
        )
    session.commit()
    original = copy.deepcopy(legacy)
    untouched = session.execute(
        select(StockFeatureDaily.table_details_json).where(StockFeatureDaily.symbol == "CCC")
    ).scalar_one()

    assert dedupe_setup_details(session) == 2
    assert _details_rows(session)["AAA"] == original

    assert dedupe_setup_details(session, batch_size=1, dry_run=False) == 2

    with session_factory() as fresh:
        assert _details_rows(fresh) == {"AAA": deduped, "BBB": deduped, "CCC": deduped}
        assert _stored(fresh)["BBB"] == derived_details_columns(deduped)
        assert _stored(fresh)["CCC"]["table_details_json"] == untouched
        assert dedupe_setup_details(fresh, dry_run=False) == 0


def test_rewrite_statements_compile_for_postgresql(monkeypatch):
    """Both rewrites run on PostgreSQL in production; SQLite hides dialect errors."""
    from sqlalchemy.dialects import postgresql

    from app.services import feature_run_retention

    compiled = []

    class Recorder:
        def execute(self, statement, *_params):
            compiled.append(str(statement.compile(dialect=postgresql.dialect())))
            return SimpleNamespace(all=list)

        def scalar(self, statement):
            compiled.append(str(statement.compile(dialect=postgresql.dialect())))
            return 0

    for rewrite in (
        feature_run_retention.backfill_compact_table_details,
        feature_run_retention.dedupe_setup_details,
    ):
        rewrite(Recorder())
        rewrite(Recorder(), dry_run=False)

    assert len(compiled) == 4
    assert all("->>" not in statement for statement in compiled)
    assert all("FOR UPDATE" in statement for statement in compiled[1::2])
    assert "(stock_feature_daily.table_details_json -> 'details') IS NOT NULL" in compiled[0]
    assert (
        "(((((stock_feature_daily.details_json -> 'details') -> 'screeners') -> 'setup_engine')"
        " -> 'details') -> 'setup_engine') IS NOT NULL"
    ) in compiled[2]


# ── compact_historical_feature_details ───────────────────────────────────


def _full_details() -> dict:
    details = _nested_details()
    details["details"]["screeners"]["minervini"] = {
        "details": {"full_analysis": {"vcp": {"num_bases": 2}}}
    }
    return details


COMPACT = {"rs_rating": 90, "setup_engine": {"setup_score": 7.0}, "vcp_num_bases": 2}


def _details_by_run(session, symbol="AAPL") -> dict[int, object]:
    return dict(
        session.execute(
            select(StockFeatureDaily.run_id, StockFeatureDaily.details_json).where(
                StockFeatureDaily.symbol == symbol
            )
        ).all()
    )


def test_compaction_keeps_full_details_where_they_are_still_read(session_factory, session):
    today = datetime.now(timezone.utc).date()
    old = today - timedelta(days=60)
    full = _full_details()
    statuses = ["published"] * 4 + ["failed", "running", "completed", "quarantined"]
    for run_id, status in enumerate(statuses, start=1):
        _run(session, run_id, status, as_of=old + timedelta(days=run_id), details=full)
    _run(session, 9, "published", as_of=today - timedelta(days=15), details=full)
    _run(session, 10, "published", as_of=today - timedelta(days=14), details=full)
    # The HK lane's newest run, however old.
    _run(session, 11, "published", key=HK, as_of=old, details=full)
    _run(session, 12, "published", as_of=today, details=full)
    _reference(session, "pointer", 2)
    _reference(session, "scan", 3)
    # Options runs read only top-level keys, which compaction keeps.
    _reference(session, "options", 4)
    session.commit()

    assert compact_historical_feature_details(session) == 6
    assert _details_by_run(session)[1] == full

    assert compact_historical_feature_details(session, batch_size=1, dry_run=False) == 6

    with session_factory() as fresh:
        compacted = {1, 4, 9}
        for symbol in ("AAPL", "MSFT"):
            assert _details_by_run(fresh, symbol) == {
                run_id: COMPACT if run_id in compacted else full for run_id in range(1, 13)
            }
        # The derived columns still describe the same row.
        assert {
            column: getattr(row, column)
            for row in fresh.scalars(select(StockFeatureDaily).where(StockFeatureDaily.run_id == 1))
            for column in derived_details_columns(None)
        } == derived_details_columns(full)
        assert compact_historical_feature_details(fresh, dry_run=False) == 0


@pytest.mark.parametrize(
    ("stored", "compacted"),
    [
        (None, None),
        ([1, 2], [1, 2]),
        ("text", "text"),
        ({"details": None}, {}),
        ({"details": "flat", "rs_rating": 1}, {"rs_rating": 1}),
        ({"setup_engine": "vcp"}, {"setup_engine": "vcp"}),
        ({"setup_engine": {"explain": None, "setup_ready": True}}, {"setup_engine": {"setup_ready": True}}),
        (
            {"vcp_num_bases": 3, "details": _full_details()["details"]},
            {"vcp_num_bases": 3, "setup_engine": {"setup_score": 7.0}},
        ),
    ],
)
def test_compaction_converges_on_any_stored_shape(session_factory, session, stored, compacted):
    _run(session, 1, "published")
    _run(session, 2, "published")
    session.execute(
        update(StockFeatureDaily).where(StockFeatureDaily.run_id == 1).values(details_json=stored)
    )
    session.commit()

    compact_historical_feature_details(session, dry_run=False)

    with session_factory() as fresh:
        assert _details_by_run(fresh)[1] == compacted
        assert compact_historical_feature_details(fresh) == 0


def test_compaction_keeps_a_setup_payload_stored_only_in_its_screener(session_factory, session):
    """Rows written before the assembler promoted the payload to ``setup_engine``."""
    legacy = _full_details()
    del legacy["setup_engine"]
    legacy["details"]["screeners"]["setup_engine"]["details"]["setup_engine"]["pattern_primary"] = "vcp"
    _run(session, 1, "published", details=legacy)
    _run(session, 2, "published")
    session.commit()

    assert compact_historical_feature_details(session, dry_run=False) == 2

    with session_factory() as fresh:
        assert _details_by_run(fresh)[1] == {
            **COMPACT,
            "setup_engine": {"setup_score": 7.0, "pattern_primary": "vcp"},
        }


def test_negative_full_details_window_is_refused(session):
    with pytest.raises(ValueError, match=">= 0"):
        compact_historical_feature_details(session, keep_full_days=-1)


# ── scripts/prune_feature_runs.py ────────────────────────────────────────


def _script():
    path = Path(__file__).parents[2] / "scripts" / "prune_feature_runs.py"
    spec = importlib.util.spec_from_file_location("prune_feature_runs_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "argv",
    [
        ["--keep-published", "-1"],
        ["--keep-failed-days", "-3"],
        ["--keep-published", "many"],
        ["--keep-full-days", "-1"],
        ["--keep-full-days", "2.5"],
        ["--vacuum-full"],
        ["--dry-run", "--apply"],
    ],
)
def test_script_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        _script().main(argv)
    assert exc.value.code == 2


def test_script_applies_prunes_backfills_and_vacuums(monkeypatch):
    script = _script()
    calls = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            calls.append("commit")

    class FakeConnection(FakeSession):
        def execute(self, statement):
            calls.append(str(statement))

    def prune(_session, **kwargs):
        calls.append(("prune", kwargs))
        return FeatureRunPruneReport(
            dry_run=False, failed_run_ids=(), published_run_ids=(), feature_rows=0
        )

    def backfill(_session, **kwargs):
        calls.append(("backfill", kwargs))
        return 0

    def dedupe(_session, **kwargs):
        calls.append(("dedupe", kwargs))
        return 0

    def compact(_session, **kwargs):
        calls.append(("compact", kwargs))
        return 0

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(script, "prune_feature_runs", prune)
    monkeypatch.setattr(script, "backfill_compact_table_details", backfill)
    monkeypatch.setattr(script, "dedupe_setup_details", dedupe)
    monkeypatch.setattr(script, "compact_historical_feature_details", compact)
    monkeypatch.setattr(
        script,
        "engine",
        SimpleNamespace(execution_options=lambda **_k: SimpleNamespace(connect=FakeConnection)),
    )

    argv = ["--apply", "--keep-published", "30", "--keep-failed-days", "0"]
    assert (
        script.main(
            [
                *argv,
                "--backfill-table-details",
                "--dedupe-setup-details",
                "--compact-historical-details",
                "--keep-full-days",
                "30",
                "--vacuum-full",
            ]
        )
        == 0
    )

    assert calls == [
        ("prune", {"keep_published_per_universe": 30, "keep_failed_days": 0, "dry_run": False}),
        "commit",
        ("dedupe", {"dry_run": False}),
        ("backfill", {"dry_run": False}),
        ("compact", {"keep_full_days": 30, "dry_run": False}),
        "VACUUM FULL ANALYZE stock_feature_daily",
    ]
    calls.clear()

    assert script.main(["--compact-historical-details"]) == 0
    assert calls[1:] == [("compact", {"keep_full_days": 14, "dry_run": True})]


def test_the_weekly_task_deletes_failed_runs_and_keeps_every_published_run(
    monkeypatch, session_factory, session
):
    from app.tasks import feature_run_retention_tasks

    for run_id in range(1, 17):
        _run(session, run_id, "published")
    _run(session, 17, "failed", age_days=8)
    _run(session, 18, "failed", age_days=1)
    session.commit()
    monkeypatch.setattr(feature_run_retention_tasks, "SessionLocal", session_factory)

    result = feature_run_retention_tasks.prune_failed_feature_runs()

    assert (result["failed_run_ids"], result["published_run_ids"]) == ((17,), ())
    assert _run_ids(session) == set(range(1, 17)) | {18}


def test_the_weekly_task_compacts_cold_published_runs(monkeypatch, session_factory, session):
    from app.tasks import feature_run_retention_tasks

    _run(session, 1, "published", details=_full_details())
    _run(session, 2, "published", details=_full_details())
    session.commit()
    monkeypatch.setattr(feature_run_retention_tasks, "SessionLocal", session_factory)

    result = feature_run_retention_tasks.prune_failed_feature_runs()

    assert result["compacted_rows"] == 2
    # Run 2 is its universe's newest.
    assert _details_by_run(session) == {1: COMPACT, 2: _full_details()}

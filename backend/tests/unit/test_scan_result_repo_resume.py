"""SqlScanResultRepository behavior a resumed bulk scan depends on.

Runs on the shared test database: SQLite by default, PostgreSQL with
``STOCKSCANNER_TEST_ALLOW_POSTGRES=1``.
"""

from __future__ import annotations

import re

import pytest
from sqlalchemy import event

from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.ports import ScanResultRsAudit
from app.infra.db.repositories.scan_result_repo import SqlScanResultRepository
from app.models.scan_result import Scan, ScanResult


@pytest.fixture
def repo(db_session):
    db_session.add_all(
        [Scan(scan_id="s1", status="running"), Scan(scan_id="s2", status="completed")]
    )
    db_session.commit()
    return SqlScanResultRepository(db_session)


def _raw(score: float, *, passes: bool = True, **extra) -> dict:
    return {
        "composite_score": score,
        "rating": "Buy" if passes else "Pass",
        "passes_template": passes,
        "current_price": 10.0,
        **extra,
    }


def _rows(db_session, scan_id: str = "s1") -> list[tuple[str, float]]:
    return sorted(
        db_session.query(ScanResult.symbol, ScanResult.composite_score)
        .filter(ScanResult.scan_id == scan_id)
        .all()
    )


def test_persisting_a_symbol_again_replaces_its_row(db_session, repo):
    repo.persist_orchestrator_results("s1", [("AAPL", _raw(10.0))])
    db_session.commit()
    repo.persist_orchestrator_results("s1", [("AAPL", _raw(30.0))])
    db_session.commit()

    assert _rows(db_session) == [("AAPL", 30.0)]


def test_a_symbol_repeated_within_one_batch_keeps_the_last_result(db_session, repo):
    written = repo.persist_orchestrator_results(
        "s1",
        [("AAPL", _raw(10.0)), ("MSFT", _raw(20.0)), ("aapl", _raw(30.0))],
    )
    db_session.commit()

    assert written == 2
    assert _rows(db_session) == [("AAPL", 30.0), ("MSFT", 20.0)]


def test_the_same_symbol_in_two_scans_keeps_both_rows(db_session, repo):
    repo.persist_orchestrator_results("s1", [("AAPL", _raw(10.0))])
    repo.persist_orchestrator_results("s2", [("AAPL", _raw(20.0))])
    db_session.commit()

    assert _rows(db_session, "s1") == [("AAPL", 10.0)]
    assert _rows(db_session, "s2") == [("AAPL", 20.0)]


def test_resume_checkpoint_reads_persisted_symbols_and_passes(db_session, repo):
    repo.persist_orchestrator_results(
        "s1",
        [
            ("AAPL", _raw(80.0)),
            ("MSFT", _raw(40.0, passes=False)),
            ("NVDA", _raw(90.0)),
        ],
    )
    repo.persist_orchestrator_results("s2", [("TSLA", _raw(70.0))])
    db_session.commit()

    assert repo.list_symbols_by_scan_id("s1") == frozenset({"AAPL", "MSFT", "NVDA"})
    assert repo.count_passed_by_scan_id("s1") == 2
    assert repo.list_symbols_by_scan_id("missing") == frozenset()
    assert repo.count_passed_by_scan_id("missing") == 0


def test_rs_audits_come_from_sql_without_loading_details(db_session, repo):
    repo.persist_orchestrator_results(
        "s1",
        [
            (
                "NVDA",
                _raw(
                    90.0,
                    rs_formula_version=BALANCED_RS_FORMULA_VERSION,
                    market_rs_run_id=42,
                ),
            ),
            ("AAPL", _raw(80.0, rs_formula_version="legacy-linear-v1")),
            ("MSFT", _raw(70.0, rs_formula_version="  ", market_rs_run_id=None)),
            ("AMD", _raw(60.0)),
        ],
    )
    repo.persist_orchestrator_results(
        "s2", [("TSLA", _raw(50.0, rs_formula_version="other", market_rs_run_id=7))]
    )
    db_session.commit()

    statements: list[str] = []

    def _record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", _record)
    try:
        audits = repo.list_rs_audits_by_scan_id("s1")
    finally:
        event.remove(bind, "before_cursor_execute", _record)

    assert sorted(audits, key=lambda audit: audit.symbol) == [
        ScanResultRsAudit(symbol="AAPL", formula_version="legacy-linear-v1", run_id=None),
        ScanResultRsAudit(symbol="AMD", formula_version=None, run_id=None),
        ScanResultRsAudit(symbol="MSFT", formula_version=None, run_id=None),
        ScanResultRsAudit(
            symbol="NVDA", formula_version=BALANCED_RS_FORMULA_VERSION, run_id=42
        ),
    ]
    (select,) = [sql for sql in statements if "scan_results" in sql]
    # Only JSON paths into details are read; the whole blob never leaves the DB.
    assert re.search(r"scan_results\.details(?!\s*->)", select) is None


def test_list_symbols_by_scan_id_uppercases_stored_symbols(db_session, repo):
    db_session.add(
        ScanResult(
            scan_id="s1",
            symbol="aapl",
            composite_score=80.0,
            details={"passes_template": True},
        )
    )
    db_session.commit()

    assert repo.list_symbols_by_scan_id("s1") == frozenset({"AAPL"})


def test_sqlalchemy_per_chunk_passed_stocks_update_preserves_concurrent_cancel(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.database import Base
    from app.models.scan_result import Scan

    engine = create_engine(f"sqlite:///{tmp_path / 'cancel.db'}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    db1, db2 = Session(), Session()
    try:
        scan = Scan(scan_id="scan-cancel", status="running", total_stocks=4, passed_stocks=0)
        db1.add(scan)
        db1.commit()

        # Simulate another connection cancelling the scan mid-chunk.
        db2.query(Scan).filter_by(scan_id="scan-cancel").update({"status": "cancelled"})
        db2.commit()

        # Setting only passed_stocks must not overwrite status back to "running".
        scan.passed_stocks = 2
        db1.commit()

        db2.expire_all()
        reloaded = db2.query(Scan).filter_by(scan_id="scan-cancel").one()
        assert reloaded.status == "cancelled"
        assert reloaded.passed_stocks == 2
    finally:
        db1.close()
        db2.close()
        engine.dispose()


def test_rs_audits_convert_float_run_id_values(db_session, repo):
    db_session.add(
        ScanResult(
            scan_id="s1",
            symbol="AAPL",
            composite_score=80.0,
            details={
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42.0,
            },
        )
    )
    db_session.commit()

    assert repo.list_rs_audits_by_scan_id("s1") == (
        ScanResultRsAudit(
            symbol="AAPL",
            formula_version=BALANCED_RS_FORMULA_VERSION,
            run_id=42,
        ),
    )
    assert ScanResultRsAudit.from_payload(
        "AAPL",
        {"rs_formula_version": BALANCED_RS_FORMULA_VERSION, "market_rs_run_id": "42.0"},
    ).run_id == 42
    assert ScanResultRsAudit.from_payload(
        "AAPL",
        {"market_rs_run_id": "9007199254740993.0"},
    ).run_id == 9007199254740993
    with pytest.raises(ValueError):
        ScanResultRsAudit.from_payload("AAPL", {"market_rs_run_id": "42.000000000000001"})
    with pytest.raises(ValueError):
        ScanResultRsAudit.from_payload("AAPL", {"market_rs_run_id": "NaN"})


def test_bulk_insert_updates_columns_per_row_shape(db_session, repo):
    repo.bulk_insert(
        [
            {"scan_id": "s1", "symbol": "AAPL", "composite_score": 10.0, "price": 4.0},
            {"scan_id": "s1", "symbol": "MSFT", "composite_score": 20.0, "price": 4.0},
        ]
    )
    db_session.commit()

    repo.bulk_insert(
        [
            {"scan_id": "s1", "symbol": "AAPL", "composite_score": 15.0},
            {"scan_id": "s1", "symbol": "MSFT", "composite_score": 25.0, "price": 5.0},
        ]
    )
    db_session.commit()

    rows = {
        r.symbol: (r.composite_score, r.price)
        for r in db_session.query(ScanResult).filter_by(scan_id="s1").all()
    }
    assert rows == {"AAPL": (15.0, 4.0), "MSFT": (25.0, 5.0)}


def test_a_chunk_whose_rows_null_different_fields_is_one_insert(db_session, repo):
    inserts: list[str] = []

    def _record(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("INSERT"):
            inserts.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", _record)
    try:
        repo.persist_orchestrator_results(
            "s1",
            [
                ("AAPL", _raw(10.0, rs_rating=90.0)),
                ("MSFT", _raw(20.0, stage=2)),
                ("AMD", _raw(30.0)),
            ],
        )
    finally:
        event.remove(bind, "before_cursor_execute", _record)
    db_session.commit()

    assert len(inserts) == 1
    rows = {
        r.symbol: (r.rs_rating, r.stage, r.rs_line_new_high)
        for r in db_session.query(ScanResult).filter_by(scan_id="s1").all()
    }
    assert rows == {
        "AAPL": (90.0, None, False),
        "MSFT": (None, 2, False),
        "AMD": (None, None, False),
    }


def test_terminal_completed_status_does_not_overwrite_concurrent_cancel(db_session, repo):
    from app.infra.db.repositories.scan_repo import SqlScanRepository

    scan_repo = SqlScanRepository(db_session)
    scan_repo.update_status("s1", "cancelled")
    db_session.commit()

    scan_repo.update_status("s1", "completed", passed_stocks=3)
    db_session.commit()

    reloaded = scan_repo.get_by_scan_id("s1")
    assert reloaded.status == "cancelled"


def test_run_bulk_scan_returns_cancelled_when_cancel_beats_terminal_completion(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.database import Base
    from app.domain.scanning.models import ProgressEvent, ScanStatus
    from app.infra.db.uow import SqlUnitOfWork
    from app.use_cases.scanning.run_bulk_scan import RunBulkScanCommand, RunBulkScanUseCase
    from tests.unit.use_cases.conftest import FakeCancellationToken, FakeProgressSink, FakeScanner

    engine = create_engine(f"sqlite:///{tmp_path / 'race_cancel.db'}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    try:
        with Session() as seed:
            seed.add(Scan(scan_id="scan-race", status="running", total_stocks=1, passed_stocks=0))
            seed.commit()

        class _CancelAfterLastPoll(FakeCancellationToken):
            def __init__(self) -> None:
                super().__init__()
                self._polls = 0

            def is_cancelled(self) -> bool:
                self._polls += 1
                # Cancel from a separate session right after the final-chunk poll returns False.
                if self._polls == 2:
                    with Session() as other:
                        other.query(Scan).filter_by(scan_id="scan-race").update(
                            {"status": ScanStatus.CANCELLED.value}
                        )
                        other.commit()
                return False

        scanner = FakeScanner(
            results={
                "AAPL": {
                    "composite_score": 85.0,
                    "rating": "Strong Buy",
                    "passes_template": True,
                    "current_price": 150.0,
                }
            }
        )
        use_case = RunBulkScanUseCase(scanner=scanner)
        result = use_case.execute(
            uow=SqlUnitOfWork(Session),
            cmd=RunBulkScanCommand(
                scan_id="scan-race",
                symbols=["AAPL"],
                criteria={"include_vcp": False},
                chunk_size=10,
            ),
            progress=FakeProgressSink(),
            cancel=_CancelAfterLastPoll(),
        )

        assert result.status == ScanStatus.CANCELLED.value
        with Session() as check:
            assert check.query(Scan).filter_by(scan_id="scan-race").one().status == "cancelled"
    finally:
        engine.dispose()

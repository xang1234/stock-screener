import math
import zipfile
from datetime import date

import numpy as np
import pytest
from sqlalchemy import event, text

from app.database import SessionLocal
from app.models.factor_return import FactorReturn
from app.services import factor_returns_service
from app.tasks.factor_returns_tasks import refresh_factor_returns

FIVE_FACTOR_CSV = (
    "This file was created by using the 202609 CRSP database.\r\n"
    "\r\n"
    ",Mkt-RF,SMB,HML,RMW,CMA,RF\r\n"
    "20260929,   -0.21,   -0.03,  -99.99,   -0.26,   -0.43,    0.01\r\n"
    "20260930,   -0.26,    0.10,   -0.88,   -0.35,    0.19,    0.01\r\n"
    "\r\n"
)
THREE_FACTOR_CSV = (
    ",Mkt-RF,SMB,HML,RF\r\n"
    "20260928,   -0.82,    0.45,   -0.50,    0.01\r\n"
    "20260929,   -0.21,    0.12,  -99.99,    0.01\r\n"
    "20260930,   -0.26,    0.32,   -0.88,    0.01\r\n"
    "\r\n"
)
MOMENTUM_CSV = ",Mom\r\n20260929,  -0.31\r\n20260930,   0.42\r\n\r\n"


def _write_factor_files(folder, five=FIVE_FACTOR_CSV):
    (folder / "F-F_Research_Data_5_Factors_2x3_daily.csv").write_text(five, encoding="latin-1")
    (folder / "F-F_Research_Data_Factors_daily.csv").write_text(THREE_FACTOR_CSV, encoding="latin-1")
    (folder / "F-F_Momentum_Factor_daily.csv").write_text(MOMENTUM_CSV, encoding="latin-1")


@pytest.fixture
def db():
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_refreshing_twice_keeps_one_row_per_day_and_a_revision_overwrites(db, tmp_path):
    _write_factor_files(tmp_path)

    assert factor_returns_service.refresh(db, "US", factors_dir=tmp_path) == 2
    first = factor_returns_service.load(db, "US")
    factor_returns_service.refresh(db, "US", factors_dir=tmp_path)

    assert db.query(FactorReturn).count() == 2
    assert factor_returns_service.load(db, "US").equals(first)
    assert list(first.columns) == ["mkt_rf", "smb", "smb3", "hml", "rmw", "cma", "mom", "rf"]
    assert first.loc["2026-09-30", "mom"] == pytest.approx(0.0042)
    # FF3 and Carhart read the three-factor SMB; FF5 keeps the five-factor one.
    assert first["smb3"].tolist() == pytest.approx([0.0012, 0.0032])
    assert first["smb"].tolist() == pytest.approx([-0.0003, 0.0010])
    assert np.isnan(first.loc["2026-09-29", "hml"])

    _write_factor_files(tmp_path, FIVE_FACTOR_CSV.replace("-0.26,    0.10", "-0.30,    0.10"))
    factor_returns_service.refresh(db, "US", factors_dir=tmp_path)

    revised = factor_returns_service.load(db, "US")
    assert revised.loc["2026-09-30", "mkt_rf"] == pytest.approx(-0.0030)
    assert revised.loc["2026-09-29", "mkt_rf"] == pytest.approx(-0.0021)
    assert factor_returns_service.load(db, "HK").empty


def test_a_failed_refresh_task_keeps_the_stored_rows(db, tmp_path, monkeypatch):
    _write_factor_files(tmp_path)
    factor_returns_service.refresh(db, "US", factors_dir=tmp_path)

    def unreachable(*_args, **_kwargs):
        raise ConnectionError("mba.tuck.dartmouth.edu unreachable")

    monkeypatch.setattr(factor_returns_service.requests, "get", unreachable)
    with pytest.raises(ConnectionError):
        refresh_factor_returns.run()

    stored = factor_returns_service.load(db, "US")
    assert list(stored.index.date) == [date(2026, 9, 29), date(2026, 9, 30)]


def test_a_missing_factor_is_sent_and_stored_as_null(db, tmp_path):
    _write_factor_files(tmp_path)
    sent = []

    def record(_conn, _cursor, _statement, parameters, _context, _executemany):
        # SQLite binds a tuple, Postgres a dict of named values.
        sent.extend(parameters.values() if isinstance(parameters, dict) else parameters)

    # SQLite stores a bound NaN as NULL by itself, so check what reaches the driver too:
    # Postgres keeps a bound NaN as NaN.
    event.listen(db.get_bind(), "before_cursor_execute", record)
    try:
        factor_returns_service.refresh(db, "US", factors_dir=tmp_path)
    finally:
        event.remove(db.get_bind(), "before_cursor_execute", record)

    assert None in sent
    assert not any(isinstance(value, float) and math.isnan(value) for value in sent)
    nulls = db.execute(text("SELECT COUNT(*) FROM factor_returns WHERE hml IS NULL")).scalar()
    assert nulls == 1


def test_a_failed_second_batch_leaves_every_stored_row_as_it_was(db, tmp_path, monkeypatch):
    _write_factor_files(tmp_path)
    factor_returns_service.refresh(db, "US", factors_dir=tmp_path)
    stored = factor_returns_service.load(db, "US")
    # A revision to both days, written one day per batch; the second batch fails.
    _write_factor_files(tmp_path, FIVE_FACTOR_CSV.replace("-0.21", "-0.50").replace("-0.26,    0.10", "-0.30,    0.10"))
    monkeypatch.setattr(factor_returns_service, "_UPSERT_BATCH_ROWS", 1)
    execute, calls = db.execute, []

    def failing_second(*args, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            raise ConnectionError("connection lost mid-refresh")
        return execute(*args, **kwargs)

    monkeypatch.setattr(db, "execute", failing_second)
    with pytest.raises(ConnectionError):
        factor_returns_service.refresh(db, "US", factors_dir=tmp_path)
    monkeypatch.undo()
    db.rollback()

    assert factor_returns_service.load(db, "US").equals(stored)


def test_factors_read_from_zip_archives_match_the_csvs(tmp_path):
    csv_dir, zip_dir = tmp_path / "csv", tmp_path / "zip"
    csv_dir.mkdir()
    zip_dir.mkdir()
    _write_factor_files(csv_dir)
    for csv in csv_dir.iterdir():
        with zipfile.ZipFile(zip_dir / f"{csv.stem}_CSV.zip", "w") as archive:
            archive.write(csv, csv.name)

    from_zips = factor_returns_service.read_ken_french("US", zip_dir)

    assert from_zips.equals(factor_returns_service.read_ken_french("US", csv_dir))
    assert len(from_zips) == 2

"""Daily Fama-French factor returns: fetched from Ken French's data library, stored by market.

Only ``refresh`` reaches the network. Ken French revises history, so a refresh overwrites
every row it downloads and deletes none; a failed download writes nothing.
"""

from __future__ import annotations

import io
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session

from app.analysis.factor_attribution import parse_ken_french_daily
from app.models.factor_return import FactorReturn

KEN_FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"
FACTOR_FILES = {
    "US": (
        "F-F_Research_Data_5_Factors_2x3_daily",
        "F-F_Research_Data_Factors_daily",
        "F-F_Momentum_Factor_daily",
    )
}
FACTOR_COLUMNS = ("mkt_rf", "smb", "smb3", "hml", "rmw", "cma", "mom", "rf")
SOURCE = "ken_french"
_INSERTS = {"postgresql": postgresql.insert, "sqlite": sqlite.insert}
_UPSERT_BATCH_ROWS = 1000


def read_ken_french(market: str = "US", factors_dir: Path | None = None) -> pd.DataFrame:
    """The market's daily factors in decimal returns, downloaded unless ``factors_dir`` holds
    the Ken French CSVs or zips."""
    five, three, momentum = (
        parse_ken_french_daily(_factor_text(name, factors_dir)) for name in FACTOR_FILES[market]
    )
    # Only SMB differs between the files; Mkt-RF, HML and RF match day for day.
    smb3 = three[["smb"]].rename(columns={"smb": "smb3"})
    return five.join(smb3, how="inner").join(momentum, how="inner")[list(FACTOR_COLUMNS)]


def _factor_text(name: str, factors_dir: Path | None) -> str:
    if factors_dir is None:
        response = requests.get(KEN_FRENCH_URL.format(name=name), timeout=60)
        response.raise_for_status()
        archive = response.content
    elif (factors_dir / f"{name}.csv").exists():
        return (factors_dir / f"{name}.csv").read_text(encoding="latin-1")
    else:
        archive = (factors_dir / f"{name}_CSV.zip").read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        return zipped.read(zipped.namelist()[0]).decode("latin-1")


def refresh(db: Session, market: str = "US", *, factors_dir: Path | None = None) -> int:
    """Upsert every day of the market's factors in one transaction; returns the rows written."""
    factors = read_ken_french(market, factors_dir)
    fetched_at = datetime.now(UTC)
    values = factors.astype(object).where(factors.notna(), None)
    rows = [
        {"market": market, "date": day.date(), **record, "source": SOURCE, "fetched_at": fetched_at}
        for day, record in zip(values.index, values.to_dict("records"))
    ]
    insert = _INSERTS[db.get_bind().dialect.name]
    try:
        for start in range(0, len(rows), _UPSERT_BATCH_ROWS):
            statement = insert(FactorReturn).values(rows[start : start + _UPSERT_BATCH_ROWS])
            db.execute(
                statement.on_conflict_do_update(
                    index_elements=["market", "date"],
                    set_={
                        column: statement.excluded[column]
                        for column in (*FACTOR_COLUMNS, "source", "fetched_at")
                    },
                )
            )
        db.commit()
    except Exception:
        db.rollback()
        raise
    return len(rows)


def load(db: Session, market: str) -> pd.DataFrame:
    """The stored factors by date, as ``fit_factor_model`` reads them; empty when none are."""
    query = (
        db.query(FactorReturn.date, *(getattr(FactorReturn, name) for name in FACTOR_COLUMNS))
        .filter(FactorReturn.market == market)
        .order_by(FactorReturn.date)
    )
    rows = query.all()
    return pd.DataFrame(
        [row[1:] for row in rows],
        index=pd.DatetimeIndex([row[0] for row in rows]),
        columns=list(FACTOR_COLUMNS),
        dtype=float,
    )

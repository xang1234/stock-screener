from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.analysis.factor_attribution import FACTOR_MODELS
from app.database import SessionLocal
from app.infra.db.models.backtest_replay import DEFINITION_VERSION, BacktestReplayPick
from app.models.factor_return import FactorReturn
from app.schemas.validation import FactorAttributionStatus, ValidationSourceKind
from app.services.factor_attribution_service import factor_attribution

START = date(2026, 1, 1)
DAYS = [START + timedelta(days=offset) for offset in range(90)]
SYMBOLS = ("AAA", "BBB", "CCC")


def _factor_rows(days):
    rng = np.random.default_rng(3)
    return {
        day: {
            "mkt_rf": rng.normal(0.0005, 0.010),
            "smb": rng.normal(0.0, 0.006),
            "hml": rng.normal(0.0, 0.005),
            "rmw": rng.normal(0.0, 0.004),
            "cma": rng.normal(0.0, 0.004),
            "mom": rng.normal(0.0, 0.006),
            "rf": 0.0001,
        }
        for day in days
    }


FACTORS = _factor_rows(START + timedelta(days=offset) for offset in range(-60, 90))


def _history(seed: int) -> pd.DataFrame:
    """Daily bars returning 1.0 x market + 0.5 x size + rf + noise, each opening at the prior close."""
    rng = np.random.default_rng(seed)
    close, bars = 100.0, []
    for day in DAYS:
        f = FACTORS[day]
        open_ = close
        close = open_ * (1 + f["mkt_rf"] + 0.5 * f["smb"] + f["rf"] + rng.normal(0.0, 0.002))
        bars.append({"Open": open_, "High": max(open_, close), "Low": min(open_, close), "Close": close})
    return pd.DataFrame(bars, index=pd.DatetimeIndex(DAYS))


HISTORIES = {symbol: _history(seed) for seed, symbol in enumerate(SYMBOLS)}
CALENDAR = SimpleNamespace(
    last_completed_trading_day=lambda market: DAYS[-1],
    trading_days=lambda market, start, end: [
        start + timedelta(days=offset) for offset in range((end - start).days + 1)
    ],
)
PRICE_CACHE = SimpleNamespace(
    get_many_cached_only=lambda symbols, period="2y", *, minimum_rows=50: {
        symbol: HISTORIES.get(symbol) for symbol in symbols
    }
)


@pytest.fixture
def db():
    session = SessionLocal()
    for day in DAYS[:-5]:
        for rank, symbol in enumerate(SYMBOLS, start=1):
            session.add(
                BacktestReplayPick(
                    market="US",
                    as_of_date=day,
                    rank=rank,
                    symbol=symbol,
                    minervini_score=80.0,
                    rs_rating=90,
                    stage=2,
                    definition_version=DEFINITION_VERSION,
                    market_rs_run_id=1,
                )
            )
    session.commit()
    try:
        yield session
    finally:
        session.close()


def _store_factors(db, days):
    fetched_at = datetime.now(UTC)
    db.add_all(
        FactorReturn(market="US", date=day, **FACTORS[day], source="ken_french", fetched_at=fetched_at)
        for day in days
    )
    db.commit()


def _attribution(db, source_kind=ValidationSourceKind.REPLAY_PICK, market="US"):
    return factor_attribution(
        db, CALENDAR, PRICE_CACHE, source_kind=source_kind, market=market, horizon=5
    )


def test_every_model_fits_over_the_days_the_factors_cover(db):
    _store_factors(db, DAYS[:-10])

    result = _attribution(db)

    assert result.status == FactorAttributionStatus.OK
    assert result.factors_through == DAYS[-11].isoformat()
    assert result.start == DAYS[1].isoformat()  # a pick enters at the next session
    assert result.end > result.factors_through
    assert result.days_after_factors > 0
    assert [fit.model for fit in result.fits] == list(FACTOR_MODELS)
    five = result.fits[-1]
    assert five.n_days == result.n_days - result.days_after_factors
    assert five.loadings["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    assert five.loadings["smb"] == pytest.approx(0.5, abs=0.15)
    assert five.r_squared > 0.9


def test_picks_that_start_after_the_factor_data_wait_for_it(db):
    _store_factors(db, [START - timedelta(days=offset) for offset in range(1, 60)])

    result = _attribution(db)

    assert result.status == FactorAttributionStatus.INSUFFICIENT_OVERLAP
    assert result.factors_through == (START - timedelta(days=1)).isoformat()
    assert result.n_days > 0
    assert result.days_after_factors == result.n_days
    assert result.fits == []


def test_fewer_than_thirty_covered_days_do_not_fit(db):
    _store_factors(db, DAYS[:29])

    assert _attribution(db).status == FactorAttributionStatus.INSUFFICIENT_OVERLAP


@pytest.mark.parametrize(
    ("source_kind", "market", "stored", "status"),
    [
        (ValidationSourceKind.REPLAY_PICK, "HK", True, FactorAttributionStatus.UNSUPPORTED_MARKET),
        (ValidationSourceKind.THEME_ALERT, "US", True, FactorAttributionStatus.UNSUPPORTED_SOURCE),
        (ValidationSourceKind.REPLAY_PICK, "US", False, FactorAttributionStatus.NO_FACTOR_DATA),
    ],
)
def test_unfit_selections_name_why(db, source_kind, market, stored, status):
    if stored:
        _store_factors(db, DAYS)

    result = _attribution(db, source_kind, market)

    assert result.status == status
    assert result.n_days == 0
    assert result.fits == []

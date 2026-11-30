import threading
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest
import pytest_asyncio

from app.analysis.factor_attribution import FACTOR_MODELS
from app.database import SessionLocal, get_db
from app.infra.db.models.backtest_replay import DEFINITION_VERSION, BacktestReplayPick
from app.models.factor_return import FactorReturn
from app.schemas.validation import FactorAttributionStatus, ValidationSourceKind
from app.services import factor_attribution_service, factor_returns_service
from app.services.factor_attribution_service import factor_attribution
from app.wiring.bootstrap import get_market_calendar_service, get_price_cache

START = date(2026, 1, 1)
DAYS = [START + timedelta(days=offset) for offset in range(90)]
SYMBOLS = ("AAA", "BBB", "CCC")


def _factor_rows(days):
    rng = np.random.default_rng(3)
    rows = {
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
    # No model reads both SMBs, so the three-factor one can repeat the five-factor one here.
    return {day: {**row, "smb3": row["smb"]} for day, row in rows.items()}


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


@pytest.fixture(autouse=True)
def _fresh_results(monkeypatch):
    monkeypatch.setattr(factor_attribution_service, "_RESULTS", {})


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
    # A pick enters at the next session and earns from the close after that one.
    assert result.start == DAYS[2].isoformat()
    assert result.end > result.factors_through
    assert result.days_after_factors > 0
    assert [fit.model for fit in result.fits] == list(FACTOR_MODELS)
    five = result.fits[-1]
    assert five.n_days == result.n_days - result.days_after_factors
    assert five.loadings["mkt_rf"] == pytest.approx(1.0, abs=0.1)
    assert five.loadings["smb"] == pytest.approx(0.5, abs=0.15)
    assert five.r_squared > 0.9


def test_growth_compounds_the_picks_the_market_and_each_models_prediction_over_the_fit_days(db):
    _store_factors(db, DAYS[:-10])

    result = _attribution(db)

    growth = result.growth
    days = [date.fromisoformat(day) for day in growth.dates]
    assert len(days) == result.fit_days
    assert (growth.dates[0], growth.dates[-1]) == (result.start, result.factors_through)
    # Every symbol is held on every fit day, so the portfolio is their equal-weight mean.
    closes = pd.DataFrame({symbol: history["Close"] for symbol, history in HISTORIES.items()})
    picks = closes.pct_change().mean(axis=1).loc[pd.DatetimeIndex(days)]
    assert growth.picks[-1] == pytest.approx(np.prod(1 + picks), abs=1e-4)
    assert growth.market[-1] == pytest.approx(np.prod([1 + FACTORS[day]["mkt_rf"] + FACTORS[day]["rf"] for day in days]), abs=1e-4)
    for fit in result.fits:
        predicted = [
            1 + FACTORS[day]["rf"] + sum(loading * FACTORS[day][name] for name, loading in fit.loadings.items())
            for day in days
        ]
        assert len(fit.expected) == len(days)
        assert fit.expected[-1] == pytest.approx(np.prod(predicted), abs=1e-4)
    # Prices return the market plus half the size factor, so only a model with size tracks them.
    capm, *_, six = result.fits
    assert abs(six.expected[-1] - growth.picks[-1]) < abs(capm.expected[-1] - growth.picks[-1])
    assert all(value == round(value, 4) for value in growth.picks)


def test_every_model_fits_on_exactly_the_days_the_chart_draws(db):
    # Momentum starts later than the other factors, so CAPM alone could fit more days.
    db.add_all(
        FactorReturn(market="US", date=day, **{**FACTORS[day], "mom": None if day < DAYS[20] else FACTORS[day]["mom"]},
                     source="ken_french", fetched_at=datetime.now(UTC))
        for day in DAYS[:-10]
    )
    db.commit()

    result = _attribution(db)

    assert result.status == FactorAttributionStatus.OK
    assert result.growth.dates[0] > DAYS[19].isoformat()
    assert [fit.n_days for fit in result.fits] == [result.fit_days] * len(FACTOR_MODELS)
    assert result.fit_days == len(result.growth.dates)


def test_a_result_is_reused_until_the_factors_reach_a_later_day(db):
    reads = []

    def counted_read(symbols, **kwargs):
        reads.append(symbols)
        return PRICE_CACHE.get_many_cached_only(symbols, **kwargs)

    def attribute():
        return factor_attribution(
            db,
            CALENDAR,
            SimpleNamespace(get_many_cached_only=counted_read),
            source_kind=ValidationSourceKind.REPLAY_PICK,
            market="US",
            horizon=5,
        )

    _store_factors(db, DAYS[:-10])

    first = attribute()
    again = attribute()
    _store_factors(db, DAYS[-10:-5])
    later = attribute()

    assert len(reads) == 2
    assert again == first
    assert later.factors_through == DAYS[-6].isoformat()
    assert later.days_after_factors < first.days_after_factors


def _counting_cache(reads):
    def counted_read(symbols, **kwargs):
        reads.append(symbols)
        return PRICE_CACHE.get_many_cached_only(symbols, **kwargs)

    return SimpleNamespace(get_many_cached_only=counted_read)


def test_a_factor_revision_on_the_same_last_day_refits(db):
    reads = []
    cache = _counting_cache(reads)
    _store_factors(db, DAYS[:-10])
    first = factor_attribution(
        db, CALENDAR, cache, source_kind=ValidationSourceKind.REPLAY_PICK, market="US", horizon=5
    )

    db.query(FactorReturn).update({FactorReturn.mkt_rf: FactorReturn.mkt_rf * 2})
    db.commit()
    revised = factor_attribution(
        db, CALENDAR, cache, source_kind=ValidationSourceKind.REPLAY_PICK, market="US", horizon=5
    )

    assert len(reads) == 2
    assert revised.factors_through == first.factors_through
    assert revised.fits[0].loadings["mkt_rf"] == pytest.approx(first.fits[0].loadings["mkt_rf"] / 2, rel=0.05)


def test_an_expired_result_rereads_prices(db, monkeypatch):
    reads = []
    cache = _counting_cache(reads)
    _store_factors(db, DAYS[:-10])
    monkeypatch.setattr(factor_attribution_service, "RESULT_TTL_SECONDS", 0)

    for _ in range(2):
        factor_attribution(
            db, CALENDAR, cache, source_kind=ValidationSourceKind.REPLAY_PICK, market="US", horizon=5
        )

    assert len(reads) == 2


def test_concurrent_misses_on_one_key_read_prices_once(db):
    _store_factors(db, DAYS[:-10])
    factors = factor_returns_service.load(db, "US")
    entered, release, reads, results = threading.Event(), threading.Event(), [], []

    def slow_read(symbols, **kwargs):
        reads.append(symbols)
        entered.set()
        release.wait(5)
        return PRICE_CACHE.get_many_cached_only(symbols, **kwargs)

    def attribute():
        # One session per thread, as each request gets its own; sessions are not thread-safe.
        session = SessionLocal()
        try:
            results.append(
                factor_attribution(
                    session,
                    CALENDAR,
                    SimpleNamespace(get_many_cached_only=slow_read),
                    source_kind=ValidationSourceKind.REPLAY_PICK,
                    market="US",
                    horizon=5,
                    factors=factors,
                )
            )
        finally:
            session.close()

    first, second = threading.Thread(target=attribute), threading.Thread(target=attribute)
    try:
        first.start()
        assert entered.wait(5)
        second.start()
        second.join(0.3)  # The second request misses while the first is still reading prices.
    finally:
        release.set()
    first.join(10)
    second.join(10)
    assert not first.is_alive() and not second.is_alive()

    assert len(reads) == 1
    assert len(results) == 2 and results[0] == results[1]


def test_a_waiting_request_holds_no_connection(db, monkeypatch):
    _store_factors(db, DAYS[:-10])
    held = []

    class Lock:
        def __enter__(self):
            held.append(db.in_transaction())

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(factor_attribution_service, "_MISS_LOCK", Lock())

    _attribution(db)

    assert held == [False]


def test_a_failed_price_read_is_not_cached(db):
    reads = []

    def failed_read(symbols, **kwargs):
        reads.append(symbols)
        return {symbol: None for symbol in symbols}

    _store_factors(db, DAYS[:-10])
    for _ in range(2):
        result = factor_attribution(
            db,
            CALENDAR,
            SimpleNamespace(get_many_cached_only=failed_read),
            source_kind=ValidationSourceKind.REPLAY_PICK,
            market="US",
            horizon=5,
        )

    assert result.status == FactorAttributionStatus.NO_PICKS
    assert len(reads) == 2


def test_a_source_with_no_held_pick_says_so(db):
    _store_factors(db, DAYS)

    result = _attribution(db, ValidationSourceKind.SCAN_PICK)

    assert result.status == FactorAttributionStatus.NO_PICKS
    assert result.fits == []


def test_days_missing_a_factor_do_not_count_toward_the_fit(db):
    _store_factors(db, DAYS[:-10])
    # Every factor day but the last 20 loses momentum, so at most 20 days stay covered.
    db.query(FactorReturn).filter(FactorReturn.date.in_(DAYS[:-30])).update(
        {FactorReturn.mom: None}, synchronize_session=False
    )
    db.commit()

    result = _attribution(db)

    assert result.status == FactorAttributionStatus.INSUFFICIENT_OVERLAP
    assert result.fit_days < 30
    assert result.n_days - result.days_after_factors >= 30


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

    result = _attribution(db)

    assert result.status == FactorAttributionStatus.INSUFFICIENT_OVERLAP
    assert result.growth is None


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


@pytest_asyncio.fixture
async def client(db, monkeypatch):
    from app.main import app
    from app.services import server_auth

    monkeypatch.setattr(server_auth.settings, "server_auth_enabled", False)
    monkeypatch.setitem(app.dependency_overrides, get_db, lambda: db)
    monkeypatch.setitem(app.dependency_overrides, get_market_calendar_service, lambda: CALENDAR)
    monkeypatch.setitem(app.dependency_overrides, get_price_cache, lambda: PRICE_CACHE)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.mark.asyncio
async def test_the_endpoint_returns_a_status_and_one_fit_per_model(client, db):
    _store_factors(db, DAYS[:-10])

    response = await client.get(
        "/api/v1/validation/factor-attribution",
        params={"source_kind": "replay_pick", "market": "us", "horizon": 5},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body) == {
        "status", "factors_through", "start", "end", "n_days", "avg_holdings",
        "days_after_factors", "fit_days", "fits", "growth",
    }
    assert [fit["model"] for fit in body["fits"]] == list(FACTOR_MODELS)
    assert set(body["fits"][-1]) == {
        "model", "alpha_daily", "alpha_annualized_pct", "alpha_t", "loadings", "t_stats", "r_squared",
        "n_days", "hac_lags", "expected",
    }
    assert set(body["growth"]) == {"dates", "picks", "market"}
    assert len(body["growth"]["dates"]) == len(body["fits"][-1]["expected"]) == body["fit_days"]
    assert set(body["fits"][-1]["loadings"]) == set(FACTOR_MODELS["ff5_mom"])


# A one-session hold has no close-to-close day to attribute.
@pytest.mark.asyncio
@pytest.mark.parametrize("horizon", [3, 1])
async def test_the_endpoint_rejects_a_horizon_it_cannot_attribute(client, horizon):
    response = await client.get("/api/v1/validation/factor-attribution", params={"horizon": horizon})

    assert response.status_code == 422


FLAT = pd.DataFrame({column: 100.0 for column in ("Open", "High", "Low", "Close")}, index=pd.DatetimeIndex(DAYS))
FLAT_CACHE = SimpleNamespace(
    get_many_cached_only=lambda symbols, period="2y", *, minimum_rows=50: {symbol: FLAT for symbol in symbols}
)


@pytest.mark.asyncio
async def test_a_flat_portfolio_with_no_risk_free_rate_names_a_degenerate_fit(client, db, monkeypatch):
    # Every excess return is 0, so R-squared and every t-stat divide 0 by 0.
    _store_factors(db, DAYS)
    db.query(FactorReturn).update({FactorReturn.rf: 0.0})
    db.commit()
    reads = []
    monkeypatch.setitem(
        client._transport.app.dependency_overrides,
        get_price_cache,
        lambda: SimpleNamespace(
            get_many_cached_only=lambda symbols, **kwargs: reads.append(symbols)
            or FLAT_CACHE.get_many_cached_only(symbols, **kwargs)
        ),
    )
    params = {"source_kind": "replay_pick", "market": "US", "horizon": 5}

    for _ in range(2):
        response = await client.get("/api/v1/validation/factor-attribution", params=params)
        assert response.status_code == 200
        assert response.json()["status"] == "degenerate_fit"
        assert response.json()["fits"] == []
    # Not cached, so a price read that later yields a real fit is not hidden for 30 minutes.
    assert len(reads) == 2


def test_a_singular_fit_names_a_degenerate_fit(db, monkeypatch):
    _store_factors(db, DAYS)

    def singular(*_args, **_kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(factor_attribution_service, "fit_factor_model", singular)

    assert _attribution(db).status == FactorAttributionStatus.DEGENERATE_FIT


def test_growth_that_compounds_past_a_float_names_a_degenerate_fit_and_still_serializes():
    # Finite loadings, but returns this large overflow (1 + r).cumprod() to inf, which JSON refuses.
    rng = np.random.default_rng(3)
    index = pd.DatetimeIndex(DAYS[:60])
    market = rng.uniform(1e6, 2e6, len(index))
    # Little enough noise that alpha, its t-stat and R² stay finite: only the growth overflows.
    portfolio = pd.DataFrame({"ret": market + rng.normal(0, 1e-3, len(index)), "n_holdings": 3}, index=index)
    factors = pd.DataFrame({"mkt_rf": market, "rf": 0.0}, index=index)

    result = factor_attribution_service.fit_portfolio(portfolio, factors, ("capm",))

    assert result.status == FactorAttributionStatus.DEGENERATE_FIT
    assert result.growth is None
    result.model_dump_json()


@pytest.mark.parametrize("pick_window", [None, timedelta(days=60)], ids=["every-pick", "cutoff-mid-sample"])
def test_the_static_build_fits_what_the_backtest_page_fits(db, monkeypatch, pick_window):
    from app.scripts import build_static_factor_attribution as static

    if pick_window is not None:
        monkeypatch.setattr(static, "PICK_WINDOW", pick_window)
        monkeypatch.setattr(factor_attribution_service, "PICK_WINDOW", pick_window)
    _store_factors(db, DAYS[:-10])
    factors = factor_returns_service.load(db, "US")
    picks = {
        day.isoformat(): {"as_of_date": day.isoformat(), "origin": "replay", "symbols": list(SYMBOLS)}
        for day in DAYS[:-5]
    }

    payload = static.build_factor_attribution(
        picks, market="US", as_of_date=DAYS[-1], prices=PRICE_CACHE, calendar=CALENDAR, factors=factors,
        generated_at=datetime(2026, 4, 1, tzinfo=UTC),
    )

    assert list(payload["horizons"]) == ["5", "20", "60"]
    for horizon in factor_attribution_service.ATTRIBUTION_HORIZONS:
        portfolio = factor_attribution_service.collect_portfolio(
            db, CALENDAR, PRICE_CACHE, ValidationSourceKind.REPLAY_PICK, "US", horizon, DAYS[-1]
        )
        live = factor_attribution_service.fit_portfolio(portfolio, factors).model_dump(mode="json")
        assert payload["horizons"][str(horizon)] == live
    assert payload["horizons"]["20"]["status"] == "ok"
    assert payload["picks_since"] == (DAYS[0] if pick_window is None else DAYS[-1] - pick_window).isoformat()

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.analysis.factor_attribution import (
    FACTOR_MODELS,
    Holding,
    calendar_time_returns,
    fit_factor_model,
    parse_ken_french_daily,
)

FIVE_FACTOR_TEXT = (
    "This file was created by using the 202609 CRSP database.\r\n"
    "The Tbill return is the simple daily rate that, over the number of trading days\r\n"
    "\r\n"
    ",Mkt-RF,SMB,HML,RMW,CMA,RF\r\n"
    "20260928,   -0.82,    0.27,   -0.50,    0.68,    0.39,    0.01\r\n"
    "20260929,   -0.21,   -0.03,  -99.99,   -0.26,   -0.43,    0.01\r\n"
    "20260930,   -0.26,    0.10,   -0.88,   -0.35,    0.19,    0.01\r\n"
    "\r\n"
    " Annual Factors: January-December\r\n"
    ",Mkt-RF,SMB,HML,RMW,CMA,RF\r\n"
    "2025,   12.00,    1.00,    2.00,    3.00,    4.00,    5.00\r\n"
    "\r\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\r\n"
)

MOMENTUM_TEXT = (
    "This file was created by using the 202609 CRSP database.  It\r\n"
    "\r\n"
    "Missing data are indicated by -99.99 or -999.\r\n"
    "\r\n"
    ",Mom\r\n"
    "20260929,  -0.31\r\n"
    "20260930,    -999\r\n"
    "\r\n"
    "Copyright 2026 Eugene F. Fama and Kenneth R. French\r\n"
)


def test_parse_reads_first_block_as_decimal_returns():
    factors = parse_ken_french_daily(FIVE_FACTOR_TEXT)

    assert list(factors.columns) == ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert list(factors.index) == list(pd.to_datetime(["2026-09-28", "2026-09-29", "2026-09-30"]))
    assert factors.loc["2026-09-28", "mkt_rf"] == pytest.approx(-0.0082)
    assert factors.loc["2026-09-30", "rf"] == pytest.approx(0.0001)
    assert np.isnan(factors.loc["2026-09-29", "hml"])
    assert factors.loc["2026-09-29", "rmw"] == pytest.approx(-0.0026)


def test_parse_momentum_header_and_missing_code():
    factors = parse_ken_french_daily(MOMENTUM_TEXT)

    assert list(factors.columns) == ["mom"]
    assert factors.loc["2026-09-29", "mom"] == pytest.approx(-0.0031)
    assert np.isnan(factors.loc["2026-09-30", "mom"])


def test_parse_rejects_text_without_a_header_row():
    with pytest.raises(ValueError):
        parse_ken_french_daily("not a Ken French file\r\n20260930, 1.0\r\n")


SESSIONS = [date(2026, 3, day) for day in (2, 3, 4, 5, 6, 9)]


def _history(bars: dict[int, tuple[float, float]]) -> pd.DataFrame:
    """Daily bars keyed by March 2026 day: (Open, Close)."""
    return pd.DataFrame(
        [{"Open": open_, "Close": close} for open_, close in bars.values()],
        index=pd.DatetimeIndex([pd.Timestamp(2026, 3, day) for day in bars]),
    )


def test_overlapping_holdings_are_equal_weighted_from_the_session_after_entry():
    histories = {
        # The entry day earns nothing: neither 110/100 - 1 nor 110/90 - 1 from the 3/2 close.
        "AAA": _history({2: (90, 90), 3: (100, 110), 4: (110, 99), 5: (99, 99), 6: (99, 120)}),
        "BBB": _history({3: (40, 45), 4: (50, 55), 5: (55, 66), 6: (66, 33)}),
    }
    holdings = [
        Holding("AAA", date(2026, 3, 3), date(2026, 3, 5)),
        Holding("BBB", date(2026, 3, 4), date(2026, 3, 6)),
    ]

    portfolio = calendar_time_returns(holdings, histories, sessions=SESSIONS)

    assert list(portfolio.index) == list(pd.to_datetime(["2026-03-04", "2026-03-05", "2026-03-06"]))
    assert portfolio["ret"].tolist() == pytest.approx([-0.10, 0.10, -0.50])
    assert portfolio["n_holdings"].tolist() == [1, 2, 1]


@pytest.mark.parametrize(
    "broken_bar",
    [None, (20.0, 0.0), (20.0, float("nan")), (20.0, float("inf"))],
    ids=["missing", "zero-close", "nan-close", "inf-close"],
)
def test_holding_leaves_the_portfolio_at_its_first_bad_bar(broken_bar):
    gappy = {3: (10.0, 11.0), 4: (11.0, 12.1), 6: (20.0, 40.0), 9: (40.0, 80.0)}
    if broken_bar is not None:
        gappy[5] = broken_bar
    histories = {
        "GAP": _history(dict(sorted(gappy.items()))),
        "FULL": _history({3: (10, 10), 4: (10, 10), 5: (10, 12), 6: (12, 12), 9: (12, 12)}),
    }
    holdings = [
        Holding("GAP", date(2026, 3, 3), date(2026, 3, 9)),
        Holding("FULL", date(2026, 3, 3), date(2026, 3, 9)),
    ]

    portfolio = calendar_time_returns(holdings, histories, sessions=SESSIONS)

    # GAP counts 3/4 (+10%); from 3/5 on only FULL is held. GAP neither bridges the gap
    # (40/12.1 - 1) nor comes back once bars resume (80/40 - 1).
    assert portfolio["ret"].tolist() == pytest.approx([0.05, 0.20, 0.0, 0.0])
    assert portfolio["n_holdings"].tolist() == [2, 1, 1, 1]


@pytest.mark.parametrize("entry_close", [0.0, float("nan"), float("inf")])
def test_a_bad_entry_close_keeps_the_holding_out(entry_close):
    # The entry close is the first day's base, so a bad one leaves nothing to measure from.
    history = _history({3: (10.0, entry_close), 4: (10.0, 11.0), 5: (11.0, 12.1)})
    holdings = [Holding("BAD", date(2026, 3, 3), date(2026, 3, 5))]

    assert calendar_time_returns(holdings, {"BAD": history}, sessions=SESSIONS).empty


def test_days_without_a_holding_are_absent():
    histories = {"AAA": _history({day: (10, 10) for day in (2, 3, 4, 5, 6, 9)})}
    holdings = [
        Holding("AAA", date(2026, 3, 2), date(2026, 3, 3)),
        Holding("AAA", date(2026, 3, 6), date(2026, 3, 9)),
    ]

    portfolio = calendar_time_returns(holdings, histories, sessions=SESSIONS)

    assert list(portfolio.index) == list(pd.to_datetime(["2026-03-03", "2026-03-09"]))


def _synthetic(n_days: int = 500) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2024-01-01", periods=n_days)
    factors = pd.DataFrame(
        {
            "mkt_rf": rng.normal(0.0004, 0.010, n_days),
            "smb": rng.normal(0.0001, 0.005, n_days),
            "hml": rng.normal(-0.0001, 0.005, n_days),
            "rmw": rng.normal(0.0, 0.004, n_days),
            "cma": rng.normal(0.0, 0.004, n_days),
            # A positive momentum premium, so leaving it out lands in alpha.
            "mom": rng.normal(0.0010, 0.005, n_days),
            "rf": np.full(n_days, 0.0001),
        },
        index=index,
    )
    ret = (
        0.0004
        + 1.2 * factors["mkt_rf"]
        + 0.5 * factors["smb"]
        - 0.3 * factors["hml"]
        + 0.8 * factors["mom"]
        + factors["rf"]
        + rng.normal(0.0, 0.002, n_days)
    )
    # Three-factor SMB tracks five-factor SMB closely (corr 0.97 in the Ken French files).
    factors["smb3"] = factors["smb"] + rng.normal(0.0, 0.001, n_days)
    return pd.DataFrame({"ret": ret, "n_holdings": 10}, index=index), factors


def test_fit_recovers_loadings_and_alpha():
    portfolio, factors = _synthetic()

    fit = fit_factor_model(portfolio, factors, "ff5_mom")

    expected = {"mkt_rf": 1.2, "smb": 0.5, "hml": -0.3, "rmw": 0.0, "cma": 0.0, "mom": 0.8}
    assert fit.loadings == pytest.approx(expected, abs=0.05)
    assert fit.alpha_daily == pytest.approx(0.0004, abs=0.0002)
    assert fit.alpha_t > 2
    assert abs(fit.t_stats["rmw"]) < 3 < fit.t_stats["mom"]
    assert fit.alpha_annualized_pct == pytest.approx(((1 + fit.alpha_daily) ** 252 - 1) * 100)
    assert fit.r_squared > 0.9
    assert fit.n_days == 500
    assert fit.hac_lags == 5  # floor(4 * (500 / 100) ** (2 / 9))


def test_capm_folds_omitted_momentum_into_alpha():
    portfolio, factors = _synthetic()

    carhart = fit_factor_model(portfolio, factors, "carhart4")
    capm = fit_factor_model(portfolio, factors, "capm")

    assert set(capm.loadings) == {"mkt_rf"}
    # About 0.8 * 0.0010 of daily momentum premium moves into the CAPM alpha.
    assert capm.alpha_daily > carhart.alpha_daily + 0.0002


def test_overlapping_holdings_shrink_the_alpha_t_stat():
    portfolio, factors = _synthetic()
    rng = np.random.default_rng(11)
    # A 20-day moving sum of shocks: the serial correlation 20-session holdings leave behind.
    overlap_noise = np.convolve(rng.normal(0.0, 0.001, len(portfolio) + 19), np.ones(20), "valid")
    portfolio = portfolio.assign(ret=portfolio["ret"] + overlap_noise)

    newey_west = fit_factor_model(portfolio, factors, "carhart4", hac_lags=20)
    white = fit_factor_model(portfolio, factors, "carhart4", hac_lags=0)

    assert newey_west.alpha_daily == white.alpha_daily
    assert abs(newey_west.alpha_t) < 0.6 * abs(white.alpha_t)


def test_fit_uses_only_days_with_factor_data():
    portfolio, factors = _synthetic()

    fit = fit_factor_model(portfolio, factors.iloc[:-20], "ff3", hac_lags=2)

    assert fit.n_days == 480
    assert fit.hac_lags == 2


def test_a_day_missing_one_factor_is_skipped():
    portfolio, factors = _synthetic()
    factors.iloc[10, factors.columns.get_loc("hml")] = np.nan

    fit = fit_factor_model(portfolio, factors, "ff3")

    assert fit.n_days == 499
    assert np.isfinite(fit.alpha_t)


def test_fit_orders_days_before_pairing_newey_west_lags():
    portfolio, factors = _synthetic()

    shuffled = fit_factor_model(portfolio.sample(frac=1, random_state=3), factors, "carhart4")

    assert shuffled.t_stats == pytest.approx(fit_factor_model(portfolio, factors, "carhart4").t_stats)


def test_a_zero_alpha_unit_beta_pick_stream_recovers_alpha_zero_and_beta_one():
    rng = np.random.default_rng(5)
    index = pd.bdate_range("2024-01-01", periods=500)
    factors = pd.DataFrame(
        {"mkt_rf": rng.normal(0.0004, 0.010, len(index)), "rf": 0.0001}, index=index
    )
    daily = factors["rf"] + factors["mkt_rf"] + rng.normal(0.0, 0.0005, len(index))
    close = 100 * (1 + daily).cumprod()
    # Half of each day's move happens overnight, as it does for the market: Close/Open - 1
    # on the entry day would catch only half of that day's beta.
    history = pd.DataFrame({"Open": close.shift(1) * (1 + daily / 2), "Close": close})
    # A new 5-session pick every session, so a fifth of each day's holdings just entered.
    holdings = [Holding("MKT", index[k].date(), index[k + 4].date()) for k in range(len(index) - 4)]

    portfolio = calendar_time_returns(holdings, {"MKT": history}, sessions=list(index.date))
    fit = fit_factor_model(portfolio, factors, "capm")

    assert fit.loadings["mkt_rf"] == pytest.approx(1.0, abs=0.01)
    assert fit.alpha_daily == pytest.approx(0.0, abs=0.0001)


def test_fit_needs_ten_more_days_than_regressors():
    portfolio, factors = _synthetic(15)

    # carhart4 has 5 regressors with the intercept: 15 days fit, 14 do not.
    assert fit_factor_model(portfolio, factors, "carhart4").n_days == 15
    with pytest.raises(ValueError):
        fit_factor_model(portfolio.iloc[:14], factors, "carhart4")


def _capm_inputs(ret, mkt) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.bdate_range("2024-01-01", periods=len(mkt))
    factors = pd.DataFrame({"mkt_rf": mkt, "rf": 0.0}, index=index)
    return pd.DataFrame({"ret": ret, "n_holdings": 1}, index=index), factors


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "ret, mkt",
    [
        # A factor that never moves duplicates the intercept.
        (np.random.default_rng(1).normal(0, 0.01, 60), np.full(60, 0.001)),
        # A portfolio that never moves leaves R² and every t-stat undefined.
        (np.zeros(60), np.random.default_rng(1).normal(0, 0.01, 60)),
        (np.full(60, 0.0123), np.random.default_rng(1).normal(0, 0.01, 60)),
        (np.full(60, 0.1), np.random.default_rng(1).normal(0, 0.01, 60)),
        (np.full(30, 0.0123), np.random.default_rng(1).normal(0, 0.01, 30)),
        (np.full(60, -0.0002), np.random.default_rng(1).normal(0, 0.01, 60)),
        (
            np.concatenate([[np.inf], np.random.default_rng(2).normal(0, 0.01, 59)]),
            np.random.default_rng(1).normal(0, 0.01, 60),
        ),
    ],
    ids=[
        "flat-factor",
        "flat-zero-portfolio",
        "flat-nonzero-portfolio",
        "flat-0.1-rounding",
        "flat-n30-rounding",
        "flat-rf-rounding",
        "infinite-return",
    ],
)
def test_a_degenerate_fit_raises_the_singular_error_callers_catch(ret, mkt):
    portfolio, factors = _capm_inputs(ret, mkt)

    with pytest.raises(np.linalg.LinAlgError):
        fit_factor_model(portfolio, factors, "capm")


def test_a_daily_alpha_below_minus_one_annualizes_to_a_total_loss():
    rng = np.random.default_rng(1)
    mkt = rng.normal(0, 0.01, 60)
    portfolio, factors = _capm_inputs(-2.5 + mkt + rng.normal(0, 0.001, 60), mkt)

    fit = fit_factor_model(portfolio, factors, "capm")

    assert fit.alpha_daily == pytest.approx(-2.5, abs=0.01)
    assert fit.alpha_annualized_pct == -100.0


def test_returns_after_entry_include_dividends_through_adj_close():
    # 3/4 is ex-dividend: Close drops 1% by the payout while Adj Close stays flat.
    history = pd.DataFrame(
        {"Open": [10.0, 11.0], "Close": [11.0, 10.89], "Adj Close": [10.89, 10.89]},
        index=pd.DatetimeIndex([pd.Timestamp(2026, 3, 3), pd.Timestamp(2026, 3, 4)]),
    )
    holdings = [Holding("DIV", date(2026, 3, 3), date(2026, 3, 4))]

    portfolio = calendar_time_returns(holdings, {"DIV": history}, sessions=SESSIONS)

    # Close alone would read the payout as a 1% loss.
    assert portfolio["ret"].tolist() == pytest.approx([0.0])


def test_a_history_without_adjusted_values_uses_close():
    # Each open gaps up from the prior close, so Close/Open - 1 would not be +10%.
    bars = _history({3: (10.0, 11.0), 4: (11.5, 12.1), 5: (12.5, 13.31)})
    histories = {
        # The price cache returns a symbol whose adj_close is all NULL as a column of None.
        "NONE": bars.assign(**{"Adj Close": None}),
        "PART": bars.assign(**{"Adj Close": [11.0, None, 13.31]}),
    }
    holdings = [Holding(symbol, date(2026, 3, 3), date(2026, 3, 5)) for symbol in histories]

    portfolio = calendar_time_returns(holdings, histories, sessions=SESSIONS)

    # NONE earns +10% a day close to close. PART's 3/4 gap still ends it at the entry day.
    assert portfolio["ret"].tolist() == pytest.approx([0.10, 0.10])
    assert portfolio["n_holdings"].tolist() == [1, 1]


def test_ff3_and_carhart_use_the_three_factor_smb():
    portfolio, factors = _synthetic()

    assert set(fit_factor_model(portfolio, factors, "ff3").loadings) == {"mkt_rf", "smb3", "hml"}
    assert set(fit_factor_model(portfolio, factors, "carhart4").loadings) == {
        "mkt_rf", "smb3", "hml", "mom"
    }
    assert "smb" in fit_factor_model(portfolio, factors, "ff5_mom").loadings


def _fixed_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """40 days of patterned factors and serially correlated residuals, no RNG."""
    i = np.arange(40)
    index = pd.bdate_range("2025-01-01", periods=40)
    mkt = ((i * 7) % 11 - 5) / 1000
    mom = ((i * 5) % 9 - 4) / 2000
    shock = ((i * 3) % 7 - 3) / 2000
    noise = shock + 0.8 * np.concatenate([[0.0], shock[:-1]])
    factors = pd.DataFrame({"mkt_rf": mkt, "mom": mom, "rf": 0.0001}, index=index)
    ret = 0.0003 + 1.1 * mkt + 0.4 * mom + 0.0001 + noise
    return pd.DataFrame({"ret": ret, "n_holdings": 5}, index=index), factors


def test_newey_west_t_stats_match_an_independent_hac_computation(monkeypatch):
    portfolio, factors = _fixed_fixture()
    monkeypatch.setitem(FACTOR_MODELS, "mkt_mom", ("mkt_rf", "mom"))

    fit = fit_factor_model(portfolio, factors, "mkt_mom", hac_lags=3)

    # statsmodels 0.14.6 OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": 3,
    # "use_correction": False}) on the same data, computed outside the repo.
    assert fit.alpha_t == pytest.approx(2.198856099436389, rel=1e-9)
    assert fit.t_stats["mkt_rf"] == pytest.approx(23.17672266047837, rel=1e-9)
    assert fit.t_stats["mom"] == pytest.approx(3.6517310089543535, rel=1e-9)
    assert fit.r_squared == pytest.approx(0.9393995215548193, rel=1e-9)


def test_a_pick_whose_window_is_still_open_is_held_through_the_last_session():
    from types import SimpleNamespace

    from app.services.factor_attribution_service import held_picks

    def pick(symbol, exits, suppressed=frozenset(), entry_at=date(2026, 3, 2), entry_price=10.0):
        return SimpleNamespace(
            raw=SimpleNamespace(symbol=symbol),
            entry_at=entry_at,
            entry_price=entry_price,
            exits=exits,
            suppressed=suppressed,
        )

    events = [
        pick("CLOSED", {5: date(2026, 3, 6)}),
        pick("OPEN", {}),
        pick("REPEAT", {}, suppressed=frozenset({5})),
        pick("UNPRICED", {5: date(2026, 3, 6)}, entry_at=None, entry_price=None),
        # The evaluator keeps entry_at but no entry_price when the entry Open is not positive.
        pick("ZERO_OPEN", {}, entry_price=None),
    ]

    holdings = held_picks(events, horizon=5, last_session=date(2026, 3, 4))

    assert holdings == [
        Holding("CLOSED", date(2026, 3, 2), date(2026, 3, 6)),
        Holding("OPEN", date(2026, 3, 2), date(2026, 3, 4)),
    ]


def test_picks_start_where_the_price_read_still_covers_them(monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace

    from app.schemas.validation import ValidationSourceKind
    from app.services import factor_attribution_service as service
    from app.services.price_cache_service import PERIOD_DAYS
    from app.services.validation_service import EXTENSION_LOOKBEHIND, RawValidationEvent

    through = date(2026, 11, 27)
    seen = {}

    class Source:
        def collect(self, db, *, cutoff_date, market, until_date):
            seen["cutoff"] = cutoff_date
            event = RawValidationEvent("AAA", ValidationSourceKind.REPLAY_PICK, "1", through, {})
            return [event], []

    def read(symbols, *, period, minimum_rows):
        seen["period"] = period
        return {}

    calendar = SimpleNamespace(
        trading_days=lambda market, start, end: list(pd.bdate_range(start, end).date),
    )
    monkeypatch.setitem(service.FACTOR_SOURCES, ValidationSourceKind.REPLAY_PICK, Source)

    service.collect_portfolio(
        None,
        calendar,
        SimpleNamespace(get_many_cached_only=read),
        ValidationSourceKind.REPLAY_PICK,
        "US",
        20,
        through,
    )

    # The earliest pick, overlap lookbehind included, sits inside the 5y read, not past 2y.
    read_days = timedelta(days=PERIOD_DAYS[seen["period"]])
    assert seen["cutoff"] >= through - read_days
    assert seen["cutoff"] + EXTENSION_LOOKBEHIND < through - timedelta(days=PERIOD_DAYS["2y"])


def test_a_pick_before_the_cutoff_still_suppresses_a_repeat_at_the_cutoff(monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace

    from app.schemas.validation import ValidationSourceKind
    from app.services import factor_attribution_service as service
    from app.services.validation_service import RawValidationEvent

    through = date(2026, 11, 27)
    cutoff = through - service.PICK_WINDOW
    days = pd.bdate_range(cutoff - timedelta(days=120), through)
    bars = pd.DataFrame(
        {"Open": 10.0, "High": 10.5, "Low": 9.5, "Close": 10.0, "Adj Close": 10.0, "Volume": 1e6},
        index=days,
    )
    picks = [
        RawValidationEvent("AAA", ValidationSourceKind.REPLAY_PICK, "early", cutoff - timedelta(days=7), {}),
        RawValidationEvent("AAA", ValidationSourceKind.REPLAY_PICK, "repeat", cutoff + timedelta(days=1), {}),
    ]

    class Source:
        def collect(self, db, *, cutoff_date, market, until_date):
            return [pick for pick in picks if cutoff_date <= pick.event_at <= until_date], []

    calendar = SimpleNamespace(
        trading_days=lambda market, start, end: list(pd.bdate_range(start, end).date),
    )
    monkeypatch.setitem(service.FACTOR_SOURCES, ValidationSourceKind.REPLAY_PICK, Source)

    portfolio = service.collect_portfolio(
        None,
        calendar,
        SimpleNamespace(get_many_cached_only=lambda symbols, **_: {"AAA": bars}),
        ValidationSourceKind.REPLAY_PICK,
        "US",
        20,
        through,
    )

    # The early pick enters before the cutoff and is not held; its open 20-session window
    # suppresses the repeat, as on the validation page.
    assert portfolio.empty

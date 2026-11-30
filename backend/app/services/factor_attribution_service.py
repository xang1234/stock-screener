"""Factor attribution of a source's stored picks against the market's daily factors.

Every stored pick counted at one validation horizon is held from its entry session's close to
its exit session's close, or through the last completed session while its window is open.
The held picks' daily returns average into a calendar-time portfolio, and its excess return
is regressed on each model in FACTOR_MODELS. Picks come from the five years the price cache
keeps. Returns are not stopped out.

Mid-session: prices are cache-only reads through the market's last completed session, so a
partial bar is never used and no price fetch is triggered. The cut-off is fixed at the start,
so a close during the call changes nothing. Factors are read from the database; only the
weekly Celery task downloads them.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.analysis.factor_attribution import (
    FACTOR_MODELS,
    Holding,
    calendar_time_returns,
    fit_factor_model,
)
from app.schemas.validation import (
    FactorAttributionResponse,
    FactorAttributionStatus,
    FactorFitSummary,
    FactorGrowth,
    ValidationSourceKind,
)
from app.services import factor_returns_service
from app.services.market_calendar_service import CalendarCoverageExpired
from app.services.price_cache_service import PERIOD_DAYS
from app.services.validation_service import (
    EXTENSION_LOOKBEHIND,
    HORIZONS,
    PRICE_CACHE_PERIOD,
    CachedPriceSource,
    PriceOutcomeCalculator,
    RawValidationEvent,
    ReplayPickValidationSource,
    ScanPickValidationSource,
    _normalize_price_history,
    mark_overlapping_windows,
)

FACTOR_SOURCES = {
    ValidationSourceKind.SCAN_PICK: ScanPickValidationSource,
    ValidationSourceKind.REPLAY_PICK: ReplayPickValidationSource,
}
# A one-session hold enters and exits on one close, so it earns no close-to-close return.
ATTRIBUTION_HORIZONS = tuple(horizon for horizon in HORIZONS if horizon > 1)
# Picks start late enough that the 50 sessions before each one fall inside the validation
# page's price read too, so no pick drops out for lack of bars.
PICK_WINDOW = timedelta(days=PERIOD_DAYS[PRICE_CACHE_PERIOD]) - EXTENSION_LOOKBEHIND
# Above every model's regressor count plus MIN_SPARE_OBSERVATIONS, so no fit can raise.
MIN_FIT_DAYS = 30
# Keyed by source, market, horizon, last completed session and a hash of the factor values,
# so a revision invalidates it. A fresh read takes 3-7 s. Entries expire after RESULT_TTL_SECONDS,
# which bounds how long a failed price read or a bar the close refresh replaces can stick.
# ponytail: per process, cleared at 64 entries; Redis if workers multiply.
RESULT_TTL_SECONDS = 30 * 60
_RESULTS: dict[tuple, tuple[float, FactorAttributionResponse]] = {}
# ponytail: one global lock, so misses on different keys wait for each other too; per-key locks
# if that ever matters.
_MISS_LOCK = threading.Lock()
CACHED_STATUSES = frozenset({FactorAttributionStatus.OK, FactorAttributionStatus.INSUFFICIENT_OVERLAP})


def factor_attribution(
    db: Session,
    calendar,
    price_cache,
    *,
    source_kind: ValidationSourceKind,
    market: str,
    horizon: int,
    factors: pd.DataFrame | None = None,
) -> FactorAttributionResponse:
    """Fit every factor model over all of the source's stored picks; ``factors`` defaults to
    the stored ones.

    A result is reused for up to RESULT_TTL_SECONDS while the completed session and the
    factor values stay the same, so picks or prices stored meanwhile show within that time.
    """
    if market not in factor_returns_service.FACTOR_FILES:
        return FactorAttributionResponse(status=FactorAttributionStatus.UNSUPPORTED_MARKET)
    if source_kind not in FACTOR_SOURCES:
        return FactorAttributionResponse(status=FactorAttributionStatus.UNSUPPORTED_SOURCE)
    if factors is None:
        factors = factor_returns_service.load(db, market)
    if factors.empty:
        return FactorAttributionResponse(status=FactorAttributionStatus.NO_FACTOR_DATA)

    try:
        through = calendar.last_completed_trading_day(market)
    except CalendarCoverageExpired as exc:
        through = exc.verified_through
    key = (source_kind, market, horizon, through, int(pd.util.hash_pandas_object(factors).sum()))
    if (cached := _cached(key)) is not None:
        return cached
    # Hand the request's connection back before waiting, so waiters never hold pool slots the
    # lock holder's price read needs.
    db.rollback()
    # Checked again under the lock, so a request that waited reuses the first one's result.
    with _MISS_LOCK:
        if (cached := _cached(key)) is not None:
            return cached
        portfolio = collect_portfolio(db, calendar, price_cache, source_kind, market, horizon, through)
        result = fit_portfolio(portfolio, factors)
        # Only results a failed or partial price read cannot produce are kept: a read that
        # times out returns no frames, which looks like no_picks or a degenerate fit.
        if result.status in CACHED_STATUSES:
            if len(_RESULTS) >= 64:
                _RESULTS.clear()
            _RESULTS[key] = (time.monotonic(), result)
    return result


def _cached(key: tuple) -> FactorAttributionResponse | None:
    cached = _RESULTS.get(key)
    if cached is not None and time.monotonic() - cached[0] < RESULT_TTL_SECONDS:
        return cached[1]
    return None


def fit_portfolio(
    portfolio: pd.DataFrame, factors: pd.DataFrame, models: tuple[str, ...] = tuple(FACTOR_MODELS)
) -> FactorAttributionResponse:
    """The fit of each of ``models`` and the growth of 1.0 over the fit days; ``factors`` holds
    their factors and ``rf``."""
    factors_through = factors.index[-1]
    if portfolio.empty:
        return FactorAttributionResponse(
            status=FactorAttributionStatus.NO_PICKS, factors_through=factors_through.date().isoformat()
        )
    covered = portfolio[["ret"]].join(factors, how="inner").dropna().sort_index()
    growth = None
    if len(covered) < MIN_FIT_DAYS:
        status, fits = FactorAttributionStatus.INSUFFICIENT_OVERLAP, []
    elif (fits := _fit_models(covered, models)) is None or not np.isfinite(
        [*(picks := _growth(covered["ret"])), *(market := _growth(covered["mkt_rf"] + covered["rf"])),
         *(value for fit in fits for value in fit.expected)]
    ).all():
        # A growth series compounding past a float has no JSON form, like a non-finite fit.
        status, fits = FactorAttributionStatus.DEGENERATE_FIT, []
    else:
        status = FactorAttributionStatus.OK
        growth = FactorGrowth(dates=[day.date().isoformat() for day in covered.index], picks=picks, market=market)
    return FactorAttributionResponse(
        status=status,
        factors_through=factors_through.date().isoformat(),
        start=portfolio.index[0].date().isoformat() if len(portfolio) else None,
        end=portfolio.index[-1].date().isoformat() if len(portfolio) else None,
        n_days=len(portfolio),
        avg_holdings=round(float(portfolio["n_holdings"].mean()), 1) if len(portfolio) else None,
        days_after_factors=int((portfolio.index > factors_through).sum()),
        fit_days=len(covered),
        fits=fits,
        growth=growth,
    )


def _growth(daily: pd.Series) -> list[float]:
    """Growth of 1.0 compounding ``daily``, to 4 decimals."""
    return np.round((1 + daily).cumprod().to_numpy(), 4).tolist()


def _fit_models(covered: pd.DataFrame, models: tuple[str, ...]) -> list[FactorFitSummary] | None:
    """Each model's fit with its expected growth, all over the ``covered`` days the growth series
    draws, or None when one is singular or not finite, as a flat portfolio's is."""
    try:
        fits = [fit_factor_model(covered, covered, model) for model in models]
    except np.linalg.LinAlgError:
        return None
    numbers = [
        value
        for fit in fits
        for value in (fit.alpha_daily, fit.alpha_annualized_pct, fit.alpha_t, fit.r_squared,
                      *fit.loadings.values(), *fit.t_stats.values())
    ]
    if not np.isfinite(numbers).all():
        return None
    return [
        FactorFitSummary(
            **asdict(fit),
            expected=_growth(covered["rf"] + covered[list(fit.loadings)].dot(pd.Series(fit.loadings))),
        )
        for fit in fits
    ]


def collect_portfolio(
    db: Session,
    calendar,
    price_cache,
    source_kind: ValidationSourceKind,
    market: str,
    horizon: int,
    through: date,
) -> pd.DataFrame:
    """Calendar-time returns through ``through`` of the picks counted at ``horizon``, as the
    validation page counts them."""
    cutoff = through - PICK_WINDOW
    # Picks up to EXTENSION_LOOKBEHIND (longer than the longest horizon) before the cutoff only
    # feed overlap suppression, so a pick at the cutoff is suppressed as the validation page does.
    events, _ = FACTOR_SOURCES[source_kind]().collect(
        db, cutoff_date=cutoff - EXTENSION_LOOKBEHIND, market=market, until_date=through
    )
    if not events:
        return calendar_time_returns([], {}, sessions=[])
    sessions = calendar.trading_days(
        market, min(event.event_at for event in events) - EXTENSION_LOOKBEHIND, through
    )
    frames = price_cache.get_many_cached_only(
        sorted({event.symbol for event in events}), period=PRICE_CACHE_PERIOD, minimum_rows=1
    )
    return portfolio_returns(events, sessions, frames, horizon=horizon, cutoff=cutoff, through=through)


def portfolio_returns(
    events: list[RawValidationEvent],
    sessions: list[date],
    frames: dict[str, pd.DataFrame | None],
    *,
    horizon: int,
    cutoff: date,
    through: date,
) -> pd.DataFrame:
    """Calendar-time returns of the ``events`` entered from ``cutoff`` on and counted at
    ``horizon``; earlier events only suppress overlapping later ones."""
    # One read serves the evaluation and the returns, so both see the same bars.
    cached = SimpleNamespace(get_many_cached_only=lambda *_args, **_kwargs: frames)
    evaluated, _ = PriceOutcomeCalculator(cached).evaluate_many(events, sessions=sessions)
    counted = [
        event
        for event in mark_overlapping_windows(evaluated)
        if event.entry_at is not None and event.entry_at >= cutoff
    ]
    holdings = held_picks(counted, horizon, sessions[-1])
    histories = {
        symbol: history
        for symbol, frame in frames.items()
        if (history := _normalize_price_history(frame, through)) is not None
    }
    return calendar_time_returns(holdings, histories, sessions=sessions)


MAX_BENCHMARK_DAILY_MOVE = 0.5


class MissingBenchmark(RuntimeError):
    """The local market's benchmark has no adjusted close to regress on."""


def local_market_factors(prices: CachedPriceSource, benchmark: str, sessions: list[date]) -> pd.DataFrame:
    """``benchmark``'s close-to-close return with dividends as ``mkt_rf`` on each session that
    has its bar and the one before. A non-finite or non-positive close is a missing bar, as on
    the portfolio side. Sessions with no return are left out, so the last row is the
    benchmark's last day and fit_portfolio counts the portfolio days after it."""
    frame = prices.get_many_cached_only([benchmark], period=PRICE_CACHE_PERIOD, minimum_rows=1).get(benchmark)
    closes = (pd.DataFrame() if frame is None else frame).get("Adj Close", pd.Series(dtype=float)).astype(float)
    closes = closes.reindex(pd.DatetimeIndex(sessions))
    market = closes.where(np.isfinite(closes) & (closes > 0)).pct_change(fill_method=None)
    # A broad-market ETF never moves this far in a session; the worst real index day on record
    # (HSI, 1987-10-26) was -33%. A bigger move is a provider glitch, such as Yahoo adjusting
    # 1306.T's 2026-03-30 10:1 split twice (-90%, then +948%), so it is left out.
    market = market[market.abs() <= MAX_BENCHMARK_DAILY_MOVE]
    if market.empty:
        raise MissingBenchmark(f"{benchmark} has no adjusted closes in stock_prices over {len(sessions)} sessions")
    # ponytail: rf=0 biases alpha by about (1-beta)*rf, measured <=0.5 pt/yr on US against an
    # alpha SE of 12-21 pt/yr. A per-market risk-free rate is the upgrade.
    return pd.DataFrame({"mkt_rf": market, "rf": 0.0})


def held_picks(events, horizon: int, last_session: date) -> list[Holding]:
    """Picks the validation page entered and counts at ``horizon``; an open window is held
    through ``last_session``."""
    return [
        Holding(event.raw.symbol, event.entry_at, event.exits.get(horizon, last_session))
        for event in events
        if event.entry_price is not None and horizon not in event.suppressed
    ]

"""Factor attribution of a source's stored picks against the market's daily factors.

Every stored pick counted at one validation horizon is held from its entry session's open to
its exit session's close, or through the last completed session while its window is open.
The held picks' daily returns average into a calendar-time portfolio, and its excess return
is regressed on each model in FACTOR_MODELS. Returns are not stopped out.

Mid-session: prices are cache-only reads through the market's last completed session, so a
partial bar is never used and no price fetch is triggered. The cut-off is fixed at the start,
so a close during the call changes nothing. Factors are read from the database; only the
weekly Celery task downloads them.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from types import SimpleNamespace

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
    ValidationSourceKind,
)
from app.services import factor_returns_service
from app.services.market_calendar_service import CalendarCoverageExpired
from app.services.validation_service import (
    EXTENSION_LOOKBEHIND,
    PRICE_CACHE_PERIOD,
    PriceOutcomeCalculator,
    ReplayPickValidationSource,
    ScanPickValidationSource,
    _normalize_price_history,
    mark_overlapping_windows,
)

FACTOR_SOURCES = {
    ValidationSourceKind.SCAN_PICK: ScanPickValidationSource,
    ValidationSourceKind.REPLAY_PICK: ReplayPickValidationSource,
}
# Above every model's regressor count plus MIN_SPARE_OBSERVATIONS, so no fit can raise.
MIN_FIT_DAYS = 30
# Keyed by source, market, horizon, last completed session and factors_through. A fresh
# read takes 3-7 s. ponytail: per process, cleared at 64 entries; Redis if workers multiply.
_RESULTS: dict[tuple, FactorAttributionResponse] = {}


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

    A result is reused until the market completes another session or the factors reach a
    later day. Replay picks backfilled meanwhile, or prices the after-close refresh lands
    after the first call of a session, show from the next session on.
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
    factors_through = factors.index[-1]
    key = (source_kind, market, horizon, through, factors_through)
    result = _RESULTS.get(key)
    if result is None:
        portfolio = collect_portfolio(db, calendar, price_cache, source_kind, market, horizon, through)
        result = _fit(portfolio, factors)
        if len(_RESULTS) >= 64:
            _RESULTS.clear()
        _RESULTS[key] = result
    return result


def _fit(portfolio: pd.DataFrame, factors: pd.DataFrame) -> FactorAttributionResponse:
    factors_through = factors.index[-1]
    fully_covered_days = len(portfolio[["ret"]].join(factors, how="inner").dropna())
    fits = (
        [FactorFitSummary(**asdict(fit_factor_model(portfolio, factors, model))) for model in FACTOR_MODELS]
        if fully_covered_days >= MIN_FIT_DAYS
        else []
    )
    return FactorAttributionResponse(
        status=FactorAttributionStatus.OK if fits else FactorAttributionStatus.INSUFFICIENT_OVERLAP,
        factors_through=factors_through.date().isoformat(),
        start=portfolio.index[0].date().isoformat() if len(portfolio) else None,
        end=portfolio.index[-1].date().isoformat() if len(portfolio) else None,
        n_days=len(portfolio),
        avg_holdings=round(float(portfolio["n_holdings"].mean()), 1) if len(portfolio) else None,
        days_after_factors=int((portfolio.index > factors_through).sum()),
        fits=fits,
    )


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
    events, _ = FACTOR_SOURCES[source_kind]().collect(
        db, cutoff_date=date.min, market=market, until_date=through
    )
    if not events:
        return calendar_time_returns([], {}, sessions=[])
    sessions = calendar.trading_days(
        market, min(event.event_at for event in events) - EXTENSION_LOOKBEHIND, through
    )
    frames = price_cache.get_many_cached_only(
        sorted({event.symbol for event in events}), period=PRICE_CACHE_PERIOD, minimum_rows=1
    )
    # One read serves the evaluation and the returns, so both see the same bars.
    cached = SimpleNamespace(get_many_cached_only=lambda *_args, **_kwargs: frames)
    evaluated, _ = PriceOutcomeCalculator(cached).evaluate_many(events, sessions=sessions)
    holdings = held_picks(mark_overlapping_windows(evaluated), horizon, sessions[-1])
    histories = {
        symbol: history
        for symbol, frame in frames.items()
        if (history := _normalize_price_history(frame, through)) is not None
    }
    return calendar_time_returns(holdings, histories, sessions=sessions)


def held_picks(events, horizon: int, last_session: date) -> list[Holding]:
    """Picks counted at ``horizon``; an open window is held through ``last_session``."""
    return [
        Holding(event.raw.symbol, event.entry_at, event.exits.get(horizon, last_session))
        for event in events
        if event.entry_at is not None and horizon not in event.suppressed
    ]

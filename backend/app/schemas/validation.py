"""Schemas for deterministic signal validation responses."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ValidationSourceKind(str, Enum):
    """Supported validation signal sources."""

    SCAN_PICK = "scan_pick"
    THEME_ALERT = "theme_alert"
    REPLAY_PICK = "replay_pick"


class ValidationFreshness(BaseModel):
    """Freshness metadata for validation responses."""

    latest_feature_as_of_date: str | None = None
    latest_theme_alert_at: str | None = None
    latest_replay_as_of_date: str | None = None
    price_cache_period: str = "2y"


class ValidationHorizonSummary(BaseModel):
    """Aggregate stats for one validation horizon."""

    horizon_sessions: int
    sample_size: int
    positive_rate: float | None = None
    avg_return_pct: float | None = None
    median_return_pct: float | None = None
    avg_mfe_pct: float | None = None
    avg_mae_pct: float | None = None
    avg_excess_return_pct: float | None = None
    median_excess_return_pct: float | None = None
    # Events with a benchmark bar on both dates; the excess figures average over these.
    excess_sample_size: int = 0
    avg_stopped_return_pct: float | None = None
    median_stopped_return_pct: float | None = None
    # Share of the sample whose stop triggered within the horizon.
    stopped_out_rate: float | None = None
    # Closed windows the cache cannot score: no history, a missing session or no entry price.
    skipped_missing_history: int = 0
    # Windows whose last session falls after the last completed one.
    pending_windows: int = 0
    suppressed_overlapping: int = 0
    # Closed windows' entry sessions, each weighted by how many picks it holds.
    effective_dates: float = 0.0
    # Under 20 closed windows or 5 effective dates: too few to read as a result.
    thin: bool = True


class ValidationEvent(BaseModel):
    """One validation event with computed outcomes."""

    source_kind: ValidationSourceKind
    source_ref: str
    event_at: str
    entry_at: str | None = None
    entry_price: float | None = None
    return_1s_pct: float | None = None
    return_5s_pct: float | None = None
    return_20s_pct: float | None = None
    return_60s_pct: float | None = None
    mfe_5s_pct: float | None = None
    mae_5s_pct: float | None = None
    excess_return_1s_pct: float | None = None
    excess_return_5s_pct: float | None = None
    # False for a repeat inside an earlier counted event's 5-session window.
    counted: bool = True
    # The horizons whose summaries count this event; a repeat at one horizon can count at another.
    counted_horizons: list[int]
    attributes: dict[str, Any]


class ValidationGroup(BaseModel):
    """Horizon stats for the events sharing one value of one dimension, such as Stage 2."""

    dimension: str
    label: str
    value: str
    horizons: list[ValidationHorizonSummary]
    # The overview's recent window over this group's events.
    recent: ValidationHorizonSummary | None = None


class ValidationRecentWindow(BaseModel):
    """The ``horizon_sessions`` outcomes of events entered on the last ``sessions`` sessions
    whose window has closed by the market calendar. Each outcome's status follows
    ``summarize_horizon``, so a pick whose prices haven't caught up still counts as pending."""

    horizon_sessions: int
    sessions: int
    entries_from: str | None
    entries_through: str | None
    summary: ValidationHorizonSummary


class ValidationSourceBreakdown(BaseModel):
    """Per-source validation section used by symbol responses."""

    source_kind: ValidationSourceKind
    horizons: list[ValidationHorizonSummary]
    recent_events: list[ValidationEvent]
    degraded_reasons: list[str]


class ValidationOverviewResponse(BaseModel):
    """Aggregate validation payload for the overview page."""

    source_kind: ValidationSourceKind
    lookback_days: int
    market: str
    benchmark_symbol: str | None = None
    stop_loss_pct: float
    horizons: list[ValidationHorizonSummary]
    # None when the market calendar holds too few sessions for the window.
    recent: ValidationRecentWindow | None = None
    recent_events: list[ValidationEvent]
    groups: list[ValidationGroup]
    freshness: ValidationFreshness
    degraded_reasons: list[str]


class FactorAttributionStatus(str, Enum):
    """``ok`` when every factor model fit; each other value names why none did."""

    OK = "ok"
    UNSUPPORTED_MARKET = "unsupported_market"
    UNSUPPORTED_SOURCE = "unsupported_source"
    NO_FACTOR_DATA = "no_factor_data"
    NO_PICKS = "no_picks"
    INSUFFICIENT_OVERLAP = "insufficient_overlap"
    # Enough days, but a fit came out singular or not finite, e.g. a portfolio that never moves.
    DEGENERATE_FIT = "degenerate_fit"


class FactorFitSummary(BaseModel):
    """One factor model's OLS fit, with Newey-West t-stats and alpha compounded to a year."""

    model: str
    alpha_daily: float
    alpha_annualized_pct: float
    alpha_t: float
    loadings: dict[str, float]
    t_stats: dict[str, float]
    r_squared: float
    n_days: int
    hac_lags: int
    # The model's predicted growth of 1.0 over FactorAttributionResponse.growth.dates: each day
    # compounds rf plus the loadings times the factors, with no alpha.
    expected: list[float] = []


class FactorGrowth(BaseModel):
    """Growth of 1.0 over the fit days, in order: the picks' portfolio and the market (mkt_rf + rf)."""

    # The card draws from the first day, so a series with none is broken.
    dates: list[str] = Field(min_length=1)
    picks: list[float]
    market: list[float]


class FactorAttributionResponse(BaseModel):
    """Calendar-time factor attribution of one source's stored picks at one horizon."""

    status: FactorAttributionStatus
    factors_through: str | None = None
    start: str | None = None
    end: str | None = None
    # Portfolio days, including the days_after_factors that no fit can use.
    n_days: int = 0
    avg_holdings: float | None = None
    days_after_factors: int = 0
    # Portfolio days with every factor present; a fit needs MIN_FIT_DAYS of them.
    fit_days: int = 0
    # One per factor model when status is ok, else empty.
    fits: list[FactorFitSummary] = []
    # Present when status is ok; files written before it have none.
    growth: FactorGrowth | None = None

    @model_validator(mode="after")
    def _one_value_per_date(self) -> FactorAttributionResponse:
        if self.growth is not None:
            days = len(self.growth.dates)
            series = [self.growth.picks, self.growth.market, *(fit.expected for fit in self.fits)]
            if any(len(values) != days for values in series):
                raise ValueError("every growth series needs one value per date")
        return self


class StockValidationResponse(BaseModel):
    """Validation payload for one symbol across all supported sources."""

    symbol: str
    lookback_days: int
    stop_loss_pct: float
    source_breakdown: list[ValidationSourceBreakdown]
    recent_events: list[ValidationEvent]
    freshness: ValidationFreshness
    degraded_reasons: list[str]

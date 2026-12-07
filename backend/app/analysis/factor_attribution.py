"""Calendar-time factor attribution: do picks earn alpha beyond the Fama-French factors?

Each day's portfolio return is the equal-weight mean of the daily returns of the picks
held that day. Its excess over the risk-free rate is regressed on Ken French daily
factors, with Newey-West standard errors since holdings overlap across days. Returns are
close to close, like the factors': a pick earns from the session after its entry through its
exit session, or until its first missing bar, whichever comes first.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

# smb3 is the three-factor file's SMB, built from size/B-M sorts only. The five-factor smb
# also averages the size spreads of the profitability and investment sorts.
FACTOR_MODELS: dict[str, tuple[str, ...]] = {
    "capm": ("mkt_rf",),
    "ff3": ("mkt_rf", "smb3", "hml"),
    "carhart4": ("mkt_rf", "smb3", "hml", "mom"),
    "ff5_mom": ("mkt_rf", "smb", "hml", "rmw", "cma", "mom"),
}

TRADING_DAYS_PER_YEAR = 252
# Regressions need this many observations beyond their regressor count.
MIN_SPARE_OBSERVATIONS = 10
_MISSING_CODES = (-99.99, -999.0)
# Built once: as .get() defaults they would be built for every symbol, costing more than the returns.
_NO_HISTORY = pd.DataFrame(columns=["Close"])
_NO_PRICES = pd.Series(dtype=float)


@dataclass(frozen=True)
class Holding:
    """One counted pick held from the entry session's close to the exit session's close."""

    symbol: str
    entry_at: date
    exit_at: date


@dataclass(frozen=True)
class FactorFit:
    model: str
    alpha_daily: float
    alpha_annualized_pct: float
    alpha_t: float
    loadings: dict[str, float]
    t_stats: dict[str, float]
    r_squared: float
    n_days: int
    hac_lags: int


def calendar_time_returns(
    holdings: Sequence[Holding],
    histories: Mapping[str, pd.DataFrame],
    *,
    sessions: Sequence[date],
) -> pd.DataFrame:
    """Daily equal-weight portfolio returns over the market's ``sessions``.

    A holding earns AdjClose_t / AdjClose_t-1 - 1 on each session after its entry through
    its exit, so dividends count; a history with no ``Adj Close`` value uses Close. The entry
    session earns nothing: its open-to-close move would not match the close-to-close factors.
    A holding leaves the portfolio from the first held session its history lacks or prices at
    a non-finite or non-positive value, so no return ever spans a gap. Days with no holding
    are absent. Returns are not stopped out: a stop makes the payoff non-linear and biases
    the loadings.
    """
    calendar = pd.DatetimeIndex(sorted(sessions))
    # Running sums, not a column per holding: the scoreboard holds hundreds of thousands of picks.
    total = np.zeros(len(calendar))
    count = np.zeros(len(calendar), dtype=np.int64)
    aligned: dict[str, np.ndarray] = {}
    for holding in holdings:
        if (prices := aligned.get(holding.symbol)) is None:
            history = histories.get(holding.symbol, _NO_HISTORY)
            # Judged on the whole history, so a gap in a partly adjusted one stays a gap.
            has_adjusted = history.get("Adj Close", _NO_PRICES).notna().any()
            column = history["Adj Close" if has_adjusted else "Close"]
            prices = aligned[holding.symbol] = column.reindex(calendar).to_numpy(dtype=float)
        start = calendar.searchsorted(pd.Timestamp(holding.entry_at))
        held = prices[start : calendar.searchsorted(pd.Timestamp(holding.exit_at), side="right")]
        # A missing bar reads as NaN, so it ends the holding like a bad price does.
        held = held[np.logical_and.accumulate(np.isfinite(held) & (held > 0))]
        total[start + 1 : start + len(held)] += held[1:] / held[:-1] - 1.0
        count[start + 1 : start + len(held)] += 1

    days = count > 0
    return pd.DataFrame({"ret": total[days] / count[days], "n_holdings": count[days]}, index=calendar[days])


def fit_factor_model(
    portfolio: pd.DataFrame,
    factors: pd.DataFrame,
    model: str,
    hac_lags: int | None = None,
) -> FactorFit:
    """OLS of the portfolio's excess return on ``model``'s factors, with Newey-West t-stats.

    Raises ``np.linalg.LinAlgError`` for a degenerate fit: constant or collinear factors, an
    excess return that never moves, or a zero standard error.
    """
    names = FACTOR_MODELS[model]
    # Sorted, since the Newey-West lags pair each day with the days before it.
    data = portfolio[["ret"]].join(factors[[*names, "rf"]], how="inner").dropna().sort_index()
    n_days = len(data)
    n_regressors = len(names) + 1
    if n_days < n_regressors + MIN_SPARE_OBSERVATIONS:
        raise ValueError(
            f"{model} needs {n_regressors + MIN_SPARE_OBSERVATIONS} days with factor data,"
            f" got {n_days}"
        )

    y = (data["ret"] - data["rf"]).to_numpy()
    x = np.column_stack([np.ones(n_days), data[list(names)].to_numpy()])
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.ptp(y) == 0
        or np.linalg.matrix_rank(x) < n_regressors
    ):
        raise np.linalg.LinAlgError(f"{model} needs a varying excess return and independent factors")
    centered = y - y.mean()
    if not centered.any():
        raise np.linalg.LinAlgError(f"{model} needs a varying excess return and independent factors")
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    lags = int(4 * (n_days / 100) ** (2 / 9)) if hac_lags is None else hac_lags

    scores = x * resid[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        autocov = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (autocov + autocov.T)
    bread = np.linalg.inv(x.T @ x)
    variance = np.diag(bread @ meat @ bread)
    if not (variance > 0).all():
        raise np.linalg.LinAlgError(f"{model} has a zero standard error, so its t-stats are undefined")
    t = coef / np.sqrt(variance)

    return FactorFit(
        model=model,
        alpha_daily=float(coef[0]),
        # A daily alpha at or below -100% loses everything; a negative base would flip the sign.
        alpha_annualized_pct=float((max(1 + coef[0], 0.0) ** TRADING_DAYS_PER_YEAR - 1) * 100),
        alpha_t=float(t[0]),
        loadings=dict(zip(names, map(float, coef[1:]))),
        t_stats=dict(zip(names, map(float, t[1:]))),
        r_squared=float(1 - resid @ resid / (centered @ centered)),
        n_days=n_days,
        hac_lags=lags,
    )


def parse_ken_french_daily(text: str) -> pd.DataFrame:
    """The first data block of a Ken French daily factor CSV, in decimal returns.

    Columns are lowercased with ``-`` as ``_`` (``Mkt-RF`` is ``mkt_rf``); the missing-value
    codes -99.99 and -999 become NaN.
    """
    lines = iter(text.splitlines())
    header = next((line for line in lines if line.startswith(",")), None)
    if header is None:
        raise ValueError("no Ken French header row (a line starting with ',')")
    columns = [name.strip().lower().replace("-", "_") for name in header.split(",")[1:]]
    rows = [line.split(",") for line in itertools.takewhile(str.strip, lines)]
    values = np.array([[float(cell) for cell in row[1:]] for row in rows])
    values[np.isin(values, _MISSING_CODES)] = np.nan
    index = pd.to_datetime([row[0].strip() for row in rows], format="%Y%m%d")
    return pd.DataFrame(values / 100, index=index, columns=columns)

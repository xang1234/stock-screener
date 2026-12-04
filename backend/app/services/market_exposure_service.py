"""Market exposure ("when to be aggressive") computation.

A transparent, rules-based 0-100 recommended-exposure score for a market,
blended from inputs already in the DB:

  * index OHLCV (distribution days, market cycle, 50/200-DMA, trend)
  * market breadth (net 4% movers)
  * VIX (US only)

The rubric is intentionally a set of module-level constants — it is a tuning
problem, not an architecture one. Each score contribution is recorded in
``components`` so the UI can show *why* (vs IBD's black box).

Compute-once / store / read-many: the pipeline task calls ``compute_and_store``
daily; the Daily Snapshot payloads (live + static) call ``build_exposure_payload``.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd
from sqlalchemy import or_
from sqlalchemy.orm import Session

from ..domain.common.benchmarks import get_primary_benchmark_symbol
from ..domain.markets.market_cycle import CycleBar, CycleState, market_cycle
from ..domain.markets.registry import US_VIX_PRICE_SYMBOL
from ..models.market_breadth import MarketBreadth
from ..models.market_exposure import MarketExposure
from ..models.stock import StockPrice
from .benchmark_cache_service import BenchmarkFallbackPolicy
from .breadth.query import breadth_query

# --- Distribution day detection -------------------------------------------
DISTRIBUTION_LOOKBACK = 25       # rolling sessions
DISTRIBUTION_DOWN_THRESHOLD = 0.002  # index down >= 0.2%; volume > prior session

# --- Moving averages / trend ----------------------------------------------
MA_FAST = 50
MA_SLOW = 200

# --- Score rubric -----------------------------------------------------------
# Trend-led and continuous: the score is driven by how far the index sits above
# (or below) its 50/200-DMAs, so it tracks the index. Distribution days / VIX /
# breadth are bounded modifiers, not the primary gate. A couple of principled
# overlays keep the risk floor. Tuned + validated on SPY 2024-2026 (the new
# score correlates ~0.93 with the index's % distance above its 200-DMA).
TREND_BASE = 50.0               # neutral starting point

# Continuous distance-from-MA terms: points = (price/ma - 1) * GAIN, clamped.
DIST_200_GAIN = 250.0           # ~ +25 pts at 10% above the 200-DMA
DIST_200_CAP = 30.0
DIST_50_GAIN = 250.0
DIST_50_CAP = 12.0
MA_ALIGN_BONUS = 8.0            # +/- for 50-DMA above/below 200-DMA (golden/death cross)

# Distribution days: a DRAG above a baseline (the rolling-25 count sits ~5-6 on
# a normal index, so only the excess signals real institutional selling).
DIST_BASELINE = 3
DIST_DRAG_PER_DAY = 3.0
DIST_DRAG_MAX = 20.0

NET_4PCT_NEG_PENALTY = 6.0      # net 4% movers negative
VIX_ELEVATED = 20.0
VIX_ELEVATED_PENALTY = 8.0
VIX_HIGH = 30.0
VIX_HIGH_PENALTY = 10.0

# Principled risk overlays (hard ceilings — rare, not the main driver).
CAP_BELOW_200DMA = 50.0         # never "aggressive" below the 200-DMA
DIST_HEAVY = 8                  # genuinely heavy distribution
CAP_HEAVY_DISTRIBUTION = 45.0

FTD_FLOOR = 45.0                # an FTD in the last FTD_FLOOR_SESSIONS bars raises the floor
FTD_FLOOR_SESSIONS = 15
# The cycle runs over a fixed trailing window, so a date's state depends only on
# the bars before it and not on where the loaded frame starts. A daily run and a
# later backfill then agree whenever the frame holds this many sessions.
CYCLE_LOOKBACK_SESSIONS = 252

# --- Breadth context (shown beside the score, never a score input) ----------
# Index within 3% of its cycle high while under half the stocks sit above
# their 200-day, or new lows outnumber new highs.
DIVERGENCE_NEAR_HIGH_PCT = -3.0
DIVERGENCE_ABOVE_200_PCT = 50.0
_OFF_HIGH_TOLERANCE = 1e-9  # an exact 3% computes as -3.0000000000000027
# FTD quality counts new trend-template entries over this many sessions after it.
FTD_TEMPLATE_ENTRY_SESSIONS = 5

# --- History seeding (one-time, so the timeline renders on launch) ----------
EXPOSURE_HISTORY_MIN_ROWS = 60   # below this many stored rows -> seed history
EXPOSURE_BACKFILL_DAYS = 220     # trailing calendar days to seed (~150 sessions)
STRICT_BENCHMARK_HISTORY_INCOMPLETE = "strict_benchmark_history_incomplete"

# Stance bands, highest lower-bound first.
STANCE_BANDS = [
    (85.0, "Power Trend"),
    (65.0, "Confirmed Uptrend"),
    (50.0, "Uptrend Under Pressure"),
    (30.0, "Downtrend/Caution"),
    (0.0, "Correction — In Cash"),
]


def _f(value) -> Optional[float]:
    """Coerce a numpy/pandas scalar to a plain float, or None when missing."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return float(value)


def count_distribution_days(
    ohlcv_df: pd.DataFrame,
    lookback: int = DISTRIBUTION_LOOKBACK,
    down_threshold: float = DISTRIBUTION_DOWN_THRESHOLD,
) -> int:
    """Count distribution days in the trailing ``lookback`` window.

    A distribution day is a session where Close fell >= ``down_threshold`` vs
    the prior Close AND Volume exceeded the prior session's Volume. Pure
    function over an OHLCV DataFrame (columns Open/High/Low/Close/Volume).
    Returns 0 on empty/insufficient data.
    """
    if ohlcv_df is None or len(ohlcv_df) < 2:
        return 0
    pct = ohlcv_df["Close"].pct_change(fill_method=None)
    vol_up = ohlcv_df["Volume"] > ohlcv_df["Volume"].shift(1)
    mask = (pct <= -down_threshold) & vol_up
    return int(mask.tail(lookback).sum())


def _session_bars(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """One bar per session in date order, keeping the later bar for a repeated
    date, and only bars whose Close and Low are positive and finite.

    ``PriorVolume`` is the previous session's volume, taken before any bar is
    removed, so a bar after a removed one compares with the session that
    actually preceded it.
    """
    bars = ohlcv_df.sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    bars = bars.assign(PriorVolume=bars["Volume"].astype(float).shift(1))
    prices = bars[["Close", "Low"]]
    return bars[((prices > 0) & (prices < float("inf"))).all(axis=1)]


def compute_trend(ohlcv_df: pd.DataFrame) -> dict:
    """Return {price, ma50, ma200, trend} from the index OHLCV.

    MAs are None when there is insufficient history (<200 rows for the slow MA),
    in which case the MA-based score caps are skipped (neutral).
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return {"price": None, "ma50": None, "ma200": None, "trend": None}
    close = ohlcv_df["Close"]
    price = _f(close.iloc[-1])
    ma50 = _f(close.rolling(MA_FAST).mean().iloc[-1]) if len(close) >= MA_FAST else None
    ma200 = _f(close.rolling(MA_SLOW).mean().iloc[-1]) if len(close) >= MA_SLOW else None

    trend = "neutral"
    if None not in (price, ma50, ma200):
        if price > ma50 > ma200:
            trend = "bullish"
        elif price < ma50 < ma200:
            trend = "bearish"
    return {"price": price, "ma50": ma50, "ma200": ma200, "trend": trend}


def _score(trend: dict, dist_count: int, ftd: bool,
           vix: Optional[float], net_4pct: Optional[int]) -> tuple[float, dict]:
    """Blend inputs into a 0-100 score. Returns (score, components).

    Trend-led: a continuous core from the index's distance above/below its
    50/200-DMAs (so the score tracks the index), then bounded modifiers
    (distribution drag, VIX, breadth), then principled risk overlays and the
    FTD floor. Every contribution is recorded in ``components`` for the
    transparent "why". MAs are None when history is short (<200 rows for the
    slow MA); those terms are skipped, leaving a neutral core.
    """
    price, ma50, ma200 = trend.get("price"), trend.get("ma50"), trend.get("ma200")
    core = TREND_BASE
    components: dict = {"base": TREND_BASE}

    # Trend core — continuous distance from the moving averages (tracks the index)
    if price is not None and ma200:
        d200 = max(-DIST_200_CAP, min(DIST_200_CAP, (price / ma200 - 1) * DIST_200_GAIN))
        core += d200
        components["dist_from_200dma"] = round(d200, 1)
    if price is not None and ma50:
        d50 = max(-DIST_50_CAP, min(DIST_50_CAP, (price / ma50 - 1) * DIST_50_GAIN))
        core += d50
        components["dist_from_50dma"] = round(d50, 1)
    if ma50 is not None and ma200 is not None:
        align = MA_ALIGN_BONUS if ma50 >= ma200 else -MA_ALIGN_BONUS
        core += align
        components["ma_alignment"] = align

    # Bounded modifiers — texture within the trend regime, never the main gate
    if dist_count > DIST_BASELINE:
        drag = -min(DIST_DRAG_MAX, DIST_DRAG_PER_DAY * (dist_count - DIST_BASELINE))
        core += drag
        components["distribution_drag"] = drag
    if net_4pct is not None and net_4pct < 0:
        core -= NET_4PCT_NEG_PENALTY
        components["net4pct_penalty"] = -NET_4PCT_NEG_PENALTY
    if vix is not None and vix > VIX_ELEVATED:
        core -= VIX_ELEVATED_PENALTY
        components["vix_elevated_penalty"] = -VIX_ELEVATED_PENALTY
    if vix is not None and vix > VIX_HIGH:
        core -= VIX_HIGH_PENALTY
        components["vix_high_penalty"] = -VIX_HIGH_PENALTY

    # Principled risk overlays (rare hard ceilings)
    if price is not None and ma200 is not None and price < ma200:
        core = min(core, CAP_BELOW_200DMA)
        components["below_200dma_cap"] = CAP_BELOW_200DMA
    if dist_count >= DIST_HEAVY:
        core = min(core, CAP_HEAVY_DISTRIBUTION)
        components["heavy_distribution_cap"] = CAP_HEAVY_DISTRIBUTION

    # FTD recovery floor — applied last
    if ftd and price is not None and ma50 is not None and price <= ma50:
        if core < FTD_FLOOR:
            components["ftd_floor"] = FTD_FLOOR
        core = max(core, FTD_FLOOR)

    return round(max(0.0, min(100.0, core)), 1), components


def _stance(score: float) -> str:
    for lower, label in STANCE_BANDS:
        if score >= lower:
            return label
    return STANCE_BANDS[-1][1]


def _vix_on_date(db: Session, as_of_date: date) -> Optional[float]:
    """VIX close for exactly ``as_of_date`` (None if no ^VIX bar that day).

    Exact-date only: a stale ^VIX close must not drive the VIX penalties for a
    different, later session.
    """
    row = (
        db.query(StockPrice)
        .filter(StockPrice.symbol == US_VIX_PRICE_SYMBOL, StockPrice.date == as_of_date)
        .first()
    )
    return _f(row.close) if row is not None else None


def _breadth_on_date(db: Session, market: str, day: date) -> Optional[MarketBreadth]:
    """The breadth row for exactly ``day``; never an earlier session's."""
    return (
        breadth_query(db, market=market)
        .filter(MarketBreadth.market == market, MarketBreadth.date == day)
        .first()
    )


def _net_4pct_on_date(db: Session, market: str, as_of_date: date) -> Optional[int]:
    """Net 4% movers for exactly ``as_of_date`` (None if no breadth row that day).

    Exact-date only: the breadth penalty must reflect ``as_of_date``, not an
    earlier breadth regime — otherwise an exposure backfill run without a
    matching breadth backfill stamps every historical row with today's breadth.
    """
    row = _breadth_on_date(db, market, as_of_date)
    if row is None:
        return None
    return int((row.stocks_up_4pct or 0) - (row.stocks_down_4pct or 0))


def compute_exposure(
    market: str,
    as_of_date: date,
    db: Session,
    *,
    benchmark_fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
) -> dict:
    """Compute the exposure dict for one market as of ``as_of_date``.

    Returns ``{"error": ...}`` (no row written) when index OHLCV is unavailable,
    so the pipeline guard treats it as a failure (mirrors the breadth task).
    """
    market = (market or "US").upper()

    # Benchmark service uses its own SessionLocal/Redis — do NOT pass the task's
    # db (it closes the session in a finally block).
    from .benchmark_cache_service import BenchmarkCacheService

    benchmark_service = BenchmarkCacheService()
    resolution = benchmark_service.resolve_benchmark_bundle(
        market=market,
        period="2y",
        fallback_policy=benchmark_fallback_policy,
        required_as_of_date=as_of_date,
    )
    bundle = resolution.bundle
    if bundle is None or bundle.data is None or bundle.data.empty:
        return resolution.error_payload(market=market, as_of_date=as_of_date)

    # Slice "as of" — tz-agnostic date mask (handles naive + tz-aware indexes).
    df = _session_bars(bundle.data[bundle.data.index.date <= as_of_date])
    if df.empty:
        return {"error": "no_benchmark_data", "market": market, "date": as_of_date.isoformat()}
    # The most recent bar must BE as_of_date. Otherwise we'd write a row dated
    # as_of_date scored from a prior session's close/volume — a fresh date backed
    # by stale index inputs (happens when the benchmark refresh lags the date).
    if df.index[-1].date() != as_of_date:
        return {
            "error": "benchmark_not_current",
            "market": market,
            "date": as_of_date.isoformat(),
            "benchmark_symbol": bundle.benchmark_symbol,
            "benchmark_latest_date": df.index[-1].date().isoformat(),
            "benchmark_candidates": [
                status.as_diagnostic() for status in bundle.candidate_statuses
            ],
        }

    trend = compute_trend(df)
    dist = count_distribution_days(df)
    window = df.tail(CYCLE_LOOKBACK_SESSIONS)
    cycle_high = float(window["Close"].max())
    index_off_high_pct = (float(window["Close"].iloc[-1]) / cycle_high - 1) * 100
    cycle = market_cycle([
        CycleBar(*bar)
        for bar in zip(
            window.index.date,
            window["Close"],
            window["Low"],
            window["Volume"].astype(float),
            window["PriorVolume"],
            strict=True,
        )
    ])[-1]
    recent_ftd = (
        cycle.state is CycleState.UPTREND
        and cycle.ftd_date in set(df.index.date[-FTD_FLOOR_SESSIONS:])
    )
    vix = _vix_on_date(db, as_of_date) if market == "US" else None
    net_4pct = _net_4pct_on_date(db, market, as_of_date)

    score, components = _score(trend, dist, recent_ftd, vix, net_4pct)

    return {
        "market": market,
        "date": as_of_date,
        "exposure_score": score,
        "stance": _stance(score),
        "benchmark_price": trend["price"],
        "benchmark_ma50": trend["ma50"],
        "benchmark_ma200": trend["ma200"],
        "trend": trend["trend"],
        "index_off_high_pct": index_off_high_pct,
        "distribution_day_count": dist,
        "follow_through_day": cycle.ftd_date is not None,
        "follow_through_date": cycle.ftd_date,
        "cycle_state": cycle.state.value,
        "rally_day": cycle.rally_day,
        "rally_low_date": cycle.rally_low_date,
        "failed_ftd_date": cycle.failed_ftd_date,
        "vix": vix,
        "net_4pct": net_4pct,
        "components": components,
        "benchmark_symbol": bundle.benchmark_symbol,
    }


def compute_and_store(
    market: str,
    as_of_date: date,
    db: Session,
    *,
    benchmark_fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
) -> dict:
    """Compute and upsert one MarketExposure row by (date, market).

    ``compute_exposure`` returns a dict whose keys are exactly MarketExposure
    columns (including market/date), so it is applied directly — there is no
    separate field mapping to keep in sync as the model grows.
    """
    result = compute_exposure(
        market,
        as_of_date,
        db,
        benchmark_fallback_policy=benchmark_fallback_policy,
    )
    if result.get("error"):
        return result

    row = (
        db.query(MarketExposure)
        .filter(MarketExposure.date == as_of_date, MarketExposure.market == result["market"])
        .first()
    )
    if row is not None:
        for key, value in result.items():
            setattr(row, key, value)
    else:
        db.add(MarketExposure(**result))
    db.commit()
    return result


def refresh_market_exposure_for_date(
    db: Session,
    market: str,
    as_of_date: date,
    *,
    seed_history: bool = True,
    benchmark_fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
) -> dict:
    """Compute/store exposure and run the canonical launch-history self-heal."""
    normalized_market = (market or "US").upper()
    result = compute_and_store(
        normalized_market,
        as_of_date,
        db,
        benchmark_fallback_policy=benchmark_fallback_policy,
    )
    if result.get("error") or not seed_history:
        return result

    try:
        history_seed = ensure_exposure_history(
            db,
            normalized_market,
            benchmark_fallback_policy=benchmark_fallback_policy,
        )
    except Exception as exc:
        history_seed = {"error": str(exc)}
        if benchmark_fallback_policy == BenchmarkFallbackPolicy.PRIMARY_ONLY:
            return {**result, "error": history_seed["error"], "history_seed": history_seed}
        return {**result, "history_seed": history_seed}
    if (
        benchmark_fallback_policy == BenchmarkFallbackPolicy.PRIMARY_ONLY
        and isinstance(history_seed, dict)
        and history_seed.get("error")
    ):
        return {**result, "error": history_seed["error"], "history_seed": history_seed}
    return {**result, "history_seed": history_seed}


def divergence_flagged(
    index_off_high_pct: Optional[float],
    above_sma200_pct: Optional[float],
    new_highs: Optional[int],
    new_lows: Optional[int],
) -> Optional[bool]:
    """None when the inputs can't decide it: unknown is never reported as healthy."""
    if index_off_high_pct is None:
        return None
    if index_off_high_pct < DIVERGENCE_NEAR_HIGH_PCT - _OFF_HIGH_TOLERANCE:
        return False
    weak_200 = None if above_sma200_pct is None else above_sma200_pct < DIVERGENCE_ABOVE_200_PCT
    lows_lead = None if None in (new_highs, new_lows) else new_lows > new_highs
    if weak_200 or lows_lead:
        return True
    return None if None in (weak_200, lows_lead) else False


def near_high_share(near_high: Optional[int], gainers: Optional[int]) -> Optional[float]:
    """Share of 4% gainers near their highs; None without gainers."""
    if near_high is None or not gainers:
        return None
    return near_high / gainers


def _new_highs_lows(row: Optional[MarketBreadth]) -> tuple[Optional[int], Optional[int]]:
    """New 52-week highs and lows; unknown when no stock had a year of history."""
    if row is None or row.high_low_52week_eligible_count == 0:
        return None, None
    return row.new_high_52week_count, row.new_low_52week_count


def _breadth_divergence(db: Session, market: str, latest: MarketExposure) -> dict:
    row = _breadth_on_date(db, market, latest.date)
    above = getattr(row, "above_sma200_pct", None)
    highs, lows = _new_highs_lows(row)
    return {
        "index_off_high_pct": latest.index_off_high_pct,
        "above_sma200_pct": above,
        "new_high_52week_count": highs,
        "new_low_52week_count": lows,
        "flagged": divergence_flagged(latest.index_off_high_pct, above, highs, lows),
    }


def _template_entries_after(
    db: Session, market: str, ftd: date, through: date
) -> tuple[Optional[int], int, int]:
    """New trend-template entries over the sessions after the FTD: the total
    (None until a session has a known count), the sessions with a known count,
    and the sessions elapsed. Exposure rows mark the sessions, so a missing
    breadth row leaves a gap instead of pulling in a later session. History
    that starts after the FTD (a static build seeds ~220 days) can't place the
    window, so it stays unknown."""
    days = [
        day
        for (day,) in db.query(MarketExposure.date)
        .filter(
            MarketExposure.market == market,
            MarketExposure.date >= ftd,
            MarketExposure.date <= through,
        )
        .order_by(MarketExposure.date.asc())
        .limit(FTD_TEMPLATE_ENTRY_SESSIONS + 1)
    ]
    if not days or days[0] != ftd:
        return None, 0, 0
    sessions = days[1:]
    rows = (
        breadth_query(db, market=market).filter(MarketBreadth.date.in_(sessions)).all()
        if sessions
        else []
    )
    known = [
        row.trend_template_entry_count
        for row in rows
        if row.trend_template_entry_count is not None and row.trend_template_entry_eligible_count
    ]
    return (sum(known) if known else None), len(known), len(sessions)


def _ftd_quality(db: Session, market: str, latest: MarketExposure) -> Optional[dict]:
    # Rows stored before the market cycle carry a looser follow_through_date.
    if not (latest.cycle_state and latest.follow_through_date):
        return None
    row = _breadth_on_date(db, market, latest.follow_through_date)
    gainers = getattr(row, "stocks_up_4pct", None)
    near_high = getattr(row, "up_4pct_near_high_count", None)
    highs, lows = _new_highs_lows(row)
    entries, entry_sessions, window_sessions = _template_entries_after(
        db, market, latest.follow_through_date, latest.date
    )
    return {
        "ftd_date": latest.follow_through_date.isoformat(),
        "stocks_up_4pct": gainers,
        "up_4pct_near_high_count": near_high,
        "near_high_share": near_high_share(near_high, gainers),
        "new_high_52week_count": highs,
        "new_low_52week_count": lows,
        "new_template_entries": entries,
        "template_entry_sessions": entry_sessions,
        "template_window_sessions": window_sessions,
    }


def build_exposure_payload(
    db: Session,
    market: str,
    history_days: int = 180,
    as_of_date: Optional[date] = None,
) -> Optional[dict]:
    """Shared reader for the Daily Snapshot payloads (live + static).

    Returns the latest stored row's headline + a ``history`` list of
    {date, exposure_score, stance, cycle_state, rally_day, follow_through,
    failed_ftd} over the trailing ``history_days``. None when no rows exist yet
    (the UI renders a muted placeholder).

    ``as_of_date`` pins the payload to a date: the live snapshot omits it (uses
    the absolute latest row), while the static export passes the published run's
    date so the exposure section stays coherent with the rest of ``home.json``.
    """
    market = (market or "US").upper()
    latest_q = db.query(MarketExposure).filter(MarketExposure.market == market)
    if as_of_date is not None:
        # Pinned (static) mode: require the EXACT export date so the section stays
        # coherent with the exact-date-gated breadth/groups — omit the section
        # (None) rather than fall back to a stale earlier row.
        latest_q = latest_q.filter(MarketExposure.date == as_of_date)
    latest = latest_q.order_by(MarketExposure.date.desc()).first()
    if latest is None:
        return None

    start = latest.date - timedelta(days=history_days)
    # Scalar columns only: each full row also carries a ``components`` blob.
    rows = (
        db.query(
            MarketExposure.date,
            MarketExposure.exposure_score,
            MarketExposure.stance,
            MarketExposure.cycle_state,
            MarketExposure.rally_day,
            MarketExposure.follow_through_day,
            MarketExposure.follow_through_date,
            MarketExposure.failed_ftd_date,
        )
        .filter(
            MarketExposure.market == market,
            MarketExposure.date >= start,
            MarketExposure.date <= latest.date,
        )
        .order_by(MarketExposure.date.asc())
        .all()
    )
    # follow_through and failed_ftd mark event days only: later rows keep the
    # FTD's date while it holds, but only the FTD session has it as its own date.
    history = [
        {
            "date": r.date.isoformat(),
            "exposure_score": r.exposure_score,
            "stance": r.stance,
            "cycle_state": r.cycle_state,
            "rally_day": r.rally_day,
            "follow_through": bool(
                r.cycle_state and r.follow_through_day and r.follow_through_date == r.date
            ),
            "failed_ftd": r.failed_ftd_date == r.date,
        }
        for r in rows
    ]
    return {
        "market": market,
        "date": latest.date.isoformat(),
        "exposure_score": latest.exposure_score,
        "stance": latest.stance,
        "distribution_day_count": latest.distribution_day_count,
        "follow_through_day": latest.follow_through_day,
        "follow_through_date": latest.follow_through_date.isoformat() if latest.follow_through_date else None,
        "cycle_state": latest.cycle_state,
        "rally_day": latest.rally_day,
        "trend": latest.trend,
        "vix": latest.vix,
        "benchmark_symbol": latest.benchmark_symbol,
        "components": latest.components,
        "breadth_divergence": _breadth_divergence(db, market, latest),
        "ftd_quality": _ftd_quality(db, market, latest),
        "history": history,
    }


def backfill_exposure(
    db: Session,
    market: str,
    start: date,
    end: date,
    *,
    benchmark_fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
) -> dict:
    """Compute + store exposure for every trading day in [start, end].

    The single source of truth for range backfills (used by the Celery backfill
    task and the daily self-heal). Idempotent — compute_and_store upserts.
    Trading-day enumeration lives in MarketCalendarService, not here.
    """
    from .market_calendar_service import MarketCalendarService

    market = (market or "US").upper()
    seeded = failed = 0
    for day in MarketCalendarService().trading_days(market, start, end):
        try:
            if compute_and_store(
                market,
                day,
                db,
                benchmark_fallback_policy=benchmark_fallback_policy,
            ).get("error"):
                failed += 1
            else:
                seeded += 1
        except Exception:
            db.rollback()
            failed += 1
    return {"seeded": seeded, "failed": failed}


def _non_primary_benchmark_row_count(
    db: Session,
    *,
    market: str,
    primary_symbol: str,
    start: date,
    end: date,
) -> int:
    return (
        db.query(MarketExposure)
        .filter(
            MarketExposure.market == market,
            MarketExposure.date >= start,
            MarketExposure.date <= end,
        )
        .filter(
            or_(
                MarketExposure.benchmark_symbol.is_(None),
                MarketExposure.benchmark_symbol != primary_symbol,
            )
        )
        .count()
    )


def ensure_exposure_history(
    db: Session,
    market: str,
    *,
    min_rows: int = EXPOSURE_HISTORY_MIN_ROWS,
    days: int = EXPOSURE_BACKFILL_DAYS,
    benchmark_fallback_policy: BenchmarkFallbackPolicy = BenchmarkFallbackPolicy.ALLOW,
) -> dict:
    """Seed history once so the timeline isn't empty on launch.

    If the market has fewer than ``min_rows`` stored rows, backfill the trailing
    ``days`` window; otherwise no-op. Idempotent, so the daily pipeline calls
    this on every run and it self-heals after the first deploy with no manual
    step. ponytail: re-fetches the benchmark frame per day, but it's a one-time
    seed over a Redis-cached frame.
    """
    from .market_calendar_service import MarketCalendarService

    market = (market or "US").upper()
    end = MarketCalendarService().last_completed_trading_day(market)
    start = end - timedelta(days=days)

    existing_query = db.query(MarketExposure).filter(MarketExposure.market == market)
    existing = existing_query.count()
    primary_symbol = (
        get_primary_benchmark_symbol(market)
        if benchmark_fallback_policy == BenchmarkFallbackPolicy.PRIMARY_ONLY
        else None
    )
    if existing >= min_rows:
        if benchmark_fallback_policy != BenchmarkFallbackPolicy.PRIMARY_ONLY:
            return {"seeded": 0, "skipped": True}

        primary_rows = (
            existing_query
            .filter(MarketExposure.benchmark_symbol == primary_symbol)
            .count()
        )
        non_primary_rows_in_seed_window = _non_primary_benchmark_row_count(
            db,
            market=market,
            primary_symbol=primary_symbol,
            start=start,
            end=end,
        )
        if primary_rows >= min_rows and non_primary_rows_in_seed_window == 0:
            return {"seeded": 0, "skipped": True}

    result = backfill_exposure(
        db,
        market,
        start,
        end,
        benchmark_fallback_policy=benchmark_fallback_policy,
    )
    if benchmark_fallback_policy != BenchmarkFallbackPolicy.PRIMARY_ONLY:
        return result

    non_primary_rows_in_seed_window = _non_primary_benchmark_row_count(
        db,
        market=market,
        primary_symbol=primary_symbol,
        start=start,
        end=end,
    )
    if non_primary_rows_in_seed_window:
        return {
            **result,
            "error": STRICT_BENCHMARK_HISTORY_INCOMPLETE,
            "market": market,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "primary_benchmark_symbol": primary_symbol,
            "non_primary_benchmark_rows": non_primary_rows_in_seed_window,
        }
    return result

"""SetupEngineScanner — runtime entrypoint for Setup Engine analysis pipeline.

Thin orchestration class that bridges StockData → analysis pipeline → ScreenerResult,
delegating all pattern detection, aggregation, calibration, and readiness computation
to existing modules in ``app.analysis.patterns``.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from typing import Any, Dict, Optional

import pandas as pd

from app.analysis.patterns.aggregator import (
    AggregatedPatternOutput,
    DetectorExecutionTrace,
    SetupEngineAggregator,
)
from app.analysis.patterns.config import (
    DEFAULT_SETUP_ENGINE_PARAMETERS,
    build_setup_engine_parameters,
)
from app.analysis.patterns.detectors import PatternDetectorInput
from app.analysis.patterns.normalization import prenormalize_ohlcv
from app.analysis.patterns.operational_flags import (
    OperationalFlagInputs,
    compute_operational_flags,
)
from app.analysis.patterns.policy import (
    SetupEngineDataPolicyResult,
    evaluate_setup_engine_data_policy,
    setup_engine_weekly_bars,
)
from app.analysis.patterns.readiness import compute_breakout_readiness_features
from app.analysis.patterns.technicals import scheduled_sessions_in_period
from app.domain.scanning.opportunity_state import normalize_event_date
from app.scanners.base_screener import (
    BaseStockScreener,
    DataRequirements,
    ScreenerResult,
    StockData,
)
from app.scanners.criteria.moving_averages import MovingAverageAnalyzer
from app.scanners.criteria.rs_resolution import (
    CanonicalStockRsUnavailable,
    resolve_stock_rs,
)
from app.scanners.criteria.stage_analysis import quick_stage_check
from app.scanners.screener_registry import register_screener
from app.scanners.setup_engine_scanner import build_setup_engine_payload
from app.services.fx_service import default_currency_for_market

logger = logging.getLogger(__name__)

_SLOW_DETECTOR_PHASE_THRESHOLD_MS = 500.0
_SLOW_DETECTOR_TRACE_FLOOR_MS = 50.0
_SLOW_DETECTOR_TRACE_LIMIT = 3


@register_screener
class SetupEngineScanner(BaseStockScreener):
    """Run the full Setup Engine pipeline as a selectable screener."""

    @property
    def screener_name(self) -> str:
        return "setup_engine"

    def __init__(self) -> None:
        self._aggregator = SetupEngineAggregator()
        self._ma_analyzer = MovingAverageAnalyzer()

    def get_data_requirements(self, criteria: Optional[Dict] = None) -> DataRequirements:
        return DataRequirements(
            price_period="2y",
            needs_fundamentals=False,
            needs_quarterly_growth=False,
            needs_benchmark=True,
            needs_earnings_history=False,
        )

    def scan_stock(
        self,
        symbol: str,
        data: StockData,
        criteria: Optional[Dict] = None,
    ) -> ScreenerResult:
        try:
            return self._scan_stock_inner(symbol, data, criteria)
        except CanonicalStockRsUnavailable as exc:
            return self._insufficient_data_result(symbol, str(exc))
        except Exception as exc:
            logger.exception("SetupEngineScanner error for %s: %s", symbol, exc)
            return self._error_result(symbol, str(exc))

    # ------------------------------------------------------------------
    # Rating
    # ------------------------------------------------------------------

    def calculate_rating(self, score: float, details: Dict[str, Any]) -> str:
        se = details.get("setup_engine") or {}
        setup_ready = se.get("setup_ready", False)
        if score >= 80 and setup_ready:
            return "Strong Buy"
        if score >= 65 and setup_ready:
            return "Buy"
        if score >= 50:
            return "Watch"
        return "Pass"

    # ------------------------------------------------------------------
    # Core pipeline
    # ------------------------------------------------------------------

    def _scan_stock_inner(
        self,
        symbol: str,
        data: StockData,
        criteria: Optional[Dict],
    ) -> ScreenerResult:
        t_total = time.perf_counter()

        # ── Phase A: prep (data policy, parameter build, detector input) ──
        t_prep = time.perf_counter()

        # 1. Quick guard on absolute minimum data
        if not data.has_sufficient_data(min_days=100):
            return self._insufficient_data_result(
                symbol, f"Only {len(data.price_data)} daily bars (need ≥100)"
            )

        price_data = data.price_data

        # 2. Resample daily → weekly
        weekly_data = setup_engine_weekly_bars(price_data, market=data.market)

        # 3. Count bars
        daily_bars = len(price_data)
        weekly_bars = len(weekly_data)
        benchmark_bars = len(data.benchmark_data) if not data.benchmark_data.empty else 0

        # 4. Resolve benchmark
        spy_close: pd.Series | None = None
        if not data.benchmark_data.empty and "Close" in data.benchmark_data.columns:
            spy_close = data.benchmark_data["Close"]

        # 5. Count current-week sessions
        current_week_sessions = _count_current_week_sessions(price_data)

        # 6. Evaluate data policy
        policy_result = evaluate_setup_engine_data_policy(
            daily_bars=daily_bars,
            weekly_bars=weekly_bars,
            benchmark_bars=benchmark_bars,
            current_week_sessions=current_week_sessions,
            expected_current_week_sessions=scheduled_sessions_in_period(
                price_data.index, rule="W-FRI", market=data.market
            ),
        )

        # 7. If policy says insufficient, skip aggregator but still build payload
        if policy_result["status"] == "insufficient":
            return self._build_insufficient_data_with_payload(
                symbol,
                "; ".join(policy_result["failed_reasons"]),
                policy_result,
            )

        # 8. Build parameters (with optional overrides from criteria)
        criteria = criteria or {}
        overrides = criteria.get("setup_engine_parameters")
        parameters = (
            build_setup_engine_parameters(overrides)
            if overrides
            else DEFAULT_SETUP_ENGINE_PARAMETERS
        )

        # 9. Construct detector input (both daily AND weekly OHLCV)
        features: Dict[str, Any] = {
            "daily_ohlcv": prenormalize_ohlcv(price_data, timeframe="daily"),
            "weekly_ohlcv": prenormalize_ohlcv(weekly_data, timeframe="weekly"),
        }
        if data.market:
            features["market"] = data.market
        if data.precomputed_scan_context is not None:
            features["scan_context"] = data.precomputed_scan_context
        detector_input = PatternDetectorInput(
            symbol=symbol,
            timeframe="daily",
            daily_bars=daily_bars,
            weekly_bars=weekly_bars,
            features=features,
        )

        prep_ms = (time.perf_counter() - t_prep) * 1000.0

        # ── Phase B: detectors (aggregation pipeline) ──
        t_detectors = time.perf_counter()

        # 10. Run aggregation pipeline
        agg_output: AggregatedPatternOutput = self._aggregator.aggregate(
            detector_input,
            parameters=parameters,
            policy_result=policy_result,
        )

        detectors_ms = (time.perf_counter() - t_detectors) * 1000.0

        # Per-detector timing at DEBUG level (avoids 3500+ lines per full scan)
        for trace in agg_output.detector_traces:
            logger.debug(
                "SE detector %s: outcome=%s candidates=%d elapsed=%.1fms | %s",
                trace.detector_name, trace.outcome, trace.candidate_count,
                trace.elapsed_ms, symbol,
            )
        _log_slow_detector_summary(
            symbol,
            agg_output.detector_traces,
            detectors_ms=detectors_ms,
        )

        # ── Phase B½: context analysis (stage, MA alignment, RS rating) ──
        context = self._compute_context(
            price_data,
            self._ma_analyzer,
            precomputed_context=data.precomputed_scan_context,
            stock_data=data,
        )

        # ── Phase C: readiness + payload assembly ──
        t_readiness = time.perf_counter()

        # 11. Extract pivot price for readiness computation
        pivot_price = agg_output.pivot_price

        # 12. Compute readiness features
        precomputed = data.precomputed_scan_context
        readiness_features = compute_breakout_readiness_features(
            price_data,
            pivot_price=pivot_price,
            benchmark_close=spy_close,
            rs_line_leadership=(
                precomputed.rs_line_leadership if precomputed is not None else None
            ),
        )

        # 13. Compute operational invalidation flags
        adtv_usd = _compute_adtv_usd(price_data, data)

        event_date = normalize_event_date(
            data.next_earnings_date,
            key_present=data.event_calendar_available,
        )
        next_earnings_date = event_date.value if event_date.available else None

        reference_date = price_data.index[-1].date()

        op_inputs = OperationalFlagInputs(
            distance_to_pivot_pct=readiness_features.distance_to_pivot_pct,
            current_price=context["_current_price"],
            ma_50=context["_ma_50"],
            adtv_usd=adtv_usd,
            next_earnings_date=next_earnings_date,
            reference_date=reference_date,
        )
        operational_flags = compute_operational_flags(op_inputs, parameters)
        all_invalidation_flags = (
            list(agg_output.invalidation_flags)
            + [f.to_payload() for f in operational_flags]
        )

        # 14. Build canonical payload (operational flags merged with aggregator flags)
        payload = build_setup_engine_payload(
            pattern_primary=agg_output.pattern_primary,
            pattern_confidence=agg_output.pattern_confidence,
            pivot_price=agg_output.pivot_price,
            pivot_type=agg_output.pivot_type,
            pivot_date=agg_output.pivot_date,
            candidates=list(agg_output.candidates),
            passed_checks=list(agg_output.passed_checks),
            failed_checks=list(agg_output.failed_checks),
            key_levels=agg_output.key_levels,
            invalidation_flags=all_invalidation_flags,
            readiness_features=readiness_features,
            stage=context["stage"],
            ma_alignment_score=context["ma_alignment_score"],
            rs_rating=context["rs_rating"],
            parameters=parameters,
            data_policy_result=policy_result,
        )

        readiness_ms = (time.perf_counter() - t_readiness) * 1000.0

        # 15. Package into ScreenerResult
        score = payload["setup_score"] if payload["setup_score"] is not None else 0.0
        details: Dict[str, Any] = {"setup_engine": payload}

        total_ms = (time.perf_counter() - t_total) * 1000.0

        # Scanner-level timing breakdown at INFO (1 line per symbol)
        error_count = sum(1 for t in agg_output.detector_traces if t.outcome == "error")
        no_data_count = sum(1 for t in agg_output.detector_traces if t.outcome == "insufficient_data")
        logger.info(
            "SE timing %s: prep=%.1fms detectors=%.1fms readiness=%.1fms total=%.1fms "
            "score=%s errors=%d no_data=%d",
            symbol, prep_ms, detectors_ms, readiness_ms, total_ms,
            payload.get("setup_score"), error_count, no_data_count,
        )

        return ScreenerResult(
            score=score,
            passes=payload["setup_ready"],
            rating=self.calculate_rating(score, details),
            breakdown=self._extract_breakdown(payload),
            details=details,
            screener_name="setup_engine",
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_context(
        price_data: pd.DataFrame,
        ma_analyzer: MovingAverageAnalyzer,
        precomputed_context=None,
        stock_data: StockData | None = None,
    ) -> dict:
        """Compute stage, MA alignment, and RS rating from price data."""
        prices_chrono = (
            precomputed_context.close_chrono
            if precomputed_context is not None and precomputed_context.close_chrono is not None
            else price_data["Close"].reset_index(drop=True)
        )

        # The context's MAs make the 200-day series unnecessary.
        ma_200_series = (
            None
            if precomputed_context is not None
            and precomputed_context.ma_200 is not None
            and precomputed_context.ma_200_month_ago is not None
            else prices_chrono.rolling(200, min_periods=200).mean()
        )
        ma_50 = (
            float(precomputed_context.ma_50)
            if precomputed_context is not None and precomputed_context.ma_50 is not None
            else float(prices_chrono.rolling(50, min_periods=50).mean().iloc[-1])
        )
        ma_150 = (
            float(precomputed_context.ma_150)
            if precomputed_context is not None and precomputed_context.ma_150 is not None
            else float(prices_chrono.rolling(150, min_periods=150).mean().iloc[-1])
        )
        ma_200 = (
            float(precomputed_context.ma_200)
            if precomputed_context is not None and precomputed_context.ma_200 is not None
            else float(ma_200_series.iloc[-1])
        )

        if pd.isna(ma_200) or pd.isna(ma_150) or pd.isna(ma_50):
            return {
                "stage": None, "ma_alignment_score": None, "rs_rating": None,
                "_current_price": None, "_ma_50": None,
            }

        current_price = (
            float(precomputed_context.current_price)
            if precomputed_context is not None and precomputed_context.current_price is not None
            else float(prices_chrono.iloc[-1])
        )
        ma_200_month_ago = (
            float(precomputed_context.ma_200_month_ago)
            if precomputed_context is not None and precomputed_context.ma_200_month_ago is not None
            else (
                float(ma_200_series.iloc[-21])
                if len(ma_200_series) > 220
                else float(ma_200)
            )
        )

        stage = quick_stage_check(
            current_price, float(ma_50), float(ma_150),
            float(ma_200), ma_200_month_ago,
        )

        ma_result = ma_analyzer.comprehensive_ma_analysis(
            current_price, float(ma_50), float(ma_150),
            float(ma_200), ma_200_month_ago,
        )
        ma_alignment_score = float(ma_result["minervini_ma_score"])

        rs_rating = (
            float(precomputed_context.rs_ratings["rs_rating"])
            if precomputed_context is not None
            and precomputed_context.rs_ratings is not None
            and precomputed_context.rs_ratings.get("rs_rating") is not None
            else None
        )
        if rs_rating is None and stock_data is not None and stock_data.rs_source is not None:
            rs_rating = float(resolve_stock_rs(stock_data)["rs_rating"])

        return {
            "stage": stage,
            "ma_alignment_score": ma_alignment_score,
            "rs_rating": rs_rating,
            "_current_price": current_price,
            "_ma_50": float(ma_50),
        }

    @staticmethod
    def _extract_breakdown(payload: Dict[str, Any]) -> Dict[str, float]:
        """Extract key sub-scores for the breakdown summary."""
        breakdown: Dict[str, float] = {}
        for key in ("quality_score", "readiness_score", "setup_score"):
            val = payload.get(key)
            if val is not None:
                breakdown[key] = float(val)
        return breakdown

    @staticmethod
    def _insufficient_data_result(symbol: str, reason: str) -> ScreenerResult:
        return ScreenerResult(
            score=0.0,
            passes=False,
            rating="Insufficient Data",
            breakdown={},
            details={"reason": reason},
            screener_name="setup_engine",
        )

    @staticmethod
    def _error_result(symbol: str, error: str) -> ScreenerResult:
        return ScreenerResult(
            score=0.0,
            passes=False,
            rating="Error",
            breakdown={},
            details={"error": error},
            screener_name="setup_engine",
        )

    @staticmethod
    def _build_insufficient_data_with_payload(
        symbol: str,
        reason: str,
        policy_result: SetupEngineDataPolicyResult,
    ) -> ScreenerResult:
        """Build a proper payload documenting why data was insufficient."""
        payload = build_setup_engine_payload(
            data_policy_result=policy_result,
        )
        return ScreenerResult(
            score=0.0,
            passes=False,
            rating="Insufficient Data",
            breakdown={},
            details={"setup_engine": payload, "reason": reason},
            screener_name="setup_engine",
        )


def _compute_adtv_usd(price_data: pd.DataFrame, data: StockData) -> float | None:
    """50-day average daily traded value in USD; None when it has no USD price.

    A non-USD stock converts its native value with the stored ``fx_metadata``
    rate, else falls back to the stored ``adv_usd``. Without either it stays
    None: a native-currency figure must never meet the USD liquidity floor.
    """
    fundamentals = data.fundamentals or {}
    currency = (
        _currency_code(data.currency)
        or _currency_code(fundamentals.get("currency"))
        or default_currency_for_market(data.market)
    )
    traded_value = price_data["Close"] * price_data["Volume"]
    native = traded_value.rolling(50, min_periods=50).mean().iloc[-1]
    native_adtv = None if pd.isna(native) else float(native)
    if currency == "USD":
        return native_adtv

    fx_metadata = fundamentals.get("fx_metadata")
    fx = fx_metadata if isinstance(fx_metadata, Mapping) else {}
    fx_currency = _currency_code(fx.get("from_currency"))
    rate = _finite_float(fx.get("rate"))
    if (
        native_adtv is not None
        and fx_currency == currency
        and _currency_code(fx.get("to_currency")) == "USD"
        and rate is not None
        and rate > 0
    ):
        return native_adtv * rate

    adv_usd = _finite_float(fundamentals.get("adv_usd"))
    if adv_usd is not None and adv_usd >= 0 and fx_currency in ("", currency):
        return adv_usd
    return None


def _currency_code(value: object) -> str:
    return str(value or "").strip().upper()


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count_current_week_sessions(price_data: pd.DataFrame) -> int:
    """Count trading sessions in the current (most recent) week."""
    if price_data.empty:
        return 0
    last_date = price_data.index[-1]
    week_start = (last_date - pd.Timedelta(days=last_date.weekday())).normalize()
    return int((price_data.index >= week_start).sum())


def _log_slow_detector_summary(
    symbol: str,
    traces: tuple[DetectorExecutionTrace, ...],
    *,
    detectors_ms: float,
    threshold_ms: float = _SLOW_DETECTOR_PHASE_THRESHOLD_MS,
) -> None:
    """Log top detector timings when the setup-engine detector phase is slow."""
    if detectors_ms < threshold_ms or not traces:
        return

    slow_floor_ms = min(threshold_ms, _SLOW_DETECTOR_TRACE_FLOOR_MS)
    slow_traces = [
        trace for trace in traces
        if trace.elapsed_ms >= slow_floor_ms
    ]
    if not slow_traces:
        return

    top_traces = sorted(
        slow_traces,
        key=lambda trace: trace.elapsed_ms,
        reverse=True,
    )[:_SLOW_DETECTOR_TRACE_LIMIT]
    trace_summary = ", ".join(
        f"{trace.detector_name}={trace.elapsed_ms:.1f}ms/"
        f"{trace.candidate_count}/{trace.outcome}"
        for trace in top_traces
    )
    logger.info(
        "SE slow detectors %s: total=%.1fms top=%s",
        symbol,
        detectors_ms,
        trace_summary,
    )

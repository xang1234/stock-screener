"""Per-market alert thresholds + owner routing (bead asia.10.2).

Hardcoded constants — version-controlled, easy to evolve. Every (metric, market)
pair has a 2-level severity ladder: warning is the first breach threshold;
critical is the page-someone threshold.

Operators tuning these should:
- Edit the constant in this file (PR'd, reviewed)
- Re-deploy to pick up the change (no DB migration needed)

If/when CRUD becomes a real need, lift to an ``alert_policies`` table without
changing the evaluator API — it consumes a Mapping[(metric, market), Levels].
"""

from __future__ import annotations

from typing import Dict, Optional, TypedDict

from ...tasks.market_queues import SHARED_SENTINEL, SUPPORTED_MARKETS
from .schema import MetricKey


class Levels(TypedDict, total=False):
    """Numeric thresholds per severity. Comparison direction is metric-defined."""
    warning: float
    critical: float


# Thresholds. Comparison semantics are encoded per-metric in the evaluator
# (e.g. freshness_lag is "bigger is worse"; extraction_success is "smaller is
# worse"). Markets not present here use the SHARED_SENTINEL fallback.
THRESHOLDS: Dict[str, Dict[str, Levels]] = {
    # Seconds since the last successful price refresh. The gauge is written only
    # when rows land (warmup, committed bundle import, live smart-refresh
    # writes), so the lag also grows across every closed day: a normal weekend
    # reaches ~72h, a holiday weekend ~96h, Lunar New Year in CN ~9 days, and
    # Golden Week or Chuseok 5-9 days. Wall-clock levels therefore have to clear
    # the longest planned closure, not the daily cadence.
    #
    # Counting missed trading sessions against
    # MarketCalendarService.last_completed_trading_day would express this
    # exactly; until that exists, the levels below carry the calendar and still
    # page on a real stall (a full extra week without a single write).
    MetricKey.FRESHNESS_LAG: {
        "CN": {"warning": 950400, "critical": 1209600},   # 11d / 14d
        "HK": {"warning": 604800, "critical": 864000},    # 7d / 10d
        "JP": {"warning": 604800, "critical": 864000},
        "KR": {"warning": 604800, "critical": 864000},
        "TW": {"warning": 604800, "critical": 864000},
        SHARED_SENTINEL: {"warning": 432000, "critical": 604800},  # 5d / 7d
    },
    # Seconds since the market benchmark cache was warmed. The daily delta run
    # warms its own market's benchmark (price_refresh_workflow._warm_benchmarks),
    # but only on the live path: a run that has nothing to fetch returns through
    # the terminal branch before that call unless it used the GitHub seed
    # (price_refresh_actions.build_terminal_completion). US fetches often enough
    # to be warmed every day, so it keeps a tight budget; every other market in
    # practice only gets the weekly full refresh (DE measured 5.9 days between
    # two warms), so its levels accept that cadence and page only when a whole
    # weekly refresh is missed.
    MetricKey.BENCHMARK_AGE: {
        **{
            m: {"warning": 691200, "critical": 864000}   # 8d / 10d
            for m in (*SUPPORTED_MARKETS, SHARED_SENTINEL)
        },
        "US": {"warning": 345600, "critical": 518400},   # 4d / 6d
    },
    # Fraction of universe in the 0-25 completeness bucket. Big bucket = bad.
    MetricKey.COMPLETENESS_DISTRIBUTION: {
        m: {"warning": 0.30, "critical": 0.50}
        for m in (*SUPPORTED_MARKETS, SHARED_SENTINEL)
    },
    # |delta|/prior_size — universe shrinking or growing too fast.
    MetricKey.UNIVERSE_DRIFT: {
        m: {"warning": 0.05, "critical": 0.15}
        for m in (*SUPPORTED_MARKETS, SHARED_SENTINEL)
    },
    # Per-language extraction success ratio. Smaller = worse.
    MetricKey.EXTRACTION_SUCCESS: {
        SHARED_SENTINEL: {"warning": 0.85, "critical": 0.70},
    },
    # Field-coverage (bead asia.10.5). Thresholds target the unsupported-field
    # ratio: the fraction of screening fields policy-excluded for the market.
    # Bigger = worse.
    #
    # US supports all 66 fields. Every other market is missing the same 12
    # (eps_next_*, short_*, insider/institutional transactions, roic,
    # price_to_fcf, price_to_cash, lt_debt_to_equity) and sits at 0.182 — a
    # provider gap no import can close, not a per-market choice. The shared
    # entry therefore lives above that baseline: warn once a 15th field drops
    # out (0.227), page at 20 (0.303), which still catches a regression that
    # pushes a previously supported field into the unsupported bucket.
    MetricKey.FIELD_COVERAGE: {
        "US": {"warning": 0.05, "critical": 0.15},
        SHARED_SENTINEL: {"warning": 0.22, "critical": 0.30},
    },
}


# Market → owner team for alert routing. Stored on the alert row at trigger
# time so a later owner-map change doesn't rewrite history.
OWNERS: Dict[str, str] = {
    "US": "us-ops",
    "HK": "asia-ops",
    "JP": "asia-ops",
    "TW": "asia-ops",
    SHARED_SENTINEL: "platform-ops",
}


def thresholds_for(metric_key: str, market: str) -> Optional[Levels]:
    """Return ``Levels`` for ``(metric, market)`` or None when no policy exists.

    Falls back to the SHARED policy when the market-specific entry is missing,
    so adding a new metric doesn't require touching every market.
    """
    by_market = THRESHOLDS.get(metric_key)
    if not by_market:
        return None
    return by_market.get(market) or by_market.get(SHARED_SENTINEL)


def owner_for(market: str) -> Optional[str]:
    return OWNERS.get(market) or OWNERS.get(SHARED_SENTINEL)

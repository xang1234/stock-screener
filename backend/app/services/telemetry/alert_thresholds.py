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
    # Seconds since the last successful price refresh. The gauge is written once
    # per trading day (the daily pipeline, plus any live refresh that writes
    # rows), so it climbs over the whole gap between two runs: a normal weekend
    # is already ~72h and a holiday cluster ~96h. A single missed trading day is
    # harmless because the next run catches up, so warn at 80h (three days plus
    # slack) and page at 128h (more than five days without a successful write).
    MetricKey.FRESHNESS_LAG: {
        m: {"warning": 288000, "critical": 460800}       # 80h / 128h
        for m in (*SUPPORTED_MARKETS, SHARED_SENTINEL)
    },
    # Seconds since the market benchmark cache was warmed. US warms daily, other
    # markets only in the weekly refresh, so the value legitimately reaches a
    # week; holidays stretch it past that. 3d / 5d catches a failed warm without
    # firing on the calendar.
    MetricKey.BENCHMARK_AGE: {
        m: {"warning": 259200, "critical": 432000}       # 3d / 5d
        for m in (*SUPPORTED_MARKETS, SHARED_SENTINEL)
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
    # Bigger = worse. US should never breach (all fields supported); HK/JP/TW
    # warn above 10% and critical above 25% to catch provider regressions that
    # push a previously supported field into the unsupported bucket.
    #
    # DE has no provider for 12 of the 66 fields (eps_next_*, short_*,
    # insider/institutional transactions, roic, price_to_fcf, price_to_cash,
    # lt_debt_to_equity), so its baseline is 0.18 and the shared 0.10 policy
    # fired permanently. The DE entry sits above that baseline: it warns once a
    # 15th field drops out (0.227) and pages at 20 fields (0.303), which still
    # catches a provider regression instead of the known gap.
    MetricKey.FIELD_COVERAGE: {
        "US": {"warning": 0.05, "critical": 0.15},
        "DE": {"warning": 0.22, "critical": 0.30},
        "HK": {"warning": 0.10, "critical": 0.25},
        "JP": {"warning": 0.10, "critical": 0.25},
        "TW": {"warning": 0.10, "critical": 0.25},
        SHARED_SENTINEL: {"warning": 0.10, "critical": 0.25},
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

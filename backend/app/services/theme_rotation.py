"""Theme rotation: channel percentiles now against captured history 7 and 28 days back.

Reads captured history and cached baskets only, in a fixed number of queries
whatever the theme count. A window's baseline is the latest capture published
within three days at or before its target, the current release minus 7 or 28
calendar days. A release history lacks after the baseline, or a metrics formula
change between it and now, suppresses the whole window, since a merge or a
methodology change hidden there cannot be followed. Percentile changes are in
points, rounded to 1e-6 so a true ten-point move reads 10.0. Market strength is
the latest cached basket session completed by the cutoff, kept apart from the
evidence percentiles.
"""

from __future__ import annotations

from bisect import bisect_left
from datetime import datetime, timedelta
from typing import NamedTuple
from uuid import UUID

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.models.scan_result import Scan
from app.models.theme_basket import EconomicThemeBasketSession as Basket
from app.models.theme_history import EconomicThemeHistoryGeneration as Generation
from app.models.theme_history import EconomicThemeHistoryObservation as Observation
from app.services.theme_baskets import CALC_VERSION
from app.services.theme_history import (
    _captured_and_uncaptured_releases,
    _lineage,
    _uncaptured_releases,
)
from app.utils.datetime_utils import as_aware_utc
from app.wiring.bootstrap import get_market_calendar_service

ROTATION_CONTRACT_VERSION = "economic-theme-rotation-v1"
WINDOWS = {"7d": 7, "28d": 28}
TOLERANCE = timedelta(days=3)
VIEWS = ("fundamental_attention", "technical_attention", "narrative_attention", "broad_confirmation")
# Trail field, view, and 0 for its percentile or 1 for its rank.
_TRAIL = (
    ("fundamental_percentile", "fundamental_attention", 0),
    ("technical_percentile", "technical_attention", 0),
    ("narrative_percentile", "narrative_attention", 0),
    ("narrative_rank", "narrative_attention", 1),
    ("broad_confirmation_rank", "broad_confirmation", 1),
)
_STRENGTH_FIELDS = (
    "as_of_date",
    "benchmark_symbol",
    "rel_return_21d",
    "rel_return_21d_reason",
    "rel_return_63d",
    "rel_return_63d_reason",
    "median_rs",
    "median_rs_reason",
    "eligible_count",
    "priced_count",
    "reason",
)


class ThemeRotationNotFound(LookupError):
    pass


class _Release(NamedTuple):
    at: datetime
    generation_id: UUID
    header: Generation | None  # None: history lacks this release


def read_rotation(
    db: Session,
    *,
    market: str,
    as_of: datetime,
    generation_id: UUID | None = None,
    calendar=None,
) -> dict:
    """Every theme of the latest capture by ``as_of`` (or the pinned one), with changes and trails.

    The cutoff for market strength stops before the next release, so a pinned
    read is what its readers could see.
    """

    as_of = as_aware_utc(as_of)
    if generation_id is not None:
        current = db.get(Generation, generation_id)
        if current is None or as_aware_utc(current.published_at) > as_of:
            raise ThemeRotationNotFound("generation_not_found")
    else:
        current = db.scalars(
            select(Generation)
            .where(Generation.published_at <= as_of)
            .order_by(Generation.published_at.desc(), Generation.generation_id.desc())
            .limit(1)
        ).first()
        if current is None:
            raise ThemeRotationNotFound("economic_theme_history_not_found")
    now = as_aware_utc(current.published_at)
    releases = _captured_and_uncaptured_releases()
    successor = db.scalar(
        select(func.min(releases.c.published_at)).where(
            releases.c.published_at > current.published_at
        )
    )
    successor = as_aware_utc(successor) if successor is not None else None
    cutoff = as_of if successor is None else min(as_of, successor - timedelta(microseconds=1))

    start = now - timedelta(days=max(WINDOWS.values())) - TOLERANCE
    headers = db.scalars(
        select(Generation).where(
            Generation.published_at >= start, Generation.published_at <= current.published_at
        )
    ).all()
    missing = _uncaptured_releases()
    lacking = db.execute(
        select(missing.c.generation_id, missing.c.published_at).where(
            missing.c.published_at >= start, missing.c.published_at <= current.published_at
        )
    ).all()
    events = sorted(
        [_Release(as_aware_utc(h.published_at), h.generation_id, h) for h in headers]
        + [_Release(as_aware_utc(at), release_id, None) for release_id, at in lacking],
        key=lambda release: (release.at, release.generation_id),
    )
    # A release published in the same instant but ordered after this one is later.
    events = events[: next(i for i, e in enumerate(events) if e.generation_id == current.generation_id) + 1]
    windows = {
        key: _window(events, now - timedelta(days=days), days) for key, days in WINDOWS.items()
    }

    current_rows = db.execute(
        select(
            Observation.economic_theme_id,
            Observation.display_name,
            Observation.lifecycle,
            Observation.rankings,
            Observation.members,
        ).where(Observation.generation_id == current.generation_id)
    ).all()
    values = {
        (current.generation_id, str(row.economic_theme_id)): {
            view: ((row.rankings.get(view) or {}).get("percentile"), (row.rankings.get(view) or {}).get("rank"))
            for view in VIEWS
        }
        for row in current_rows
    }
    redirect_lists = [release.header.redirects for release in events if release.header is not None]
    canonical_of = {
        source: str(row.economic_theme_id)
        for row in current_rows
        for source in _lineage(redirect_lists, str(row.economic_theme_id))[1]
    }
    earlier = [release.generation_id for release in events[:-1] if release.header is not None]
    columns = [
        column
        for view in VIEWS
        for column in (
            Observation.rankings[(view, "percentile")].as_float(),
            Observation.rankings[(view, "rank")].as_integer(),
        )
    ]
    for release_id, theme_id, *found in db.execute(
        select(Observation.generation_id, Observation.economic_theme_id, *columns).where(
            Observation.generation_id.in_(earlier)
        )
    ):
        live = canonical_of.get(str(theme_id))
        if live is None:
            continue
        # A merge target compares with the best of the themes merged into it.
        slot = values.setdefault((release_id, live), {})
        for view, percentile, rank in zip(VIEWS, found[0::2], found[1::2]):
            best_percentile, best_rank = slot.get(view, (None, None))
            slot[view] = (_best(max, best_percentile, percentile), _best(min, best_rank, rank))

    timeline = _timeline(events, windows["28d"][1], now)
    strength, last_session = _market_strength(db, market, cutoff, current_rows, calendar)
    themes = []
    for row in current_rows:
        theme_id = str(row.economic_theme_id)
        members = row.members or []
        themes.append(
            {
                "economic_theme_id": theme_id,
                "display_name": row.display_name,
                "lifecycle": row.lifecycle,
                "member_count": len(members),
                "market_member_count": sum(member.get("market") == market for member in members),
                "channels": {
                    view: _channel(view, row.rankings.get(view) or {}, theme_id, current, windows, values)
                    for view in VIEWS
                },
                "trail": _trail(timeline, theme_id, values),
                "market_strength": strength(theme_id),
            }
        )
    themes.sort(key=lambda theme: ((theme["display_name"] or "").casefold(), theme["economic_theme_id"]))
    return {
        "rotation_contract_version": ROTATION_CONTRACT_VERSION,
        "generation_id": str(current.generation_id),
        "published_at": now.isoformat(),
        "as_of": cutoff.isoformat(),
        "market": market,
        "reason": "newer_publication_uncaptured"
        if generation_id is None and successor is not None and successor <= as_of
        else None,
        "metrics_formula_version": current.metrics_formula_version,
        "ranking_cohorts": current.ranking_cohorts,
        "windows": {key: view for key, (view, _) in windows.items()},
        "market_strength": {
            "calc_version": CALC_VERSION,
            "last_completed_session": last_session.isoformat() if last_session else None,
            "reason": None if last_session else "calendar_unavailable",
        },
        "themes": themes,
    }


def _window(events: list[_Release], target: datetime, days: int) -> tuple[dict, _Release | None]:
    current = events[-1].header
    candidates = [release for release in events[:-1] if target - TOLERANCE <= release.at <= target]
    baseline = next((release for release in reversed(candidates) if release.header), None)
    if baseline is None:
        reason = "gap_in_history" if candidates else "baseline_unavailable"
    elif any(release.header is None for release in events[events.index(baseline) + 1 :]):
        reason = "gap_in_history"
    elif baseline.header.metrics_formula_version != current.metrics_formula_version:
        reason = "methodology_changed"
    else:
        reason = None
    header = baseline.header if baseline else None
    return {
        "days": days,
        "target_at": target.isoformat(),
        "baseline_generation_id": str(header.generation_id) if header else None,
        "baseline_published_at": baseline.at.isoformat() if baseline else None,
        "metrics_formula_version": header.metrics_formula_version if header else None,
        "ranking_cohorts": header.ranking_cohorts if header else None,
        "reason": reason,
    }, baseline


def _timeline(
    events: list[_Release], baseline: _Release | None, now: datetime
) -> list[tuple[Generation, str | None]]:
    """Captures from the 28-day baseline (or mark) to now, each with what broke before it."""

    first = (
        events.index(baseline)
        if baseline
        else bisect_left([release.at for release in events], now - timedelta(days=WINDOWS["28d"]))
    )
    timeline, pending = [], None
    for release in events[first:]:
        if release.header is None:
            pending = "gap_in_history"
            continue
        if timeline and release.header.metrics_formula_version != timeline[-1][0].metrics_formula_version:
            pending = pending or "methodology_changed"
        timeline.append((release.header, pending))
        pending = None
    return timeline


def _trail(timeline: list, theme_id: str, values: dict) -> list[dict]:
    trail, pending = [], None
    for header, broken in timeline:
        pending = pending or broken
        slot = values.get((header.generation_id, theme_id))
        if slot is None:
            if trail:
                pending = pending or "theme_absent"
            continue
        trail.append(
            {
                "generation_id": str(header.generation_id),
                "published_at": as_aware_utc(header.published_at).isoformat(),
                **{name: slot[view][index] for name, view, index in _TRAIL},
                "break_before": pending if trail else None,
            }
        )
        pending = None
    return trail


def _channel(view: str, ranking: dict, theme_id: str, current: Generation, windows: dict, values: dict) -> dict:
    percentile = ranking.get("percentile")
    now_rank = ranking.get("rank")
    changes = {}
    for key, (window, baseline) in windows.items():
        before = values.get((baseline.generation_id, theme_id)) if baseline else None
        before_percentile, before_rank = (before or {}).get(view, (None, None))
        reason = window["reason"]
        if reason is None and before is None:
            reason = "baseline_unavailable"
        elif reason is None and not (_known(current.ranking_cohorts, view) and _known(window["ranking_cohorts"], view)):
            reason = "cohort_unverified"
        elif reason is None and (percentile is None or before_percentile is None):
            reason = "channel_unavailable"
        changes[key] = {
            # Adding 0.0 turns a rounded -0.0 into 0.0.
            "percentile_change": None if reason else round(percentile - before_percentile, 6) + 0.0,
            "rank_change": None
            if reason or now_rank is None or before_rank is None
            else before_rank - now_rank,
            "baseline_percentile": before_percentile,
            "baseline_rank": before_rank,
            "reason": reason,
        }
    return {
        "percentile": percentile,
        "rank": now_rank,
        "tied_count": ranking.get("tied_count"),
        "reason": None if percentile is not None else ranking.get("reason") or "not_published",
        "changes": changes,
    }


def _market_strength(db: Session, market: str, cutoff: datetime, current_rows, calendar):
    """(theme ID -> its latest basket session by the cutoff, that session date)."""

    calendar = calendar or get_market_calendar_service()
    try:
        last = calendar.last_completed_trading_day(market, cutoff)
    except (ValueError, RuntimeError):
        return lambda _: _strength(None, False, "calendar_unavailable"), None
    in_scope = (
        Basket.market == market,
        Basket.calc_version == CALC_VERSION,
        Basket.session_date <= last,
    )
    latest = (
        select(Basket.economic_theme_id, func.max(Basket.session_date).label("session_date"))
        .where(*in_scope, Basket.economic_theme_id.in_([row.economic_theme_id for row in current_rows]))
        .group_by(Basket.economic_theme_id)
        .subquery()
    )
    rows = {
        str(row.economic_theme_id): row
        for row in db.scalars(
            select(Basket)
            .join(
                latest,
                and_(
                    Basket.economic_theme_id == latest.c.economic_theme_id,
                    Basket.session_date == latest.c.session_date,
                ),
            )
            .where(*in_scope)
        )
    }
    scan_ids = {row.scan_id for row in rows.values() if row.scan_id}
    finished = (
        {
            scan_id: as_aware_utc(at)
            for scan_id, at in db.execute(
                select(Scan.scan_id, func.coalesce(Scan.completed_at, Scan.started_at)).where(
                    Scan.scan_id.in_(scan_ids)
                )
            )
            if at is not None
        }
        if scan_ids
        else {}
    )

    def strength(theme_id: str) -> dict:
        row = rows.get(theme_id)
        scan_finished = finished.get(row.scan_id) if row and row.scan_id else None
        # The row's breadth used a scan its readers could not see by the cutoff.
        late = bool(row and row.scan_id) and (scan_finished is None or scan_finished > cutoff)
        return _strength(row, late, "basket_unavailable")

    return strength, last


def _strength(row: Basket | None, late: bool, missing_reason: str) -> dict:
    if row is None:
        return {**dict.fromkeys(_STRENGTH_FIELDS), "reason": missing_reason}
    out = {"as_of_date": row.session_date.isoformat(), "benchmark_symbol": row.benchmark_symbol}
    for length in ("21", "63"):
        horizon = (row.returns or {}).get(length) or {}
        value = horizon.get("relative_return")
        out[f"rel_return_{length}d"] = value
        out[f"rel_return_{length}d_reason"] = (
            None
            if value is not None
            else horizon.get("reason") or horizon.get("benchmark_reason") or "not_computed"
        )
    median = (row.breadth or {}).get("median_rs") or {}
    out["median_rs"] = None if late else median.get("value")
    out["median_rs_reason"] = (
        "scan_after_cutoff"
        if late
        else None
        if median.get("value") is not None
        else median.get("reason") or "not_computed"
    )
    return {**out, "eligible_count": row.eligible_count, "priced_count": row.priced_count, "reason": row.reason}


def _known(cohorts: dict | None, view: str) -> bool:
    return ((cohorts or {}).get(view) or {}).get("status") == "known"


def _best(pick, held, value):
    return value if held is None else held if value is None else pick(held, value)

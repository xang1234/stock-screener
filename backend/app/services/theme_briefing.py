"""Daily evidence briefing: per-theme changes in one market, grouped by session.

One public batch read per market. Clients filter it to their own follows, so the
server never learns who follows what, and nothing is sent anywhere: the
briefing is read in the app only. Every item is derived from stored rows, in
the digest's deterministic manner, and cites them:

* development evidence a captured publication holds that the publication
  before it did not, as a material fact, or as adverse evidence when its
  validated status or classification says so. Evidence belongs to a theme,
  not a market, so every market's briefing lists it;
* basket breadth changes of at least ``BREADTH_CHANGE_POINTS``;
* Stage 2 entrants and newly passing saved profiles between the completed
  market scans of two consecutive sessions. A profile pass counts only when
  both scans ran the same strategy.

A publication's items belong to the last session that had closed when it was
published, a scan's to the session it is dated to. An item is keyed by
(theme, market, session, type, evidence or security ID), merges followed, so a
replayed day or a republished generation yields it once. Direction is never
inferred: published developments carry no validated bullish or bearish label.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.scanning.signature import (
    build_scan_signature_payload,
    hash_scan_signature,
)
from app.infra.db.models.feature_store import StockFeatureDaily
from app.models.scan_result import ScanResult
from app.models.theme_basket import EconomicThemeBasketSession as Basket
from app.models.theme_history import EconomicThemeHistoryGeneration as Generation
from app.models.theme_history import EconomicThemeHistoryObservation as Observation
from app.models.theme_intelligence import ThemeDevelopmentObservation as Development
from app.services.economic_theme_read_service import (
    EconomicThemeReader,
    EconomicThemeReadError,
)
from app.services.theme_baskets import CALC_VERSION, _session_scans
from app.services.theme_event_state import CONFLICTING_STATUSES
from app.services.theme_history import _uncaptured_releases
from app.services.theme_market import _scan_symbol, _scan_view
from app.services.theme_research import _citation, _resolve_redirects
from app.utils.datetime_utils import as_aware_utc
from app.wiring.bootstrap import get_market_calendar_service

BRIEFING_CONTRACT_VERSION = "economic-theme-briefing-v1"
DEFAULT_DAYS = 7
MAX_DAYS = 14
# Change in pct_above_50ma, in percentage points, that makes a breadth item.
BREADTH_CHANGE_POINTS = 10.0
ITEM_TYPES = ("adverse_evidence", "material_fact", "breadth_change", "stage2_entry", "profile_pass")
_SCAN_TYPES = ("stage2_entry", "profile_pass")
_BREADTH_FIELDS = ("metric", "sessions", "value", "valid_count", "eligible_count", "added_count", "removed_count")


class ThemeBriefingUnavailable(RuntimeError):
    pass


def read_briefing(
    db: Session, *, market: str, as_of: datetime, days: int = DEFAULT_DAYS, calendar=None
) -> dict:
    """The last ``days`` sessions completed by ``as_of``, newest first."""

    calendar = calendar or get_market_calendar_service()
    as_of = as_aware_utc(as_of)
    headers = db.execute(
        select(
            Generation.generation_id,
            Generation.parent_generation_id,
            Generation.published_at,
            Generation.redirects,
        )
        .where(Generation.published_at <= as_of)
        .order_by(Generation.published_at, Generation.generation_id)
    ).all()
    released = [as_aware_utc(header.published_at) for header in headers]
    try:
        last = calendar.last_completed_trading_day(market, as_of)
        sessions = calendar.trading_days(market, last - timedelta(days=2 * days + 10), last)[-days - 1 :]
        floor = datetime.combine(sessions[1] - timedelta(days=1), time.min, tzinfo=timezone.utc)
        published = [
            (index, session)
            for index in range(bisect_right(released, floor), len(headers))
            if (session := calendar.last_completed_trading_day(market, released[index])) >= sessions[1]
        ]
    except (ValueError, RuntimeError):
        raise ThemeBriefingUnavailable("calendar_unavailable") from None
    window = sessions[1:]
    canonical = _resolve_redirects([row for header in headers for row in header.redirects])
    by_id = {header.generation_id: (header, at) for header, at in zip(headers, released)}

    scans = _session_scans(db, market, calendar, sessions, as_of)
    membership = {}
    for day in window:
        if day in scans:
            finished = as_aware_utc(scans[day].completed_at or scans[day].started_at)
            index = bisect_right(released, finished) - 1
            membership[day] = headers[index].generation_id if index >= 0 else None
    baskets = [
        row
        for row in db.scalars(
            select(Basket)
            .where(
                Basket.market == market,
                Basket.calc_version == CALC_VERSION,
                Basket.session_date >= window[0],
                Basket.session_date <= window[-1],
            )
            .order_by(Basket.session_date, Basket.economic_theme_id)
        )
        if abs((row.breadth_change or {}).get("value") or 0) >= BREADTH_CHANGE_POINTS
    ]
    wanted = {headers[index].generation_id for index, _ in published}
    wanted |= {headers[index - 1].generation_id for index, _ in published if index}
    wanted |= {generation_id for generation_id in membership.values() if generation_id}
    wanted |= {row.generation_id for row in baskets}
    observations = defaultdict(list)
    for row in db.execute(
        select(
            Observation.generation_id,
            Observation.economic_theme_id,
            Observation.display_name,
            Observation.source_refs,
            Observation.members,
        )
        .where(Observation.generation_id.in_(wanted))
        .order_by(Observation.generation_id, Observation.economic_theme_id)
    ):
        observations[row.generation_id].append(row)
    names = {
        (generation_id, str(row.economic_theme_id)): row.display_name
        for generation_id, rows in observations.items()
        for row in rows
    }

    items: dict[tuple, dict] = {}
    suppressed: dict[date, list[dict]] = defaultdict(list)
    degraded: list[str] = []

    missing = _uncaptured_releases()
    baseline_at = released[published[0][0] - 1] if published and published[0][0] else floor
    uncaptured_times = [
        as_aware_utc(at)
        for at in db.scalars(
            select(missing.c.published_at).where(
                missing.c.published_at > baseline_at,
                missing.c.published_at <= as_of,
            )
        )
    ]
    if any(
        (published and published[0][0] and at < released[published[0][0]])
        or calendar.last_completed_trading_day(market, at) >= sessions[1]
        for at in uncaptured_times
    ):
        degraded.append("history_gap")

    def add(theme_id, generation_id, day, item_type, ref, detail, scan_id=None) -> None:
        theme = canonical.get(str(theme_id), str(theme_id))
        key = (theme, day, item_type, str(ref))
        if key in items:
            return
        published_at = by_id[generation_id][1] if generation_id in by_id else None
        items[key] = {
            "item_id": "|".join((theme, market, day.isoformat(), item_type, str(ref))),
            "item_type": item_type,
            "item_ref_id": str(ref),
            "economic_theme_id": theme,
            "published_economic_theme_id": str(theme_id),
            "display_name": names.get((generation_id, theme)) or names.get((generation_id, str(theme_id))),
            "market": market,
            "session_date": day.isoformat(),
            "generation_id": str(generation_id),
            "published_at": published_at.isoformat() if published_at else None,
            "scan_id": scan_id,
            "detail": detail,
        }

    fresh = []
    for index, day in published:
        if not index:
            degraded.append("history_baseline_unavailable")
            continue
        header, before = headers[index], headers[index - 1]
        has_intervening_gap = any(released[index - 1] < at < released[index] for at in uncaptured_times)
        if header.parent_generation_id not in (None, before.generation_id) or has_intervening_gap:
            degraded.append("history_gap")
            continue
        seen = defaultdict(set)
        for row in observations[before.generation_id]:
            seen[canonical.get(str(row.economic_theme_id), str(row.economic_theme_id))].update(
                _development_ids(row)
            )
        for row in observations[header.generation_id]:
            theme = canonical.get(str(row.economic_theme_id), str(row.economic_theme_id))
            fresh += [
                (row.economic_theme_id, header.generation_id, day, ref)
                for ref in _development_ids(row)
                if ref not in seen[theme]
            ]
    frozen = _frozen_developments(db, {generation_id for _, generation_id, _, _ in fresh})
    missing_refs = {ref for _, generation_id, _, ref in fresh if (generation_id, ref) not in frozen}
    developments = (
        {
            row.id: row
            for row in db.scalars(
                select(Development).where(Development.id.in_(missing_refs))
            )
        }
        if missing_refs
        else {}
    )
    for theme_id, generation_id, day, ref in fresh:
        pinned = frozen.get((generation_id, ref))
        if pinned is not None:
            evidence = _evidence_from_payload(pinned)
        else:
            row = developments.get(ref)
            if row is None:
                degraded.append("development_unavailable")
                continue
            evidence = _evidence(row)
        if evidence is not None:
            kind, detail = evidence
            add(theme_id, generation_id, day, kind, ref, detail)

    for row in baskets:
        change = row.breadth_change
        add(
            row.economic_theme_id,
            row.generation_id,
            row.session_date,
            "breadth_change",
            change["metric"],
            {field: change.get(field) for field in _BREADTH_FIELDS},
            row.scan_id,
        )

    symbols = sorted(
        {
            symbol
            for generation_id in set(membership.values()) - {None}
            for row in observations[generation_id]
            for member in row.members
            if member.get("market") == market and (symbol := _scan_symbol(member))
        }
    )
    values = {scan.scan_id: _stages_and_passes(db, scan, symbols) for scan in scans.values()}
    for previous_day, day in zip(sessions, window):
        scan, before = scans.get(day), scans.get(previous_day)
        reason = (
            "no_scan_for_session"
            if scan is None
            else "no_previous_session_scan"
            if before is None
            else None
            if membership[day]
            else "membership_unavailable"
        )
        if reason:
            suppressed[day] += [{"item_type": kind, "reason": reason} for kind in _SCAN_TYPES]
            continue
        same_profile = _profile(scan) == _profile(before)
        if not same_profile:
            suppressed[day].append(
                {
                    "item_type": "profile_pass",
                    "reason": "strategy_changed",
                    "scan_id": scan.scan_id,
                    "previous_scan_id": before.scan_id,
                }
            )
        now_values, then_values = values[scan.scan_id], values[before.scan_id]
        missing_by_theme: dict[str, int] = defaultdict(int)
        for row in observations[membership[day]]:
            theme = canonical.get(str(row.economic_theme_id), str(row.economic_theme_id))
            for member in row.members:
                if member.get("market") != market:
                    continue
                symbol = _scan_symbol(member)
                if symbol not in now_values or symbol not in then_values:
                    missing_by_theme[theme] += 1
                    continue
                (stage, passes), (previous_stage, previously_passed) = now_values[symbol], then_values[symbol]
                security = {
                    "security_id": member["security_id"],
                    "canonical_symbol": member["canonical_symbol"],
                }
                if stage == 2 and previous_stage not in (None, 2):
                    add(
                        row.economic_theme_id,
                        membership[day],
                        day,
                        "stage2_entry",
                        member["security_id"],
                        {
                            **security,
                            "previous_stage": previous_stage,
                            "stage": 2,
                            "previous_scan_id": before.scan_id,
                        },
                        scan.scan_id,
                    )
                if same_profile and passes is True and previously_passed is False:
                    add(
                        row.economic_theme_id,
                        membership[day],
                        day,
                        "profile_pass",
                        member["security_id"],
                        {**security, "previous_scan_id": before.scan_id},
                        scan.scan_id,
                    )
        for theme, missing_count in sorted(missing_by_theme.items()):
            suppressed[day].append(
                {
                    "item_type": "stage2_entry",
                    "reason": "member_scan_unavailable",
                    "economic_theme_id": theme,
                    "missing_count": missing_count,
                }
            )

    grouped = defaultdict(list)
    for item in items.values():
        grouped[item["session_date"]].append(item)
    latest_scan = scans[max(scans)] if scans else None
    scan_view = _scan_view(latest_scan, market, calendar, as_of) if latest_scan else None
    basket_day = max((row.session_date for row in baskets), default=None)
    latest = headers[-1] if headers else None
    return {
        "briefing_contract_version": BRIEFING_CONTRACT_VERSION,
        "delivery": "in_app",
        "market": market,
        "as_of": as_of.isoformat(),
        "days": days,
        "generation_id": str(latest.generation_id) if latest else None,
        "published_at": released[-1].isoformat() if latest else None,
        "market_data": {
            "last_completed_session": last.isoformat(),
            "scan_id": latest_scan.scan_id if latest_scan else None,
            "scan_as_of_date": scan_view["as_of_date"] if scan_view else None,
            "is_stale": scan_view["is_stale"] if scan_view else True,
            "missed_sessions": scan_view["missed_sessions"] if scan_view else None,
            "reason": scan_view["stale_reason"] if scan_view else "no_scan_in_window",
            "basket_session_date": basket_day.isoformat() if basket_day else None,
        },
        "redirects": [
            {"source_theme_id": source, "canonical_theme_id": target}
            for source, target in sorted(canonical.items())
        ],
        "sessions": [
            {
                "session_date": day.isoformat(),
                "items": sorted(grouped[day.isoformat()], key=_order),
                "suppressed": suppressed[day],
            }
            for day in reversed(window)
        ],
        "degraded_reasons": list(dict.fromkeys(degraded)),
    }


def _development_ids(row) -> list:
    return (row.source_refs or {}).get("development_observation_ids") or []


def _frozen_developments(db: Session, generation_ids: set) -> dict[tuple, dict]:
    """Read frozen development payloads from sealed generation bundles when still present."""

    if not generation_ids:
        return {}
    reader = EconomicThemeReader(db)
    frozen: dict[tuple, dict] = {}
    for generation_id in sorted(generation_ids):
        try:
            catalog = reader.read_catalog(generation_id)
        except EconomicThemeReadError:
            continue
        for theme in catalog.get("themes", ()):
            for dev in theme.get("developments", ()):
                obs_id = dev.get("observation_id")
                if obs_id is not None and "classification" in dev and "facts" in dev:
                    frozen[(generation_id, obs_id)] = dev
    return frozen


def _evidence_from_payload(payload: dict) -> tuple[str, dict] | None:
    facts = payload.get("facts") or {}
    status = facts.get("status")
    classification = payload.get("classification")
    support = payload.get("development_support")
    adverse = (
        "contradiction"
        if classification == "contradiction"
        else f"status_{status}"
        if status in CONFLICTING_STATUSES
        else None
    )
    if adverse is None and (support != "present" or classification == "repeated_coverage"):
        return None
    citations = [_citation(value) for value in payload.get("citations") or []]
    return "adverse_evidence" if adverse else "material_fact", {
        "observation_id": payload.get("observation_id"),
        "summary": facts.get("summary"),
        "status": status,
        "classification": classification,
        "analysis_channel": payload.get("analysis_channel"),
        "adverse_reason": adverse,
        "direction": None,
        "direction_reason": "no_validated_direction_label",
        "citations": citations,
        "citation_reason": None if citations else "citation_unavailable",
    }


def _evidence(row: Development) -> tuple[str, dict] | None:
    """(item type, detail), or None for a development that reports nothing new."""

    return _evidence_from_payload(
        {
            "observation_id": row.id,
            "analysis_channel": row.analysis_channel,
            "development_support": row.development_support,
            "classification": row.classification,
            "facts": row.facts or {},
            "citations": row.citations or [],
        }
    )


def _stages_and_passes(db: Session, scan, symbols: list[str]) -> dict[str, tuple]:
    """Each listed symbol's (stage, passes_template) in the scan, as stored.

    Reads only the two fields the briefing compares, from the scan's own rows
    or, for a snapshot-backed scan, its feature run's.
    """

    if not symbols:
        return {}
    if scan.feature_run_id is not None:
        details = StockFeatureDaily.details_json
        query = select(StockFeatureDaily.symbol, details["stage"], details["passes_template"].as_boolean()).where(
            StockFeatureDaily.run_id == scan.feature_run_id, StockFeatureDaily.symbol.in_(symbols)
        )
    else:
        query = select(ScanResult.symbol, ScanResult.stage, ScanResult.details["passes_template"].as_boolean()).where(
            ScanResult.scan_id == scan.scan_id, ScanResult.symbol.in_(symbols)
        )
    return {symbol: (stage, passes) for symbol, stage, passes in db.execute(query)}


def _profile(scan) -> str:
    """The scan's strategy: screeners, composite method and criteria, whatever its universe."""

    return hash_scan_signature(
        build_scan_signature_payload(
            universe_type="market",
            screeners=scan.screener_types,
            composite_method=scan.composite_method,
            criteria=scan.criteria,
        )
    )


def _order(item: dict) -> tuple:
    return (
        (item["display_name"] or "").casefold(),
        item["economic_theme_id"],
        ITEM_TYPES.index(item["item_type"]),
        item["item_ref_id"],
    )

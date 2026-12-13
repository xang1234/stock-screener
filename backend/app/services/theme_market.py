"""A published theme's companies in one market, joined to a completed scan.

Reads only: a missing or stale scan is reported, never started. Rows come
from where the scan stores them, the feature store for a scan bound to a
feature run and ``scan_results`` otherwise, as the Scan page reads them.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.scanning.filter_expression_evaluator import scan_result_values
from app.infra.db.repositories.feature_store_repo import SqlFeatureStoreRepository
from app.infra.db.repositories.scan_result_repo import SqlScanResultRepository
from app.models.scan_result import Scan
from app.services.daily_snapshot_service import latest_completed_scan
from app.services.theme_research import read_theme_research
from app.use_cases.scanning.create_scan import published_source_of
from app.utils.datetime_utils import as_aware_utc
from app.wiring.bootstrap import get_market_calendar_service

COMPANIES_CONTRACT_VERSION = "economic-theme-companies-v1"
_NO_SCAN = "no_completed_market_scan"
_SETUP_FIELDS = {
    "pattern": "se_pattern_primary",
    "score": "se_setup_score",
    "ready": "se_setup_ready",
    "pivot_price": "se_pivot_price",
}


class ScanNotFound(LookupError):
    """The pinned scan does not exist."""


class ScanIncompatible(ValueError):
    """The pinned scan exists but cannot answer this market's read."""


def read_theme_companies(
    db: Session,
    economic_theme_id: str,
    *,
    market: str,
    generation_id: UUID | None = None,
    scan_id: str | None = None,
    calendar=None,
    now: datetime | None = None,
) -> dict | None:
    """None when the theme is not live in the generation, merges followed."""

    detail = read_theme_research(db, generation_id).detail_view(economic_theme_id)
    if detail is None:
        return None
    scan = _pinned_scan(db, scan_id, market) if scan_id else latest_completed_scan(db, market)
    theme = detail["theme"]
    groups = theme["exposures"]
    members = [group for group in groups or [] if group["market"] == market]
    # The scan's spelling of each member's symbol, empty when it has none.
    symbols = [(group["canonical_symbol"] or "").strip().upper() for group in members]
    found = _scan_values(db, scan, [symbol for symbol in symbols if symbol])
    missing = _NO_SCAN if scan is None else "not_in_scan"
    companies = [
        _company(
            group,
            found.get(symbol),
            missing if symbol else group["symbol_reason"] or "symbol_unavailable",
        )
        for group, symbol in zip(members, symbols)
    ]
    matched = sum(row["status"] == "matched" for row in companies)
    unavailable = symbols.count("")
    counted = scan is not None and groups is not None
    exposure = theme["exposure"]
    by_market = exposure["security_count_by_market"]
    return {
        "companies_contract_version": COMPANIES_CONTRACT_VERSION,
        "generation_id": detail["generation_id"],
        "published_at": detail["published_at"],
        "as_of": detail["as_of"],
        "requested_economic_theme_id": detail["requested_economic_theme_id"],
        "economic_theme_id": detail["economic_theme_id"],
        "market": market,
        "scan_status": "unavailable" if scan is None else "available",
        "scan_reason": _NO_SCAN if scan is None else None,
        "scan": None
        if scan is None
        else _scan_view(
            scan,
            market,
            calendar or get_market_calendar_service(),
            now or datetime.now(timezone.utc),
        ),
        "coverage": {
            "total_theme_securities": exposure["security_count"],
            "market_securities": None if groups is None else len(members),
            "matched_in_scan": matched if counted else None,
            "missing_from_scan": len(members) - matched - unavailable if counted else None,
            "symbol_unavailable_in_market": None if groups is None else unavailable,
            "unresolved_exposure_count": exposure["unresolved_exposure_count"],
            "excluded_other_market_count": None
            if by_market is None
            else sum(count for code, count in by_market.items() if code != market),
            "reason": None if groups is not None else "exposures_not_published",
        },
        "companies": companies,
    }


def _pinned_scan(db: Session, scan_id: str, market: str) -> Scan:
    scan = db.scalar(select(Scan).where(Scan.scan_id == scan_id))
    if scan is None:
        raise ScanNotFound("scan_not_found")
    if scan.status != "completed":
        raise ScanIncompatible("scan_not_completed")
    # A symbol-list scan built from a published snapshot names its market there.
    scan_market = scan.universe_market or (published_source_of(scan) or {}).get("market")
    if scan_market != market:
        raise ScanIncompatible("scan_market_mismatch")
    return scan


def _scan_values(db: Session, scan: Scan | None, symbols: list[str]) -> dict[str, dict]:
    """One batch read of the scan's rows for ``symbols``, keyed by symbol."""

    if scan is None or not symbols:
        return {}
    if scan.feature_run_id is not None:
        items = SqlFeatureStoreRepository(db).get_by_symbols_for_run(
            scan.feature_run_id, symbols
        )
    else:
        items = SqlScanResultRepository(db).get_by_symbols(scan.scan_id, symbols)
    return {symbol: scan_result_values(item) for symbol, item in items.items()}


def _company(group: dict, values: dict | None, missing_reason: str) -> dict:
    found = values is not None
    values = values or {}
    setup = {key: values.get(field) for key, field in _SETUP_FIELDS.items()}
    passes = values.get("passes_template")
    return {
        "security_id": group["security_id"],
        "canonical_symbol": group["canonical_symbol"],
        "market": group["market"],
        "exposures": group["exposures"],
        "status": "matched" if found else "unknown",
        "reason": None if found else missing_reason,
        "passes": passes if isinstance(passes, bool) else None,
        "rating": values.get("rating"),
        "composite_score": values.get("composite_score"),
        "rs_rating": values.get("rs_rating"),
        "stage": values.get("stage"),
        "stage_name": values.get("stage_name"),
        "price": values.get("current_price"),
        "currency": values.get("currency"),
        "setup": setup if any(value is not None for value in setup.values()) else None,
    }


def _scan_view(scan: Scan, market: str, calendar, now: datetime) -> dict:
    run = scan.feature_run
    as_of: date | None = run.as_of_date if run is not None else None
    # A snapshot scan copies its run's rows, so it keeps no run but names its session.
    published_as_of = (published_source_of(scan) or {}).get("as_of_date")
    if as_of is None and published_as_of:
        as_of = date.fromisoformat(published_as_of)
    missed: int | None = None
    try:
        if as_of is None and scan.completed_at is not None:
            # The last session whose bars were final when the scan finished.
            as_of = calendar.last_completed_trading_day(
                market, as_aware_utc(scan.completed_at)
            )
        if as_of is None:
            reason = "scan_date_unavailable"
        else:
            expected = calendar.last_completed_trading_day(market, now)
            missed = len(
                calendar.trading_days(market, as_of + timedelta(days=1), expected)
            )
            reason = "stale_after_missed_session" if missed else None
    # MarketCalendarService reports a date it cannot answer with these.
    except (ValueError, RuntimeError):
        reason = "calendar_unavailable"
    return {
        "scan_id": scan.scan_id,
        "completed_at": None
        if scan.completed_at is None
        else as_aware_utc(scan.completed_at).isoformat(),
        "as_of_date": None if as_of is None else as_of.isoformat(),
        "universe_type": scan.universe_type,
        "universe_market": scan.universe_market,
        "screener_types": scan.screener_types,
        "composite_method": scan.composite_method,
        "feature_run_id": scan.feature_run_id,
        "is_stale": None if missed is None else missed > 0,
        "missed_sessions": missed,
        "stale_reason": reason,
    }

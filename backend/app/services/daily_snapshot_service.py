"""Aggregated Daily Snapshot payload for server mode.

Mirrors the static-site ``home.json`` bundle so the Daily Snapshot tab renders
from a single request (key-market cards, top scan candidates, leaders in
leading groups, top groups, freshness dates) instead of ~14 round-trips.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from time import monotonic
from typing import Any, Callable, Iterator

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.domain.common.query import FilterSpec, PageSpec, SortOrder, SortSpec
from app.domain.markets.catalog import get_market_catalog
from app.domain.relative_strength import GROUP_AVG_RS_FIELDS
from app.domain.scanning.default_filters import resolve_default_scan_filters
from app.domain.scanning.filter_expression_model import QuerySpec
from app.domain.scanning.materialization import (
    resolve_opportunity_state_capability,
)
from app.domain.scanning.opportunity_state import ActionState
from app.domain.scanning.opportunity_summary import OpportunityStateSummaryReader
from app.domain.scanning.leadership_policy import (
    LEADERS_MAX_GROUP_RANK,
    LEADERS_MIN_RS_RATING,
    LEADERS_PRIMARY_SORT_FIELD,
)
from app.infra.serialization import json_safe
from app.models.market_breadth import MarketBreadth
from app.models.market_exposure import MarketExposure
from app.models.scan_result import Scan
from app.schemas.scanning import ScanResultItem
from app.services.group_ranking_payloads import group_snapshot_metadata
from app.services.key_market_history import build_key_market_entries
from app.services.market_exposure_service import build_exposure_payload
from app.services.redis_pool import get_redis_client
from app.services.snapshot_date_coherence import (
    SnapshotSectionDates,
    build_snapshot_freshness,
)
from app.use_cases.scanning.get_scan_results import GetScanResultsQuery

logger = logging.getLogger(__name__)

DAILY_SNAPSHOT_SCHEMA_VERSION = 7
DAILY_SNAPSHOT_CACHE_TTL_SECONDS = 600
DAILY_SNAPSHOT_TOP_RESULTS = 20
ACTION_STATE_VALUES = tuple(state.value for state in ActionState)
TOP_GROUPS_LIMIT = 10
DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES = 32

# The filter field the snapshot constrains against the per-market default
# ``minVolume``. It has to be an indexed feature-store field: without an index
# the planner re-parses ``details_json`` for every row of the run and the build
# blows past the client timeout. ``test_feature_store_index_drift`` asserts this
# exact field is covered by a migration, so changing it here fails that test
# instead of silently reintroducing the full scan.
VOLUME_FILTER_FIELD = "volume"



@dataclass(frozen=True)
class _DailySnapshotMemoryCacheEntry:
    payload_json: str
    etag: str
    expires_at: float


_daily_snapshot_memory_cache: dict[str, _DailySnapshotMemoryCacheEntry] = {}
# FastAPI serves sync endpoints from a thread pool; pruning iterates the dict.
_memory_cache_lock = threading.Lock()

# Per-key build locks with their holder/waiter counts, removed once unused.
_build_locks: dict[str, tuple[threading.Lock, int]] = {}
_build_locks_guard = threading.Lock()


def daily_snapshot_cache_key(
    market: str,
    scan_id: str | None,
    *,
    derived_outputs: str | None = None,
) -> str:
    """Cache key scoped to the scan run, so a new run invalidates immediately.

    ``derived_outputs`` (see ``derived_outputs_version``) also switches the key
    when breadth or exposure land, since both now finish after the scan.
    """
    key = (
        f"daily_snapshot:v{DAILY_SNAPSHOT_SCHEMA_VERSION}"
        f":{market.upper()}:{scan_id or 'no-scan'}"
    )
    return f"{key}:{derived_outputs}" if derived_outputs else key


def derived_outputs_version(db: Session, market: str) -> str:
    """Version of the late (post-scan) inputs of a Daily Snapshot.

    The payload takes only the date from breadth, but exposure's values, and a
    same-date rerun rewrites the exposure row in place: so exposure is
    versioned by its last write, which also moves on each new date.
    """
    code = market.upper()

    def latest(column):
        return (
            select(func.max(column))
            .where(column.class_.market == code)
            .scalar_subquery()
        )

    breadth, exposure = db.execute(
        select(latest(MarketBreadth.date), latest(MarketExposure.updated_at))
    ).one()

    def text(value) -> str:
        return str(value) if value is not None else "none"

    return f"b={text(breadth)};e={text(exposure)}"


def daily_snapshot_etag(payload_json: str) -> str:
    return 'W/"{}"'.format(hashlib.sha1(payload_json.encode("utf-8")).hexdigest())


def serialize_daily_snapshot_payload(payload: dict[str, Any]) -> str:
    """Serialize Daily Snapshot payloads as browser-parseable strict JSON."""
    return json.dumps(
        json_safe(payload),
        allow_nan=False,
        separators=(",", ":"),
    )


def _prune_daily_snapshot_memory_cache(now: float) -> None:
    """Call with ``_memory_cache_lock`` held."""
    expired_keys = [
        key
        for key, entry in _daily_snapshot_memory_cache.items()
        if entry.expires_at <= now
    ]
    for key in expired_keys:
        _daily_snapshot_memory_cache.pop(key, None)


def get_daily_snapshot_memory_cache(
    cache_key: str, *, now: float | None = None
) -> str | None:
    now = monotonic() if now is None else now
    with _memory_cache_lock:
        entry = _daily_snapshot_memory_cache.get(cache_key)
        if entry is None:
            return None
        if entry.expires_at <= now:
            _daily_snapshot_memory_cache.pop(cache_key, None)
            return None
        return entry.payload_json


def set_daily_snapshot_memory_cache(
    cache_key: str,
    payload_json: str,
    *,
    ttl_seconds: int = DAILY_SNAPSHOT_CACHE_TTL_SECONDS,
    now: float | None = None,
) -> None:
    now = monotonic() if now is None else now
    entry = _DailySnapshotMemoryCacheEntry(
        payload_json=payload_json,
        etag=daily_snapshot_etag(payload_json),
        expires_at=now + ttl_seconds,
    )
    with _memory_cache_lock:
        _prune_daily_snapshot_memory_cache(now)
        if (
            cache_key not in _daily_snapshot_memory_cache
            and len(_daily_snapshot_memory_cache) >= DAILY_SNAPSHOT_MEMORY_CACHE_MAX_ENTRIES
        ):
            _daily_snapshot_memory_cache.pop(next(iter(_daily_snapshot_memory_cache)), None)
        _daily_snapshot_memory_cache[cache_key] = entry


def _clear_daily_snapshot_memory_cache() -> None:
    with _memory_cache_lock:
        _daily_snapshot_memory_cache.clear()


def _decode_cached_payload(cached: Any) -> str | None:
    if not cached:
        return None
    return cached.decode("utf-8") if isinstance(cached, bytes) else cached


def _read_daily_snapshot_redis_cache(
    cache_key: str,
    *,
    redis: Any,
    now: float | None = None,
) -> str | None:
    try:
        payload_json = _decode_cached_payload(redis.get(cache_key))
    except Exception as exc:  # noqa: BLE001 - cache read failures should degrade to rebuilds.
        logger.warning("Daily snapshot cache read failed: %s", exc)
        return None
    if payload_json is not None:
        try:
            ttl_seconds = redis.ttl(cache_key)
        except Exception as exc:  # noqa: BLE001 - TTL failures should not block Redis hits.
            logger.warning("Daily snapshot cache TTL read failed: %s", exc)
        else:
            if not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
                logger.warning(
                    "Daily snapshot cache entry has no positive TTL; refreshing: %s",
                    ttl_seconds,
                )
                return None
            set_daily_snapshot_memory_cache(
                cache_key,
                payload_json,
                ttl_seconds=ttl_seconds,
                now=now,
            )
    return payload_json


def _write_daily_snapshot_redis_cache(
    cache_key: str,
    payload_json: str,
    *,
    redis: Any | None,
) -> None:
    if redis is None:
        return
    try:
        redis.setex(cache_key, DAILY_SNAPSHOT_CACHE_TTL_SECONDS, payload_json)
    except Exception as exc:  # noqa: BLE001 - cache write failures should not fail requests.
        logger.warning("Daily snapshot cache write failed: %s", exc)


@contextmanager
def _single_flight(cache_key: str) -> Iterator[None]:
    """Serialize builds of one key, so concurrent misses build it once."""
    with _build_locks_guard:
        lock, users = _build_locks.get(cache_key, (threading.Lock(), 0))
        _build_locks[cache_key] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _build_locks_guard:
            lock, users = _build_locks[cache_key]
            if users == 1:
                del _build_locks[cache_key]
            else:
                _build_locks[cache_key] = (lock, users - 1)


def get_or_build_daily_snapshot_payload(
    cache_key: str,
    build_payload_json: Callable[[], str],
    *,
    redis_client_factory: Callable[[], Any | None] = get_redis_client,
    now: float | None = None,
) -> str:
    payload_json = get_daily_snapshot_memory_cache(cache_key, now=now)
    if payload_json is not None:
        return payload_json
    with _single_flight(cache_key):
        # A build that held the lock before us has filled the cache.
        payload_json = get_daily_snapshot_memory_cache(cache_key, now=now)
        if payload_json is not None:
            return payload_json
        return _load_or_build_daily_snapshot_payload(
            cache_key,
            build_payload_json,
            redis_client_factory=redis_client_factory,
            now=now,
        )


def get_or_build_daily_snapshot(
    cache_key: str,
    build_payload_json: Callable[[], str],
    *,
    redis_client_factory: Callable[[], Any | None] = get_redis_client,
    now: float | None = None,
) -> tuple[str, str]:
    """``(payload_json, etag)``; the etag is hashed once per memory-cache fill."""
    payload_json = get_or_build_daily_snapshot_payload(
        cache_key,
        build_payload_json,
        redis_client_factory=redis_client_factory,
        now=now,
    )
    with _memory_cache_lock:
        entry = _daily_snapshot_memory_cache.get(cache_key)
    # ``==`` short-circuits on identity, which a memory hit always has.
    if entry is not None and entry.payload_json == payload_json:
        return payload_json, entry.etag
    return payload_json, daily_snapshot_etag(payload_json)


def _load_or_build_daily_snapshot_payload(
    cache_key: str,
    build_payload_json: Callable[[], str],
    *,
    redis_client_factory: Callable[[], Any | None],
    now: float | None,
) -> str:
    try:
        redis = redis_client_factory()
    except Exception as exc:  # noqa: BLE001 - Redis outages should fall back to rebuilding.
        logger.warning("Daily snapshot cache client acquisition failed: %s", exc)
        redis = None
    if redis is not None:
        payload_json = _read_daily_snapshot_redis_cache(cache_key, redis=redis, now=now)
        if payload_json is not None:
            return payload_json

    payload_json = build_payload_json()
    _write_daily_snapshot_redis_cache(cache_key, payload_json, redis=redis)
    set_daily_snapshot_memory_cache(cache_key, payload_json, now=now)
    return payload_json


def latest_completed_scan(db: Session, market: str) -> Scan | None:
    return (
        db.query(Scan)
        .filter(
            Scan.status == "completed",
            Scan.universe_market == market.upper(),
            Scan.represents_market_view(),
        )
        .order_by(*Scan.newest_first())
        .first()
    )


def _scan_freshness(scan: Scan | None) -> dict[str, Any]:
    if scan is None:
        return {
            "scan_id": None,
            "scan_as_of_date": None,
            "scan_published_at": None,
        }
    run = scan.feature_run
    as_of = run.as_of_date.isoformat() if run is not None and run.as_of_date else None
    if as_of is None and scan.completed_at is not None:
        as_of = scan.completed_at.date().isoformat()
    published_at = None
    if run is not None and run.published_at is not None:
        published_at = run.published_at.isoformat()
    elif scan.completed_at is not None:
        published_at = scan.completed_at.isoformat()
    return {
        "scan_id": scan.scan_id,
        "scan_as_of_date": as_of,
        "scan_published_at": published_at,
    }


def _snapshot_anchor_date(scan: Scan | None) -> date | None:
    if scan is None:
        return None
    run = scan.feature_run
    if run is None or run.as_of_date is None:
        return None
    return run.as_of_date


def _query_scan_rows(
    *,
    uow: Any,
    use_case: Any,
    scan_id: str,
    filters: FilterSpec,
    sort: SortSpec | None = None,
    per_page: int = DAILY_SNAPSHOT_TOP_RESULTS,
    include_sparklines: bool = True,
) -> list[dict[str, Any]]:
    query = GetScanResultsQuery(
        scan_id=scan_id,
        query_spec=QuerySpec.from_filter_spec(
            filters,
            sort=sort
            or SortSpec(field=LEADERS_PRIMARY_SORT_FIELD, order=SortOrder.DESC),
            page=PageSpec(page=1, per_page=per_page),
        ),
        include_sparklines=include_sparklines,
        include_setup_payload=False,
        # Every caller shows only the rows, so skip both COUNT(*) queries.
        include_counts=False,
    )
    result = use_case.execute(uow, query)
    return [
        ScanResultItem.from_domain(item, include_setup_payload=False).model_dump(
            mode="json"
        )
        for item in result.page.items
    ]


def _empty_correction_survivor_summary(*, available: bool) -> dict[str, Any]:
    return {
        "available": available,
        "complete": available,
        "count": 0,
        "counts_by_action_state": {state: 0 for state in ACTION_STATE_VALUES},
        "rows": [],
    }


def _read_opportunity_summary(reader: Any, scan: Scan):
    if scan.feature_run_id is not None:
        return reader.for_feature_run(scan.feature_run_id)
    return reader.for_scan(scan.scan_id)


def _build_correction_survivor_summary(
    *,
    scan: Scan | None,
    uow: Any,
    scan_results_use_case: Any,
    opportunity_summary_reader: OpportunityStateSummaryReader | None = None,
) -> dict[str, Any]:
    if scan is None or not resolve_opportunity_state_capability(
        feature_run_id=scan.feature_run_id,
        feature_run_config=(
            scan.feature_run.config_json if scan.feature_run is not None else None
        ),
        scan_metadata=scan.metadata_json,
    ):
        return _empty_correction_survivor_summary(available=False)

    survivor_filters = FilterSpec().add_boolean("correction_survivor", True)
    rows = _query_scan_rows(
        uow=uow,
        use_case=scan_results_use_case,
        scan_id=scan.scan_id,
        filters=survivor_filters,
        sort=SortSpec(field="resilience_score", order=SortOrder.DESC),
        per_page=DAILY_SNAPSHOT_TOP_RESULTS,
        include_sparklines=True,
    )

    if opportunity_summary_reader is None:
        with uow:
            aggregate = _read_opportunity_summary(uow.opportunity_summaries, scan)
    else:
        aggregate = _read_opportunity_summary(opportunity_summary_reader, scan)
    counts_by_action_state = {
        state.value: aggregate.survivor_action_state_counts[state]
        for state in ActionState
    }

    return {
        "available": True,
        "complete": True,
        "count": aggregate.survivor_count,
        "counts_by_action_state": counts_by_action_state,
        "rows": rows,
    }


def _build_top_groups(
    db: Session,
    market: str,
    *,
    as_of_date: date | None,
) -> tuple[list[dict[str, Any]], str | None]:
    from app.wiring.bootstrap import get_group_rank_service

    if not get_market_catalog().get(market).capabilities.group_rankings:
        return [], None
    rankings = get_group_rank_service().get_current_rankings(
        db,
        limit=TOP_GROUPS_LIMIT,
        market=market,
        calculation_date=as_of_date,
    )
    if not rankings:
        return [], None
    groups_date = rankings[0].get("date")
    metadata = group_snapshot_metadata(db, market=market, rankings=rankings)
    keep = (
        "industry_group",
        "rank",
        "avg_rs_rating",
        *GROUP_AVG_RS_FIELDS,
        "rank_change_1w",
        "rank_change_1m",
        "top_symbol",
        "top_symbol_name",
        "top_rs_rating",
        "rs_formula_version",
        "market_rs_run_id",
    )
    return [
        {
            **{key: row.get(key) for key in keep},
            "rs_as_of_date": metadata["rs_as_of_date"],
            "rs_universe_size": metadata["rs_universe_size"],
        }
        for row in rankings
    ], groups_date


def _latest_breadth_date(
    db: Session,
    market: str,
    *,
    as_of_date: date | None,
) -> str | None:
    query = db.query(MarketBreadth.date).filter(MarketBreadth.market == market)
    if as_of_date is not None:
        query = query.filter(MarketBreadth.date == as_of_date)
    latest = query.order_by(MarketBreadth.date.desc()).first()
    if latest is None or latest[0] is None:
        return None
    value = latest[0]
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def build_daily_snapshot_payload(
    db: Session,
    *,
    market: str,
    market_display_name: str,
    scan: Scan | None,
    uow: Any,
    scan_results_use_case: Any,
    opportunity_summary_reader: OpportunityStateSummaryReader | None = None,
) -> dict[str, Any]:
    """Assemble the full Daily Snapshot payload for one market.

    ``scan`` is the latest completed scan for the market (resolved by the
    caller, which also keys the response cache on it).
    """
    normalized = market.upper()
    min_volume = resolve_default_scan_filters(normalized).get("minVolume")

    top_candidates: list[dict[str, Any]] = []
    leaders: list[dict[str, Any]] = []
    if scan is not None:
        candidate_filters = FilterSpec()
        candidate_filters.add_range(VOLUME_FILTER_FIELD, min_volume, None)
        top_candidates = _query_scan_rows(
            uow=uow,
            use_case=scan_results_use_case,
            scan_id=scan.scan_id,
            filters=candidate_filters,
        )

        leader_filters = FilterSpec()
        leader_filters.add_range(VOLUME_FILTER_FIELD, min_volume, None)
        leader_filters.add_range("rs_rating", LEADERS_MIN_RS_RATING, None)
        leader_filters.add_range("ibd_group_rank", None, LEADERS_MAX_GROUP_RANK)
        leaders = _query_scan_rows(
            uow=uow,
            use_case=scan_results_use_case,
            scan_id=scan.scan_id,
            filters=leader_filters,
        )

    correction_survivors = _build_correction_survivor_summary(
        scan=scan,
        uow=uow,
        scan_results_use_case=scan_results_use_case,
        opportunity_summary_reader=opportunity_summary_reader,
    )

    anchor_date = _snapshot_anchor_date(scan)
    market_entry = get_market_catalog().get(normalized)
    top_groups, groups_date = _build_top_groups(db, normalized, as_of_date=anchor_date)
    breadth_date = _latest_breadth_date(db, normalized, as_of_date=anchor_date)
    key_markets = build_key_market_entries(db, normalized, as_of_date=anchor_date)
    market_health_exposure = build_exposure_payload(
        db, normalized, as_of_date=anchor_date
    )
    exposure_date = (
        market_health_exposure.get("date")
        if isinstance(market_health_exposure, dict)
        else None
    )
    freshness = build_snapshot_freshness(
        base_freshness=_scan_freshness(scan),
        anchor=anchor_date,
        market_timezone=market_entry.display_timezone,
        section_dates=SnapshotSectionDates.from_raw(
            breadth=breadth_date,
            groups=groups_date,
            exposure=exposure_date,
        ),
        key_markets=key_markets,
        groups_applicable=market_entry.capabilities.group_rankings,
    )

    return {
        "schema_version": DAILY_SNAPSHOT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "market": normalized,
        "market_display_name": market_display_name,
        "scan_id": freshness["scan_id"],
        "freshness": freshness,
        "key_markets": key_markets,
        "market_health_exposure": market_health_exposure,
        "correction_survivors": correction_survivors,
        "top_candidates": {
            "min_dollar_volume": min_volume,
            "rows": top_candidates,
        },
        "leaders": {
            "criteria": {
                "max_group_rank": LEADERS_MAX_GROUP_RANK,
                "min_rs_rating": LEADERS_MIN_RS_RATING,
                "min_dollar_volume": min_volume,
            },
            "rows": leaders,
        },
        "top_groups": top_groups,
    }

"""Runtime market activity persistence and aggregation."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from ..models.app_settings import AppSetting
from ..services.bootstrap_run_manifest import (
    BootstrapRunManifestRepository,
)
from ..services.runtime_activity_contract import (
    SIDE_ACTIVITY_STAGE_KEYS,
    PersistedRuntimeActivity,
    RuntimeActivityRecord,
    RuntimeActivityUpdate,
    progress_mode,
    resolve_progress_percent,
)
from ..services.runtime_activity_ownership import lock_markets_for_runtime_activity
from ..services.runtime_activity_presenter import build_runtime_activity_status
from ..services.runtime_activity_reducer import reduce_market_activity
from ..services.runtime_activity_staleness import (
    is_stale_running_activity,
    parse_activity_timestamp,
    stale_runtime_activity_payload,
)
from ..services.runtime_preferences_service import get_runtime_bootstrap_status
from ..wiring.bootstrap import get_data_fetch_lock, get_workload_coordination

RUNTIME_ACTIVITY_CATEGORY = "runtime_activity"
MARKET_ACTIVITY_KEY_PREFIX = "runtime.activity.market."
# Stages whose tasks hold a lease, so an orphaned running record can be told
# from a live one and replaced once stale. Prices, Options, and Universe
# refreshes hold the data-fetch lock (official non-US universe refreshes take
# only that lock, not a market-workload lease); the rest run under
# serialized_market_workload or serialized_data_fetch_task, which hold the
# market workload lease. Market RS holds no lease: a long activation could not
# be told from a dead one, so it is left out.
DATA_FETCH_RUNTIME_STAGE_KEYS = frozenset({"prices", "options", "universe"})
MARKET_WORKLOAD_RUNTIME_STAGE_KEYS = frozenset(
    {"fundamentals", "groups", "snapshot", "scan", "breadth"}
)
LEASE_BACKED_RUNTIME_STAGE_KEYS = DATA_FETCH_RUNTIME_STAGE_KEYS | MARKET_WORKLOAD_RUNTIME_STAGE_KEYS
_LIVE_RUNTIME_TASK_LOOKUP_FAILED = object()
logger = logging.getLogger(__name__)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _activity_id(market: str, stage_key: str | None = None) -> str:
    """Record identity: side stages (see ``SIDE_ACTIVITY_STAGE_KEYS``) get their
    own record, because the reducer lets only one running owner hold a record
    and a shared one would hide the pipeline's progress and failures."""
    market_code = str(market).upper()
    return (
        f"{market_code}:{stage_key}"
        if stage_key in SIDE_ACTIVITY_STAGE_KEYS
        else market_code
    )


def _activity_key(market: str, stage_key: str | None = None) -> str:
    return f"{MARKET_ACTIVITY_KEY_PREFIX}{_activity_id(market, stage_key)}"


def _get_setting(db: Session, key: str) -> AppSetting | None:
    return db.query(AppSetting).filter(AppSetting.key == key).first()


def _load_market_activity(
    db: Session, market: str, stage_key: str | None = None
) -> dict[str, Any] | None:
    setting = _get_setting(db, _activity_key(market, stage_key))
    if setting is None:
        return None
    try:
        payload = json.loads(setting.value)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        record = PersistedRuntimeActivity.from_payload(payload).to_record()
    except ValueError:
        return None
    return record.to_payload()


def _record_from_payload(
    payload: dict[str, Any] | None,
) -> RuntimeActivityRecord | None:
    if not isinstance(payload, dict):
        return None
    try:
        return PersistedRuntimeActivity.from_payload(payload).to_record()
    except ValueError:
        return None


def _incoming_owner(
    payload: RuntimeActivityUpdate | RuntimeActivityRecord | dict[str, Any],
) -> tuple[str | None, str | None, str | None]:
    if isinstance(payload, (RuntimeActivityUpdate, RuntimeActivityRecord)):
        return payload.task_id, payload.stage_key, payload.status
    return payload.get("task_id"), payload.get("stage_key"), payload.get("status")


_RECONCILED_INTERRUPTED_MARKER = " - interrupted: no live worker lease owns task "


def _live_runtime_activity_task(
    record: RuntimeActivityRecord,
) -> dict[str, Any] | None | object:
    if not record.task_id:
        return None
    try:
        if record.stage_key in DATA_FETCH_RUNTIME_STAGE_KEYS:
            holder = get_data_fetch_lock().get_current_task
        else:
            holder = get_workload_coordination().get_market_workload_holder
        lock_markets = lock_markets_for_runtime_activity(record.market)
        if record.stage_key == "fundamentals" and None not in lock_markets:
            # Unscoped refresh_all_fundamentals holds the shared workload lease
            # while recording activity under the installation's primary market.
            lock_markets = (*lock_markets, None)
        for lock_market in lock_markets:
            current_task = holder(market=lock_market)
            if (
                isinstance(current_task, dict)
                and current_task.get("task_id") == record.task_id
            ):
                return current_task
    except Exception:
        logger.warning(
            "Runtime activity lock lookup failed; market=%s task_id=%s",
            record.market,
            record.task_id,
            exc_info=True,
        )
        return _LIVE_RUNTIME_TASK_LOOKUP_FAILED
    return None


def _running_activity_has_live_owner(record: RuntimeActivityRecord) -> bool:
    current_task = _live_runtime_activity_task(record)
    return current_task is _LIVE_RUNTIME_TASK_LOOKUP_FAILED or isinstance(
        current_task, dict
    )


def _no_live_owner_reason(record: RuntimeActivityRecord) -> str:
    owner = (
        "data-fetch lock"
        if record.stage_key in DATA_FETCH_RUNTIME_STAGE_KEYS
        else "market workload lease"
    )
    return f"No live {owner} owns task {record.task_id or 'unknown'}."


def _is_orphaned_running_activity(
    record: RuntimeActivityRecord, now: datetime | None = None
) -> bool:
    """Running past the stale age with no live lease holding its task. A lease
    lookup that fails counts as live, so a Redis blip never orphans a stage."""
    return (
        record.stage_key in LEASE_BACKED_RUNTIME_STAGE_KEYS
        and is_stale_running_activity(record, now=now)
        and not _running_activity_has_live_owner(record)
    )


def _should_override_stale_running_owner(
    existing: RuntimeActivityRecord | None,
    incoming_payload: RuntimeActivityUpdate | RuntimeActivityRecord | dict[str, Any],
) -> bool:
    if existing is None or existing.status != "running":
        return False

    incoming_task_id, incoming_stage_key, incoming_status = _incoming_owner(
        incoming_payload
    )
    if incoming_status not in {"running", "completed", "failed"}:
        return False
    if not incoming_task_id:
        return False
    if (
        existing.task_id == incoming_task_id
        and existing.stage_key == incoming_stage_key
    ):
        return False

    now = parse_activity_timestamp(_utcnow_iso())
    return now is not None and _is_orphaned_running_activity(existing, now=now)


def _should_override_reconciled_failure(
    existing: RuntimeActivityRecord | None,
    incoming_payload: RuntimeActivityUpdate | RuntimeActivityRecord | dict[str, Any],
) -> bool:
    """Allow a verified live same-ID retry to resume an activity row that
    reconciliation previously marked failed during a retry gap."""
    if existing is None or existing.status != "failed":
        return False
    if _RECONCILED_INTERRUPTED_MARKER not in (existing.message or ""):
        return False
    incoming_task_id, incoming_stage_key, incoming_status = _incoming_owner(
        incoming_payload
    )
    if (
        incoming_status != "running"
        or not incoming_task_id
        or incoming_task_id != existing.task_id
        or incoming_stage_key != existing.stage_key
    ):
        return False
    probe = RuntimeActivityRecord.create(
        market=existing.market,
        stage_key=incoming_stage_key,
        lifecycle=existing.lifecycle,
        status="running",
        task_name=existing.task_name,
        task_id=incoming_task_id,
    )
    return isinstance(_live_runtime_activity_task(probe), dict)


def _load_runtime_bootstrap_run(db: Session) -> dict[str, Any] | None:
    manifest = BootstrapRunManifestRepository().load(db)
    if manifest is None:
        return None
    return manifest.to_payload()


def _stage_market_activity(
    db: Session,
    market: str,
    payload: RuntimeActivityUpdate | RuntimeActivityRecord | dict[str, Any],
) -> dict[str, Any]:
    stage_key = (
        payload.get("stage_key")
        if isinstance(payload, dict)
        else getattr(payload, "stage_key", None)
    )
    key = _activity_key(market, stage_key)
    setting = _get_setting(db, key)
    existing_payload = None
    if setting is not None:
        try:
            existing_payload = json.loads(setting.value)
        except (json.JSONDecodeError, TypeError):
            existing_payload = None

    existing_record = _record_from_payload(
        existing_payload if isinstance(existing_payload, dict) else None
    )
    allow_running_owner_override = _should_override_stale_running_owner(
        existing_record,
        payload,
    )
    allow_reconciled_retry_override = _should_override_reconciled_failure(
        existing_record,
        payload,
    )
    transition = reduce_market_activity(
        existing_payload if isinstance(existing_payload, dict) else None,
        payload,
        allow_running_owner_override=allow_running_owner_override,
        allow_reconciled_retry_override=allow_reconciled_retry_override,
    )
    if not transition.should_persist:
        return transition.payload
    record = transition.record

    encoded = json.dumps(PersistedRuntimeActivity.from_record(record).to_payload())
    if setting is None:
        setting = AppSetting(
            key=key,
            value=encoded,
            category=RUNTIME_ACTIVITY_CATEGORY,
            description=f"Latest runtime activity state for {market.upper()}",
        )
        db.add(setting)
    else:
        setting.value = encoded
        setting.category = RUNTIME_ACTIVITY_CATEGORY
        setting.description = f"Latest runtime activity state for {market.upper()}"
    return record.to_payload()


def _save_market_activity(
    db: Session,
    market: str,
    payload: RuntimeActivityUpdate | RuntimeActivityRecord | dict[str, Any],
) -> dict[str, Any]:
    result = _stage_market_activity(db, market, payload)
    db.commit()
    return result


def _activity_payload(
    *,
    market: str,
    stage_key: str | None,
    lifecycle: str | None,
    status: str,
    task_name: str | None = None,
    task_id: str | None = None,
    percent: float | None = None,
    current: int | None = None,
    total: int | None = None,
    message: str | None = None,
) -> RuntimeActivityUpdate:
    return RuntimeActivityUpdate(
        market=market,
        stage_key=stage_key,
        lifecycle=lifecycle,
        status=status,
        task_name=task_name,
        task_id=task_id,
        percent=percent,
        current=current,
        total=total,
        message=message,
        updated_at=_utcnow_iso(),
    )


def mark_market_activity_queued(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="queued",
            task_name=task_name,
            task_id=task_id,
            message=message,
        ),
    )


def mark_market_activity_started(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    percent: float | None = None,
    current: int | None = None,
    total: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="running",
            task_name=task_name,
            task_id=task_id,
            percent=percent,
            current=current,
            total=total,
            message=message,
        ),
    )


def mark_market_activity_progress(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    percent: float | None = None,
    current: int | None = None,
    total: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="running",
            task_name=task_name,
            task_id=task_id,
            percent=percent,
            current=current,
            total=total,
            message=message,
        ),
    )


def mark_market_activity_completed(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    percent: float | None = 100.0,
    current: int | None = None,
    total: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="completed",
            task_name=task_name,
            task_id=task_id,
            percent=percent,
            current=current,
            total=total,
            message=message,
        ),
    )


def mark_market_activity_failed(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    percent: float | None = None,
    current: int | None = None,
    total: int | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="failed",
            task_name=task_name,
            task_id=task_id,
            percent=percent,
            current=current,
            total=total,
            message=message,
        ),
    )


def stage_market_activity_failed(
    db: Session,
    *,
    market: str,
    stage_key: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _stage_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=stage_key,
            lifecycle=lifecycle,
            status="failed",
            task_name=task_name,
            task_id=task_id,
            message=message,
        ),
    )


def mark_current_market_activity_failed(
    db: Session,
    *,
    market: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _save_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=None,
            lifecycle=lifecycle,
            status="failed",
            task_name=task_name,
            task_id=task_id,
            message=message,
        ),
    )


def stage_current_market_activity_failed(
    db: Session,
    *,
    market: str,
    lifecycle: str | None = None,
    task_name: str | None = None,
    task_id: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    return _stage_market_activity(
        db,
        market,
        _activity_payload(
            market=market,
            stage_key=None,
            lifecycle=lifecycle,
            status="failed",
            task_name=task_name,
            task_id=task_id,
            message=message,
        ),
    )


def _overlay_live_progress(record: dict[str, Any]) -> dict[str, Any]:
    try:
        typed_record = RuntimeActivityRecord.from_payload(record)
    except ValueError:
        return record
    if typed_record.status != "running":
        return record
    if typed_record.stage_key != "prices":
        return record
    current_task = _live_runtime_activity_task(typed_record)
    if not isinstance(current_task, dict):
        return record
    merged = dict(record)
    if merged.get("percent") is None and current_task.get("progress") is not None:
        merged["percent"] = float(current_task["progress"])
    if merged.get("current") is None and current_task.get("current") is not None:
        merged["current"] = current_task["current"]
    if merged.get("total") is None and current_task.get("total") is not None:
        merged["total"] = current_task["total"]
    if current_task.get("last_heartbeat") is not None:
        merged["updated_at"] = current_task["last_heartbeat"]
    merged["percent"] = resolve_progress_percent(
        merged.get("percent"),
        merged.get("current"),
        merged.get("total"),
    )
    merged["progress_mode"] = progress_mode(
        merged.get("status"),
        merged.get("percent"),
        merged.get("current"),
        merged.get("total"),
    )
    return merged


def _overlay_stale_runtime_activity(record: dict[str, Any]) -> dict[str, Any]:
    try:
        typed_record = RuntimeActivityRecord.from_payload(record)
    except ValueError:
        return record
    if not _is_orphaned_running_activity(typed_record):
        return record
    return stale_runtime_activity_payload(typed_record, _no_live_owner_reason(typed_record))


def reconcile_stale_market_activities(db: Session, *, now: datetime | None = None) -> int:
    """Fail every running record whose worker died, and return how many.

    Reading a stale row only labels it; this persists the outcome, so a
    market's row stops reading as running without waiting for its next stage
    to replace it. Each write is a compare-and-swap on the serialized value
    read before checking Redis, so a worker that completes and releases its
    lease mid-pass keeps its committed state.
    """
    rows = (
        db.query(AppSetting.key, AppSetting.value)
        .filter(AppSetting.category == RUNTIME_ACTIVITY_CATEGORY)
        .filter(AppSetting.key.startswith(MARKET_ACTIVITY_KEY_PREFIX))
        .all()
    )
    orphaned: list[tuple[str, str, dict[str, Any], RuntimeActivityRecord]] = []
    for row_key, raw_value in rows:
        try:
            existing_payload = json.loads(raw_value)
            record = _record_from_payload(existing_payload)
        except (json.JSONDecodeError, TypeError):
            continue
        if record is not None and _is_orphaned_running_activity(record, now=now):
            orphaned.append((row_key, raw_value, existing_payload, record))
    pending_in_broker: dict[str, bool | None] = {}
    orphan_task_ids = [record.task_id for _, _, _, record in orphaned if record.task_id]
    if orphan_task_ids:
        from .task_registry_service import still_in_broker

        pending_in_broker = still_in_broker(orphan_task_ids, cache=False)
    reconciled = 0
    for row_key, raw_value, existing_payload, record in orphaned:
        if record.task_id and pending_in_broker.get(record.task_id) is True:
            continue
        failed_update = _activity_payload(
            market=record.market,
            stage_key=record.stage_key,
            lifecycle=record.lifecycle,
            status="failed",
            task_name=record.task_name,
            task_id=record.task_id,
            percent=record.percent,
            current=record.current,
            total=record.total,
            message=(
                f"{record.message or 'Runtime activity'}"
                f"{_RECONCILED_INTERRUPTED_MARKER}"
                f"{record.task_id or 'unknown'}."
            ),
        )
        transition = reduce_market_activity(existing_payload, failed_update)
        if not transition.should_persist or transition.record.status != "failed":
            continue
        encoded = json.dumps(
            PersistedRuntimeActivity.from_record(transition.record).to_payload()
        )
        updated = (
            db.query(AppSetting)
            .filter(AppSetting.key == row_key, AppSetting.value == raw_value)
            .update({"value": encoded}, synchronize_session=False)
        )
        reconciled += int(updated == 1)
    if reconciled:
        db.commit()
    return reconciled


def _queued_bootstrap_market_payload(
    market: str,
    _primary_market: str,
    *,
    task_id: str | None = None,
) -> dict[str, Any]:
    return RuntimeActivityRecord.create(
        market=market,
        lifecycle="bootstrap",
        stage_key="universe",
        status="queued",
        message="Bootstrap queued.",
        task_id=task_id,
    ).to_payload()


def _idle_market_payload(market: str, record: dict[str, Any] | None) -> dict[str, Any]:
    if record is None:
        return RuntimeActivityRecord.create(
            market=market,
            lifecycle="idle",
            stage_key=None,
            status="idle",
            message="Idle",
        ).to_payload()
    payload = dict(record)
    if payload.get("status") == "completed":
        payload["lifecycle"] = "idle"
    payload["percent"] = resolve_progress_percent(
        payload.get("percent"),
        payload.get("current"),
        payload.get("total"),
    )
    payload["progress_mode"] = progress_mode(
        payload.get("status"),
        payload.get("percent"),
        payload.get("current"),
        payload.get("total"),
    )
    return payload


def _market_payload(
    *,
    market: str,
    record: dict[str, Any] | None,
    bootstrap_state: str,
    bootstrap_required: bool,
    primary_market: str,
    bootstrap_run: dict[str, Any],
) -> dict[str, Any]:
    if record is None and bootstrap_state == "running" and bootstrap_required:
        market_task_ids = bootstrap_run.get("market_task_ids") or {}
        return _queued_bootstrap_market_payload(
            market,
            primary_market,
            task_id=market_task_ids.get(str(market).upper()),
        )
    if record is None:
        return _idle_market_payload(market, None)
    live_record = _overlay_live_progress(record)
    stale_checked_record = _overlay_stale_runtime_activity(live_record)
    return _idle_market_payload(market, stale_checked_record)


def get_runtime_activity_status(db: Session) -> dict[str, Any]:
    bootstrap_status = get_runtime_bootstrap_status(db)
    enabled_markets = list(bootstrap_status.enabled_markets)
    primary_market = bootstrap_status.primary_market
    bootstrap_run = _load_runtime_bootstrap_run(db) or {}

    market_payloads = []
    for market in enabled_markets:
        for stage_key in (None, *SIDE_ACTIVITY_STAGE_KEYS):
            record = _load_market_activity(db, market, stage_key)
            if record is None and stage_key is not None:
                continue
            payload = _market_payload(
                market=market,
                record=record,
                bootstrap_state=bootstrap_status.bootstrap_state,
                bootstrap_required=bootstrap_status.bootstrap_required,
                primary_market=primary_market,
                bootstrap_run=bootstrap_run,
            )
            # Unique per row: a market can have a pipeline and a side row.
            payload["activity_id"] = _activity_id(market, stage_key)
            market_payloads.append(payload)

    return build_runtime_activity_status(
        bootstrap_status=bootstrap_status,
        bootstrap_run=bootstrap_run,
        market_payloads=market_payloads,
    )

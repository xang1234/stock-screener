"""Deterministic product report for economic theme measurement.

    venv/bin/python -m app.scripts.theme_report --manifest M.json --output DIR [--events E.jsonl]

Reads stored theme events (or a JSONL export of them) and writes
``report.json`` and ``daily.csv``. The report covers every session with an
eligible event inside the manifest window, with its whole eligible history,
so the database and an export of it give byte-identical outputs. Outputs hold
counts only, never session, device, theme or generation identifiers. Invalid
inputs exit 2. A valid run below ``min_entries`` reports status
``insufficient``.

Attribution follows the roadmap's product measurement contract: a session
starts at its first ``entry``, ends after 30 idle minutes or 4 hours, and
converts once if it holds a member stock open, a confirmed new member
watchlist add, or a member-only scan that both completed and was viewed
inside the session. Each action carries the theme selected when it started,
and counts when the session explicitly opened that theme before it. A
watchlist add's ``eligible_count`` is the number of items it created; an
event without one, from an older client, stands for a single item.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.services.theme_events import Environment, ThemeEventIn

REPORT_VERSION = 1
SESSION_IDLE = timedelta(minutes=30)
SESSION_MAX = timedelta(hours=4)
LATE_EVENT_GRACE = timedelta(hours=48)
RETURN_WINDOW = timedelta(days=7)
OUTCOME_EVENTS = frozenset({"company_open", "watchlist_added", "scan_completed", "results_viewed"})
ACTION_TYPES = ("stock_open", "scan", "watchlist_add")
# A completion or view marked historical, automatic, duplicate or non_member
# never completes a qualifying scan.
RECEIPT_REASONS = (None, "member")
EVENT_ORDER = {"entry": 0, "theme_open": 1}
DAILY_COLUMNS = (
    "date", "assignment", "entry_route", "entries", "primary",
    "stock_open", "scan", "watchlist_add", "catalog_error",
)


class ReportManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal[1]
    window_start: AwareDatetime
    window_end: AwareDatetime
    received_cutoff: AwareDatetime | None = None
    environments: list[Environment] = Field(min_length=1)
    releases: list[str] | None = None
    min_entries: int = Field(default=1, ge=1)
    max_orphan_outcome_rate: float = Field(default=0.01, ge=0, le=1)
    # A salted experiment ran: only device-keyed sessions were hash-assigned.
    randomized: bool = False

    @model_validator(mode="after")
    def _ordered_window(self) -> "ReportManifest":
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        return self

    @property
    def cutoff(self) -> datetime:
        return self.received_cutoff or self.window_end + LATE_EVENT_GRACE


class StoredEvent(ThemeEventIn):
    received_at: AwareDatetime

    @field_validator("received_at")
    @classmethod
    def _received_utc(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)


@dataclass
class SessionResult:
    entry: StoredEvent
    actions: dict[str, datetime] = field(default_factory=dict)
    catalog_error: bool = False
    completed_scans: int = 0
    additions: int = 0
    theme_opens: int = 0
    evidence_opens: int = 0
    follows: int = 0
    failures: Counter = field(default_factory=Counter)
    late_outcomes: int = 0
    late_scan_completions: int = 0
    early_events: int = 0
    crossover: bool = False
    exposure_mismatch: bool = False

    def act(self, kind: str, at: datetime) -> None:
        self.actions[kind] = min(at, self.actions.get(kind, at))


def _order(event: StoredEvent) -> tuple[datetime, int, str]:
    # Current clients stamp each session strictly increasing, so ties come
    # only from older builds or a duplicated tab. Those read entry, then
    # theme selection, then the action; the event ID breaks the rest.
    return event.occurred_at, EVENT_ORDER.get(event.event, 2), str(event.event_id)


def _evaluate_session(events: list[StoredEvent]) -> SessionResult | None:
    entry = next((event for event in events if event.event == "entry"), None)
    if entry is None:
        return None
    result = SessionResult(entry=entry)
    in_session: list[StoredEvent] = []
    late: list[StoredEvent] = []
    last = entry.occurred_at
    for event in events:
        if event.occurred_at < entry.occurred_at:
            result.early_events += 1
            continue
        result.crossover |= event.assignment != entry.assignment
        result.exposure_mismatch |= event.stage != event.assignment
        if late or event.occurred_at - last > SESSION_IDLE or event.occurred_at - entry.occurred_at > SESSION_MAX:
            late.append(event)
            continue
        in_session.append(event)
        last = event.occurred_at

    opened = {entry.theme_id} if entry.surface == "detail" and entry.theme_id else set()
    result.theme_opens = len(opened)
    submissions: dict[UUID, datetime] = {}
    completed: dict[UUID, datetime] = {}
    viewed: dict[UUID, datetime] = {}

    def qualifies(event: StoredEvent) -> bool:
        return event.reason == "member" and event.theme_id in opened

    for event in in_session:
        kind = event.event
        if kind == "theme_open" and event.theme_id is not None:
            opened.add(event.theme_id)
            result.theme_opens += 1
        elif kind == "evidence_open":
            result.evidence_opens += 1
        elif kind == "follow_changed" and event.reason == "followed":
            result.follows += 1
        elif kind == "catalog_error":
            result.catalog_error = True
        elif kind == "action_failed":
            result.failures[f"{event.surface}:{event.reason or 'unspecified'}"] += 1
        elif kind == "company_open" and qualifies(event):
            result.act("stock_open", event.occurred_at)
        elif kind == "watchlist_added" and qualifies(event):
            count = 1 if event.eligible_count is None else event.eligible_count
            if count > 0:
                result.additions += count
                result.act("watchlist_add", event.occurred_at)
        elif kind == "scan_submitted" and qualifies(event) and event.correlation_id:
            submissions.setdefault(event.correlation_id, event.occurred_at)
        elif kind == "scan_completed" and event.correlation_id and event.reason in RECEIPT_REASONS:
            completed.setdefault(event.correlation_id, event.occurred_at)
        elif kind == "results_viewed" and event.correlation_id and event.reason in RECEIPT_REASONS:
            viewed.setdefault(event.correlation_id, event.occurred_at)
    # Receipts can arrive in any order, so a scan is matched by its
    # submission UUID rather than by event sequence.
    for correlation_id, submitted_at in submissions.items():
        if correlation_id in completed:
            result.completed_scans += 1
            if correlation_id in viewed:
                result.act("scan", max(submitted_at, completed[correlation_id], viewed[correlation_id]))
    result.late_outcomes = sum(event.event in OUTCOME_EVENTS for event in late)
    result.late_scan_completions = sum(
        event.event == "scan_completed"
        and event.reason in RECEIPT_REASONS
        and event.correlation_id in submissions
        for event in late
    )
    return result


def _ratio(numerator: int, denominator: int) -> dict[str, object]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": round(numerator / denominator, 6) if denominator else None,
    }


def _tally(sessions: list[SessionResult]) -> dict[str, object]:
    entries = len(sessions)
    tally: dict[str, object] = {
        "entries": entries,
        "primary": _ratio(sum(bool(s.actions) for s in sessions), entries),
        "catalog_error": _ratio(sum(s.catalog_error for s in sessions), entries),
    }
    for kind in ACTION_TYPES:
        tally[kind] = _ratio(sum(kind in s.actions for s in sessions), entries)
    return tally


def _breakdown(sessions: list[SessionResult], key) -> dict[str, object]:
    groups: dict[str, list[SessionResult]] = defaultdict(list)
    for session in sessions:
        groups[key(session)].append(session)
    return {name: _tally(groups[name]) for name in sorted(groups)}


def _next_week_return(events: list[StoredEvent], manifest: ReportManifest) -> dict[str, object]:
    if not any(event.device_key for event in events):
        return {"status": "unavailable", "reason": "no_device_keys"}
    # A return visit must fall inside the window and be received before the
    # cutoff, or a follow would count with its return unobserved.
    observed_until = min(manifest.window_end, manifest.cutoff)
    first_follow: dict[UUID, StoredEvent] = {}
    for event in events:
        if (
            event.event == "follow_changed"
            and event.reason == "followed"
            and event.device_key
            and event.theme_id
            and manifest.window_start <= event.occurred_at
            and event.occurred_at + RETURN_WINDOW < observed_until
        ):
            first_follow.setdefault(event.device_key, event)
    visits: dict[tuple[UUID, UUID], list[StoredEvent]] = defaultdict(list)
    for event in events:
        if event.device_key and event.theme_id and (
            event.event == "theme_open" or (event.event == "entry" and event.surface == "detail")
        ):
            visits[(event.device_key, event.theme_id)].append(event)
    returned = sum(
        any(
            visit.session_id != follow.session_id
            and follow.occurred_at < visit.occurred_at <= follow.occurred_at + RETURN_WINDOW
            for visit in visits[(device, follow.theme_id)]
        )
        for device, follow in first_follow.items()
    )
    return {"status": "measured", **_ratio(returned, len(first_follow))}


def build_report(
    events: Iterable[StoredEvent],
    manifest: ReportManifest,
    *,
    manifest_sha256: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    def in_window(at: datetime) -> bool:
        return manifest.window_start <= at < manifest.window_end

    seen: set[UUID] = set()
    verdicts: list[tuple[StoredEvent, str | None]] = []
    for event in sorted(events, key=lambda e: (e.received_at, str(e.event_id))):
        if event.event_id in seen:
            verdict = "duplicate"
        elif event.received_at >= manifest.cutoff:
            verdict = "received_after_cutoff"
        elif event.environment not in manifest.environments:
            verdict = "environment"
        elif manifest.releases is not None and event.release not in manifest.releases:
            verdict = "release"
        else:
            verdict = None
        seen.add(event.event_id)
        verdicts.append((event, verdict))
    # Every session with an eligible event inside the window is reported with
    # its whole eligible history, however far that reaches past either edge.
    # Rows outside that scope and the window are ignored, so unrelated rows in
    # an export cannot change any count or the content hash.
    scope = {e.session_id for e, verdict in verdicts if verdict is None and in_window(e.occurred_at)}
    considered = [(e, v) for e, v in verdicts if e.session_id in scope or in_window(e.occurred_at)]
    excluded = Counter(v for _, v in considered if v not in (None, "duplicate"))
    duplicates = sum(v == "duplicate" for _, v in considered)
    included = sorted((e for e, v in considered if v is None and e.session_id in scope), key=_order)

    by_session: dict[UUID, list[StoredEvent]] = defaultdict(list)
    for event in included:
        by_session[event.session_id].append(event)

    def arm(session: SessionResult) -> str:
        # Under a salted experiment only a device key shows the hash chose the
        # arm. Unkeyed traffic stays control and is kept out of both arms.
        if manifest.randomized and session.entry.device_key is None:
            return "unrandomized"
        return session.entry.assignment

    sessions: list[SessionResult] = []
    orphan_sessions = orphan_outcomes = 0
    outcome_events = sum(e.event in OUTCOME_EVENTS and in_window(e.occurred_at) for e in included)
    for session_events in by_session.values():
        result = _evaluate_session(session_events)
        if result is None:
            windowed = [e for e in session_events if in_window(e.occurred_at)]
            orphan_sessions += bool(windowed)
            orphan_outcomes += sum(e.event in OUTCOME_EVENTS for e in windowed)
        elif in_window(result.entry.occurred_at):
            sessions.append(result)
    sessions.sort(key=lambda s: (s.entry.occurred_at, str(s.entry.event_id)))

    orphan_rate = _ratio(orphan_outcomes, outcome_events)
    if len(sessions) < manifest.min_entries:
        status = "insufficient"
    elif outcome_events and orphan_outcomes / outcome_events > manifest.max_orphan_outcome_rate:
        # The unrounded rate: a displayed 0.01 can still exceed a 0.01 limit.
        status = "blocked"
    else:
        status = "ok"

    assignments_by_device: dict[UUID, set[str]] = defaultdict(set)
    for session in sessions:
        if session.entry.device_key:
            assignments_by_device[session.entry.device_key].add(session.entry.assignment)
    converters = [s for s in sessions if s.actions]
    seconds_to_first = [
        (min(s.actions.values()) - s.entry.occurred_at).total_seconds() for s in converters
    ]
    failures: Counter[str] = Counter()
    for session in sessions:
        failures.update(session.failures)

    content = "\n".join(e.model_dump_json(exclude={"received_at"}) for e in included)
    report = {
        "report_version": REPORT_VERSION,
        "status": status,
        "manifest_sha256": manifest_sha256,
        "events_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "window": {
            "start": manifest.window_start.astimezone(timezone.utc).isoformat(),
            "end": manifest.window_end.astimezone(timezone.utc).isoformat(),
            "received_cutoff": manifest.cutoff.astimezone(timezone.utc).isoformat(),
        },
        "totals": _tally(sessions),
        "breakdowns": {
            "assignment": _breakdown(sessions, arm),
            "entry_route": _breakdown(sessions, lambda s: s.entry.surface),
            "market": _breakdown(sessions, lambda s: s.entry.market or "unspecified"),
            "stage": _breakdown(sessions, lambda s: s.entry.stage),
        },
        "failed_actions": dict(sorted(failures.items())),
        "secondary": {
            "completed_scans_per_entry": _ratio(sum(s.completed_scans for s in sessions), len(sessions)),
            "confirmed_additions_per_entry": _ratio(sum(s.additions for s in sessions), len(sessions)),
            "evidence_opens_per_theme_open": _ratio(
                sum(s.evidence_opens for s in sessions), sum(s.theme_opens for s in sessions)
            ),
            "follows_per_theme_open": _ratio(
                sum(s.follows for s in sessions), sum(s.theme_opens for s in sessions)
            ),
            "next_week_return_to_followed_theme": _next_week_return(included, manifest),
            "time_to_first_qualifying_action": {
                "converters": len(converters),
                "nonconverters": len(sessions) - len(converters),
                "median_seconds": statistics.median(seconds_to_first) if seconds_to_first else None,
            },
        },
        "diagnostics": {
            "input_events": len(considered),
            "duplicate_events": duplicates,
            "excluded_events": dict(sorted(excluded.items())),
            "orphan_sessions": orphan_sessions,
            "orphan_outcomes": orphan_rate,
            "late_outcomes": sum(s.late_outcomes for s in sessions),
            "late_scan_completions": sum(s.late_scan_completions for s in sessions),
            "events_before_entry": sum(s.early_events for s in sessions),
            "crossover_sessions": sum(s.crossover for s in sessions),
            "crossover_devices": sum(len(arms) > 1 for arms in assignments_by_device.values()),
            "exposure_mismatch_sessions": sum(s.exposure_mismatch for s in sessions),
        },
    }

    daily: dict[tuple[str, str, str], list[SessionResult]] = defaultdict(list)
    for session in sessions:
        entry = session.entry
        daily[(entry.occurred_at.date().isoformat(), arm(session), entry.surface)].append(session)
    daily_rows = []
    for (day, assignment, route), group in sorted(daily.items()):
        tally = _tally(group)
        daily_rows.append({
            "date": day,
            "assignment": assignment,
            "entry_route": route,
            "entries": len(group),
            **{name: tally[name]["numerator"] for name in DAILY_COLUMNS[4:]},
        })
    return report, daily_rows


def read_jsonl(path: Path) -> list[StoredEvent]:
    events = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            events.append(StoredEvent.model_validate_json(line))
        except ValidationError as exc:
            raise ValueError(f"{path}:{number}: {_errors(exc)}") from None
    return events


def load_db_events(manifest: ReportManifest) -> list[StoredEvent]:
    from sqlalchemy import select, text

    from app.database import SessionLocal
    from app.models.theme_event import ThemeEvent

    columns = ThemeEvent.__table__.columns.keys()
    # Whole histories of the sessions with a row in the window, through the
    # occurred_at and session_id indexes. build_report narrows this superset
    # exactly as it narrows a JSONL export.
    window_sessions = select(ThemeEvent.session_id).where(
        ThemeEvent.occurred_at >= manifest.window_start,
        ThemeEvent.occurred_at < manifest.window_end,
    )
    with SessionLocal() as db:
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("SET TRANSACTION READ ONLY"))
        rows = db.query(ThemeEvent).filter(ThemeEvent.session_id.in_(window_sessions)).all()
        return [
            StoredEvent.model_validate({name: _aware(getattr(row, name)) for name in columns})
            for row in rows
        ]


def _aware(value):
    # SQLite hands back naive timestamps; everything stored is UTC.
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def _errors(exc: ValidationError) -> str:
    return json.dumps(exc.errors(include_url=False, include_context=False, include_input=False)[:5])


def write_outputs(output: Path, report: dict[str, object], daily_rows: list[dict[str, object]]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    with (output / "daily.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DAILY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(daily_rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--events", type=Path, help="JSONL export to replay instead of the database")
    args = parser.parse_args(argv)
    try:
        manifest_bytes = args.manifest.read_bytes()
        manifest = ReportManifest.model_validate_json(manifest_bytes)
        events = read_jsonl(args.events) if args.events else load_db_events(manifest)
    except ValidationError as exc:
        print(json.dumps({"status": "invalid_input", "error": _errors(exc)}), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "invalid_input", "error": str(exc)}), file=sys.stderr)
        return 2
    report, daily_rows = build_report(
        events, manifest, manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest()
    )
    write_outputs(args.output, report, daily_rows)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

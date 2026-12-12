"""Deterministic product report for economic theme measurement.

    venv/bin/python -m app.scripts.theme_report --manifest M.json --output DIR [--events E.jsonl]

Reads stored theme events (or a JSONL export of them) for the manifest window
and writes ``report.json`` and ``daily.csv``. Outputs hold counts only, never
session, device, theme or generation identifiers. Invalid inputs exit 2. A
valid run below ``min_entries`` reports status ``insufficient``.

Attribution follows the roadmap's product measurement contract: a session
starts at its first ``entry``, ends after 30 idle minutes or 4 hours, and
converts once if, after explicit theme selection, it holds a member stock
open, a confirmed new member watchlist add, or a member-only scan that both
completed and was viewed inside the session.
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
DAILY_COLUMNS = (
    "date", "assignment", "entry_route", "entries", "primary",
    "stock_open", "scan", "watchlist_add", "catalog_error",
)


class ReportManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_version: Literal[1]
    window_start: AwareDatetime
    window_end: AwareDatetime
    # Events received at or after the cutoff are ignored, so a rerun after
    # late arrivals reproduces the frozen report. Default: end + 48 hours.
    received_cutoff: AwareDatetime | None = None
    environments: list[Environment] = Field(min_length=1)
    releases: list[str] | None = None
    min_entries: int = Field(default=1, ge=1)
    max_orphan_outcome_rate: float = Field(default=0.01, ge=0, le=1)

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

    # Direct detail entry is an explicit selection of that theme.
    selected = entry.theme_id if entry.surface == "detail" else None
    submissions: dict[UUID, datetime] = {}
    completed: dict[UUID, datetime] = {}
    viewed: dict[UUID, datetime] = {}

    def qualifies(event: StoredEvent) -> bool:
        return selected is not None and event.reason == "member" and event.theme_id == selected

    for event in in_session:
        kind = event.event
        if kind == "theme_open" and event.theme_id is not None:
            selected = event.theme_id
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
            result.additions += 1
            result.act("watchlist_add", event.occurred_at)
        elif kind == "scan_submitted" and qualifies(event) and event.correlation_id:
            submissions.setdefault(event.correlation_id, event.occurred_at)
        elif kind == "scan_completed" and event.correlation_id:
            completed.setdefault(event.correlation_id, event.occurred_at)
        elif kind == "results_viewed" and event.correlation_id:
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
        event.event == "scan_completed" and event.correlation_id in submissions for event in late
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
        groups[key(session.entry)].append(session)
    return {name: _tally(groups[name]) for name in sorted(groups)}


def _next_week_return(events: list[StoredEvent], manifest: ReportManifest) -> dict[str, object]:
    if not any(event.device_key for event in events):
        return {"status": "unavailable", "reason": "no_device_keys"}
    first_follow: dict[UUID, StoredEvent] = {}
    for event in events:
        if (
            event.event == "follow_changed"
            and event.reason == "followed"
            and event.device_key
            and event.theme_id
            and manifest.window_start <= event.occurred_at
            and event.occurred_at + RETURN_WINDOW <= manifest.window_end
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
    """Pure: the same events and manifest always give the same report."""
    excluded: Counter[str] = Counter()
    unique: dict[UUID, StoredEvent] = {}
    duplicates = 0
    # The store keeps the first receipt of an event ID; so does the replay.
    for event in sorted(events, key=lambda e: (e.received_at, str(e.event_id))):
        if event.event_id in unique:
            duplicates += 1
        elif event.received_at >= manifest.cutoff:
            excluded["received_after_cutoff"] += 1
        elif event.environment not in manifest.environments:
            excluded["environment"] += 1
        elif manifest.releases is not None and event.release not in manifest.releases:
            excluded["release"] += 1
        else:
            unique[event.event_id] = event
    included = sorted(unique.values(), key=lambda e: (e.occurred_at, str(e.event_id)))

    by_session: dict[UUID, list[StoredEvent]] = defaultdict(list)
    for event in included:
        by_session[event.session_id].append(event)

    def in_window(at: datetime) -> bool:
        return manifest.window_start <= at < manifest.window_end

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
    elif orphan_rate["rate"] is not None and orphan_rate["rate"] > manifest.max_orphan_outcome_rate:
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
            "assignment": _breakdown(sessions, lambda e: e.assignment),
            "entry_route": _breakdown(sessions, lambda e: e.surface),
            "market": _breakdown(sessions, lambda e: e.market or "unspecified"),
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
            "input_events": len(included) + duplicates + sum(excluded.values()),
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
        daily[(entry.occurred_at.date().isoformat(), entry.assignment, entry.surface)].append(session)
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
    """Read one window, padded by a session's span, in a read-only transaction."""
    from sqlalchemy import text

    from app.database import SessionLocal
    from app.models.theme_event import ThemeEvent

    columns = ThemeEvent.__table__.columns.keys()
    with SessionLocal() as db:
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("SET TRANSACTION READ ONLY"))
        rows = (
            db.query(ThemeEvent)
            .filter(
                ThemeEvent.occurred_at >= manifest.window_start - SESSION_MAX,
                ThemeEvent.occurred_at < manifest.window_end + SESSION_MAX,
            )
            .all()
        )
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

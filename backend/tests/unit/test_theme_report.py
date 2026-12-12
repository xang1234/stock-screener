"""Golden replay and attribution rules for the theme measurement report."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.scripts import theme_report
from app.scripts.theme_report import ReportManifest, build_report, read_jsonl

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "theme_measurement"
GOLDEN = FIXTURES / "golden_events.jsonl"
MANIFEST = FIXTURES / "manifest.json"
OTHER_THEME = "20000000-0000-4000-8000-000000000002"


def _golden():
    return read_jsonl(GOLDEN)


def _manifest(**overrides):
    return ReportManifest.model_validate({**json.loads(MANIFEST.read_text()), **overrides})


def _report(events, **overrides):
    return build_report(events, _manifest(**overrides), manifest_sha256="test")[0]


def _counts(report):
    totals = report["totals"]
    return {
        key: totals[key]["numerator"]
        for key in ("primary", "scan", "watchlist_add", "stock_open", "catalog_error")
    } | {"entries": totals["entries"]}


def _with(original, /, **update):
    # Validated, unlike model_copy, so injected IDs compare as UUIDs.
    return type(original).model_validate({**original.model_dump(), **update})


def _replace(events, number, **update):
    event_id = f"e0000000-0000-4000-8000-{number:012d}"
    return [_with(e, **update) if str(e.event_id) == event_id else e for e in events]


def _at(text):
    return datetime.fromisoformat(f"2026-12-01T{text}+00:00")


def test_golden_replay_reconciles():
    report = _report(_golden())

    assert report["status"] == "ok"
    assert _counts(report) == {
        "entries": 6, "primary": 2, "scan": 1, "watchlist_add": 1,
        "stock_open": 1, "catalog_error": 1,
    }
    assert report["totals"]["primary"]["rate"] == pytest.approx(2 / 6, abs=1e-6)
    assert report["breakdowns"]["entry_route"]["detail"]["primary"]["numerator"] == 1
    assert report["secondary"]["time_to_first_qualifying_action"] == {
        "converters": 2, "nonconverters": 4, "median_seconds": 210.0,
    }
    assert report["diagnostics"]["orphan_outcomes"]["numerator"] == 0


def test_duplicates_and_reordered_scan_receipts_leave_counts_unchanged():
    events = _golden()
    submitted, completed = events[6], events[7]
    assert (submitted.event, completed.event) == ("scan_submitted", "scan_completed")
    reordered = list(events)
    reordered[6] = _with(submitted, received_at=completed.received_at)
    reordered[7] = _with(completed, received_at=submitted.received_at)
    variant = [reordered[0], *reversed(reordered)]

    baseline, replayed = _report(events), _report(variant)

    assert replayed["diagnostics"].pop("duplicate_events") == 1
    assert replayed["diagnostics"].pop("input_events") == 20
    for key in ("duplicate_events", "input_events"):
        baseline["diagnostics"].pop(key)
    assert replayed == baseline


def test_retried_export_is_byte_identical(tmp_path):
    args = ["--manifest", str(MANIFEST), "--events", str(GOLDEN)]

    assert theme_report.main([*args, "--output", str(tmp_path / "a")]) == 0
    assert theme_report.main([*args, "--output", str(tmp_path / "b")]) == 0

    for name in ("report.json", "daily.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    exported = (tmp_path / "a" / "report.json").read_text() + (tmp_path / "a" / "daily.csv").read_text()
    for identifier in ("10000000-", "20000000-", "30000000-", "40000000-", "e0000000-"):
        assert identifier not in exported


def test_outcome_after_session_expiry_is_late_not_converted():
    # Scan completes at 10:04; the view 36 idle minutes later is outside the session.
    events = _replace(_golden(), 9, occurred_at=_at("10:40:00"))

    report = _report(events)

    assert _counts(report)["scan"] == 0
    assert _counts(report)["primary"] == 1
    assert report["diagnostics"]["late_outcomes"] == 1
    assert report["secondary"]["completed_scans_per_entry"]["numerator"] == 1


def test_cross_arm_event_is_logged_and_session_stays_in_its_entry_arm():
    events = _replace(_golden(), 5, assignment="discovery")

    report = _report(events)

    assert report["diagnostics"]["crossover_sessions"] == 1
    assert report["diagnostics"]["exposure_mismatch_sessions"] == 1
    assert list(report["breakdowns"]["assignment"]) == ["control"]
    assert _counts(report)["primary"] == 2


def test_missing_entry_is_an_orphan_diagnostic_that_blocks_inference():
    events = [e for e in _golden() if str(e.event_id) != "e0000000-0000-4000-8000-000000000001"]

    report = _report(events)

    assert report["status"] == "blocked"
    assert _counts(report)["entries"] == 5
    assert report["diagnostics"]["orphan_sessions"] == 1
    assert report["diagnostics"]["orphan_outcomes"] == {
        "numerator": 2, "denominator": 5, "rate": 0.4,
    }


def test_stale_theme_context_and_non_members_do_not_convert():
    # Session 1 opened theme T but its stock open names another theme's membership.
    events = _replace(_golden(), 4, theme_id=OTHER_THEME)
    events = _replace(events, 5, reason="duplicate")

    assert _counts(_report(events))["primary"] == 1


def test_excluded_traffic_and_late_receipts_never_count():
    events = _replace(_golden(), 5, environment="test")
    events = _replace(events, 9, received_at=_at("00:00:00") + timedelta(days=5))

    report = _report(events)

    assert report["diagnostics"]["excluded_events"] == {
        "environment": 1, "received_after_cutoff": 1,
    }
    assert _counts(report)["primary"] == 1


def test_no_entries_is_insufficient_with_absent_not_zero_rates():
    report = _report([])

    assert report["status"] == "insufficient"
    assert report["totals"]["primary"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert report["secondary"]["time_to_first_qualifying_action"]["median_seconds"] is None


def test_next_week_return_needs_device_keys_and_seven_observed_days():
    device = "50000000-0000-4000-8000-000000000001"
    events = [
        _with(e, device_key=device) if str(e.session_id).endswith("1") else e
        for e in _golden()
    ]
    follow = _with(
        events[2],
        event_id="e0000000-0000-4000-8000-000000000099",
        event="follow_changed",
        reason="followed",
        occurred_at=_at("09:01:30"),
    )
    visit = _with(
        events[2],
        event_id="e0000000-0000-4000-8000-000000000098",
        session_id="10000000-0000-4000-8000-000000000099",
        occurred_at=_at("09:00:00") + timedelta(days=3),
        received_at=_at("09:00:00") + timedelta(days=3),
    )
    window = {"window_end": "2026-12-09T00:00:00Z"}

    measured = _report([*events, follow, visit], **window)["secondary"]
    short_window = _report([*events, follow, visit])["secondary"]

    assert measured["next_week_return_to_followed_theme"] == {
        "status": "measured", "numerator": 1, "denominator": 1, "rate": 1.0,
    }
    assert short_window["next_week_return_to_followed_theme"]["denominator"] == 0
    assert _report(_golden())["secondary"]["next_week_return_to_followed_theme"]["status"] == "unavailable"


@pytest.mark.parametrize(
    "manifest",
    [
        "not json",
        json.dumps({"manifest_version": 1}),
        json.dumps({**json.loads(MANIFEST.read_text()), "window_end": "2026-11-30T00:00:00Z"}),
        json.dumps({**json.loads(MANIFEST.read_text()), "environments": ["staging"]}),
        json.dumps({**json.loads(MANIFEST.read_text()), "extra": 1}),
    ],
)
def test_invalid_manifest_exits_nonzero(tmp_path, manifest):
    path = tmp_path / "manifest.json"
    path.write_text(manifest)

    code = theme_report.main(
        ["--manifest", str(path), "--events", str(GOLDEN), "--output", str(tmp_path / "out")]
    )

    assert code == 2
    assert not (tmp_path / "out").exists()


def test_invalid_event_file_exits_nonzero(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(GOLDEN.read_text() + '{"event": "entry", "symbol": "NVDA"}\n')

    assert theme_report.main(
        ["--manifest", str(MANIFEST), "--events", str(events), "--output", str(tmp_path / "o")]
    ) == 2
    assert theme_report.main(
        ["--manifest", str(tmp_path / "missing.json"), "--output", str(tmp_path / "o")]
    ) == 2


def test_database_replay_matches_file_replay(tmp_path):
    from app.database import SessionLocal
    from app.services.theme_events import ThemeEventBatch, ThemeMeasurementSettings, store_theme_events

    events = _golden()
    with SessionLocal() as db:
        for start in range(0, len(events), 20):
            chunk = [e.model_dump(mode="json", exclude={"received_at"}) for e in events[start:start + 20]]
            store_theme_events(
                db,
                ThemeEventBatch.model_validate({"events": chunk}),
                received_at=datetime(2026, 12, 1, 15, tzinfo=timezone.utc),
                settings=ThemeMeasurementSettings(enabled=True),
            )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(MANIFEST.read_text())

    assert theme_report.main(["--manifest", str(manifest), "--output", str(tmp_path / "db")]) == 0
    from_db = json.loads((tmp_path / "db" / "report.json").read_text())
    assert _counts(from_db) == _counts(_report(events))
    assert from_db["events_sha256"] == _report(events)["events_sha256"]

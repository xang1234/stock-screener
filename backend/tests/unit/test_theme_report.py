from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from app.scripts import theme_report
from app.scripts.theme_report import ReportManifest, build_report, read_jsonl

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "theme_measurement"
GOLDEN = FIXTURES / "golden_events.jsonl"
BOUNDARY = FIXTURES / "boundary_events.jsonl"
MANIFEST = FIXTURES / "manifest.json"
OTHER_THEME = "20000000-0000-4000-8000-000000000002"
UNOPENED_THEME = "20000000-0000-4000-8000-000000000003"
GOLDEN_EVENTS_SHA256 = "6cbfb1b6dbe90d55bf183409424e48e1376b80dc10c0053d7590e334d110d3a9"
GOLDEN_COUNTS = {
    "entries": 6, "primary": 2, "scan": 1, "watchlist_add": 1, "stock_open": 1, "catalog_error": 1,
}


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


def _validated_copy(original, /, **update):
    return type(original).model_validate({**original.model_dump(), **update})


def _id(number):
    return f"e0000000-0000-4000-8000-{number:012d}"


def _replace(events, number, **update):
    return [_validated_copy(e, **update) if str(e.event_id) == _id(number) else e for e in events]


def _at(text):
    return datetime.fromisoformat(f"2026-12-01T{text}+00:00")


def test_golden_replay_reconciles():
    report = _report(_golden())

    assert report["status"] == "ok"
    assert _counts(report) == GOLDEN_COUNTS
    assert report["totals"]["primary"]["rate"] == pytest.approx(2 / 6, abs=1e-6)
    assert report["breakdowns"]["entry_route"]["detail"]["primary"]["numerator"] == 1
    assert report["breakdowns"]["stage"]["control"]["primary"]["numerator"] == 2
    assert report["secondary"]["time_to_first_qualifying_action"] == {
        "converters": 2, "nonconverters": 4, "median_seconds": 210.0,
    }
    # Three theme_open events plus the direct detail entry.
    assert report["secondary"]["follows_per_theme_open"]["denominator"] == 4
    assert report["diagnostics"]["orphan_outcomes"]["numerator"] == 0
    assert report["events_sha256"] == GOLDEN_EVENTS_SHA256


def test_duplicates_and_reordered_scan_receipts_leave_counts_unchanged():
    events = _golden()
    submitted, completed = events[6], events[7]
    assert (submitted.event, completed.event) == ("scan_submitted", "scan_completed")
    reordered = list(events)
    reordered[6] = _validated_copy(submitted, received_at=completed.received_at)
    reordered[7] = _validated_copy(completed, received_at=submitted.received_at)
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


def test_orphan_rate_above_the_limit_blocks_even_when_it_rounds_to_it():
    dropped = {_id(1), _id(5), _id(17)}
    events = [e for e in _golden() if str(e.event_id) not in dropped]

    report = _report(events, max_orphan_outcome_rate=0.333333)

    assert report["diagnostics"]["orphan_outcomes"] == {
        "numerator": 1, "denominator": 3, "rate": 0.333333,
    }
    assert report["status"] == "blocked"


def test_stale_theme_context_and_non_members_do_not_convert():
    events = _replace(_golden(), 4, theme_id=OTHER_THEME)
    events = _replace(events, 5, reason="duplicate")

    assert _counts(_report(events))["primary"] == 1


def test_actions_confirmed_after_another_theme_opens_keep_their_start_theme():
    company_open_id = 4
    watchlist_add_id = 5
    events = _replace(
        _golden(),
        company_open_id,
        event="theme_open",
        surface="overview",
        reason=None,
        theme_id=OTHER_THEME,
    )
    detail_entry = next(e for e in events if e.event == "entry" and e.surface == "detail")
    events.append(_validated_copy(
        detail_entry,
        event_id=_id(97),
        event="theme_open",
        surface="overview",
        theme_id=OTHER_THEME,
        occurred_at=_at("10:00:30"),
    ))

    report = _report(events)
    unopened = _report(_replace(events, watchlist_add_id, theme_id=UNOPENED_THEME))

    assert _counts(report) == {**GOLDEN_COUNTS, "stock_open": 0}
    assert report["secondary"]["confirmed_additions_per_entry"]["numerator"] == 1
    assert _counts(unopened)["watchlist_add"] == 0
    assert unopened["secondary"]["confirmed_additions_per_entry"]["numerator"] == 0


def test_a_bulk_addition_counts_every_member_it_created():
    watchlist_add_id = 5
    report = _report(_replace(_golden(), watchlist_add_id, eligible_count=150))

    assert report["secondary"]["confirmed_additions_per_entry"]["numerator"] == 150
    assert _counts(report) == GOLDEN_COUNTS

    zero = _report(_replace(_golden(), watchlist_add_id, eligible_count=0))
    assert zero["secondary"]["confirmed_additions_per_entry"]["numerator"] == 0
    assert _counts(zero)["watchlist_add"] == 0


def test_equal_timestamps_order_entry_then_theme_open_then_action():
    # The event IDs sort the action first, then the theme_open, then the entry.
    at = _at("09:00:00")
    events = _replace(_golden(), 1, event_id=_id(903))
    events = _replace(events, 3, occurred_at=at, event_id=_id(902))
    events = _replace(events, 4, occurred_at=at, event_id=_id(901))

    report = _report(events)

    assert _counts(report)["stock_open"] == 1
    assert report["diagnostics"]["events_before_entry"] == 0


@pytest.mark.parametrize("number", [8, 9], ids=["completion", "view"])
@pytest.mark.parametrize("reason", ["historical", "automatic", "duplicate", "non_member"])
def test_disqualified_scan_receipts_do_not_convert(number, reason):
    report = _report(_replace(_golden(), number, reason=reason))

    assert _counts(report)["scan"] == 0
    assert _counts(report)["primary"] == 1


def test_stage_breakdown_uses_the_exposure_at_entry():
    report = _report(_replace(_golden(), 6, stage="discovery"))

    stages = report["breakdowns"]["stage"]
    assert {name: tally["entries"] for name, tally in stages.items()} == {"control": 5, "discovery": 1}
    assert stages["discovery"]["scan"]["numerator"] == 1


def test_randomized_manifest_keeps_unkeyed_sessions_out_of_the_arms():
    keyed = "10000000-0000-4000-8000-000000000001"
    events = [
        _validated_copy(
            e,
            device_key="50000000-0000-4000-8000-000000000001",
            assignment="discovery",
            stage="discovery",
        )
        if str(e.session_id) == keyed else e
        for e in _golden()
    ]

    report, daily = build_report(events, _manifest(randomized=True), manifest_sha256="test")

    arms = report["breakdowns"]["assignment"]
    assert {name: tally["entries"] for name, tally in arms.items()} == {"discovery": 1, "unrandomized": 5}
    assert {row["assignment"] for row in daily} == {"discovery", "unrandomized"}
    assert list(_report(events)["breakdowns"]["assignment"]) == ["control", "discovery"]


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


def _follow_and_return_events():
    """Session 1 follows its theme and the same device reopens it three days later."""
    device = "50000000-0000-4000-8000-000000000001"
    events = [
        _validated_copy(e, device_key=device) if str(e.session_id).endswith("1") else e
        for e in _golden()
    ]
    follow = _validated_copy(
        events[2],
        event_id=_id(99),
        event="follow_changed",
        reason="followed",
        occurred_at=_at("09:01:30"),
        received_at=_at("09:01:31"),
    )
    visit = _validated_copy(
        events[2],
        event_id=_id(98),
        session_id="10000000-0000-4000-8000-000000000099",
        occurred_at=_at("09:00:00") + timedelta(days=3),
        received_at=_at("09:00:00") + timedelta(days=3),
    )
    return [*events, follow, visit]


def test_next_week_return_needs_device_keys_and_seven_observed_days():
    events = _follow_and_return_events()
    window = {"window_end": "2026-12-09T00:00:00Z"}

    measured = _report(events, **window)["secondary"]
    short_window = _report(events)["secondary"]

    assert measured["next_week_return_to_followed_theme"] == {
        "status": "measured", "numerator": 1, "denominator": 1, "rate": 1.0,
    }
    assert short_window["next_week_return_to_followed_theme"]["denominator"] == 0
    assert _report(_golden())["secondary"]["next_week_return_to_followed_theme"]["status"] == "unavailable"


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [("2026-12-03T00:00:00Z", (0, 0)), ("2026-12-09T00:00:00Z", (1, 1))],
    ids=["before-return-window-ends", "after-return-window-ends"],
)
def test_next_week_return_counts_only_follows_observed_through_the_cutoff(cutoff, expected):
    # A December 1 follow and a December 4 return received after a December 3 cutoff.
    report = _report(
        _follow_and_return_events(), window_end="2026-12-10T00:00:00Z", received_cutoff=cutoff
    )

    retention = report["secondary"]["next_week_return_to_followed_theme"]
    assert (retention["numerator"], retention["denominator"]) == expected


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


def _store(events):
    """Ingest events through the API's store path, each batch at its own receipt time."""
    from app.database import SessionLocal
    from app.services.theme_events import ThemeEventBatch, ThemeMeasurementSettings, store_theme_events

    # model_construct reads neither the environment nor .env.
    settings = ThemeMeasurementSettings.model_construct(enabled=True, device_keys_allowed=True)
    batches = defaultdict(list)
    for event in events:
        batches[event.received_at].append(event.model_dump(mode="json", exclude={"received_at"}))
    with SessionLocal() as db:
        for received_at, batch in batches.items():
            store_theme_events(
                db,
                ThemeEventBatch.model_validate({"events": batch}),
                received_at=received_at,
                settings=settings,
            )


def _replay_database_and_file(tmp_path, events, **manifest_overrides):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({**json.loads(MANIFEST.read_text()), **manifest_overrides}))
    export = tmp_path / "events.jsonl"
    export.write_text("".join(event.model_dump_json() + "\n" for event in events))
    _store(events)
    outputs = {}
    for source, extra in (("db", []), ("file", ["--events", str(export)])):
        out = tmp_path / source
        assert theme_report.main(["--manifest", str(manifest), "--output", str(out), *extra]) == 0
        outputs[source] = [(out / name).read_bytes() for name in ("report.json", "daily.csv")]

    assert outputs["db"] == outputs["file"]
    return json.loads(outputs["db"][0])


def test_database_and_file_replays_agree_across_session_boundaries(tmp_path):
    boundary = read_jsonl(BOUNDARY)
    unrelated = {"10000000-0000-4000-8000-000000000105", "10000000-0000-4000-8000-000000000106"}

    report = _replay_database_and_file(tmp_path, [*_golden(), *boundary])

    assert report["status"] == "ok"
    assert _counts(report) == GOLDEN_COUNTS
    assert report["diagnostics"]["orphan_sessions"] == 0
    assert report["diagnostics"]["late_scan_completions"] == 1
    related = [*_golden(), *(e for e in boundary if str(e.session_id) not in unrelated)]
    assert report["events_sha256"] == _report(related)["events_sha256"]


def test_database_replay_keeps_next_week_return_to_a_followed_theme(tmp_path):
    report = _replay_database_and_file(
        tmp_path, _follow_and_return_events(), window_end="2026-12-09T00:00:00Z"
    )

    assert report["secondary"]["next_week_return_to_followed_theme"] == {
        "status": "measured", "numerator": 1, "denominator": 1, "rate": 1.0,
    }

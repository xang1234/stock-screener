from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from app.scripts import replay_scoreboard_ledger as cli
from app.scripts.scoreboard_ledger import (
    LedgerDay,
    Origin,
    PresetMatch,
    asset_name,
    canonical_line,
    load_ledger,
    read_lines,
    write_ledger,
)
from app.services.scoreboard_replay_service import ReplayedSession, replay_presets

DEF = "aaaaaaaaaaaaaaaa"
FIRST_RECORDED = date(2026, 10, 5)
MINERVINI_SCREENS = sorted(replay_presets(["minervini"]))


def day(as_of: date, origin: Origin = Origin.REPLAY, symbols: tuple[str, ...] = ("AAA",)) -> LedgerDay:
    published_at = datetime.combine(as_of, datetime.min.time(), tzinfo=timezone.utc).replace(hour=20)
    return LedgerDay(as_of, published_at, origin, {preset: PresetMatch(DEF, symbols) for preset in MINERVINI_SCREENS})


RECORDED = [canonical_line(day(as_of, Origin.ARTIFACT_PRE_STAGE_FIX)) for as_of in (FIRST_RECORDED, date(2026, 10, 6))]


@pytest.fixture
def ledger_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "current"
    directory.mkdir()
    write_ledger(directory / asset_name("US"), RECORDED)
    return directory


def write_replay(path: Path, *days: date) -> Path:
    path.write_text("".join(f"{canonical_line(day(as_of))}\n" for as_of in days), encoding="utf-8")
    return path


def run(ledger_dir: Path, out: Path, start: str, end: str, screeners: str = "minervini") -> int:
    return cli.main(["run", "--market", "US", "--start", start, "--end", end, "--screeners", screeners,
                     "--ledger-dir", str(ledger_dir), "--out", str(out)])


def test_run_appends_each_new_session_and_skips_dates_the_file_holds(tmp_path, ledger_dir, monkeypatch, capsys):
    out = write_replay(tmp_path / "us.jsonl", date(2026, 9, 28))
    asked = []

    def fake_replay_days(session_factory, market, *, start, end, screeners, skip):
        asked.append((market, start, end, tuple(screeners), set(skip)))
        for as_of in (date(2026, 9, 28), date(2026, 9, 29), date(2026, 9, 30), date(2026, 10, 1)):
            if as_of not in skip:
                failure = "scan errors" if as_of == date(2026, 9, 30) else None
                yield ReplayedSession(as_of, 3, int(failure is not None), 1.5, failure, None if failure else day(as_of))

    monkeypatch.setattr(cli, "replay_days", fake_replay_days)

    exit_code = run(ledger_dir, out, "2026-09-28", "2026-10-02")

    assert asked == [("US", date(2026, 9, 28), date(2026, 10, 2), ("minervini",), {date(2026, 9, 28)})]
    assert out.read_text(encoding="utf-8").split("\n")[:-1] == [
        canonical_line(day(as_of)) for as_of in (date(2026, 9, 28), date(2026, 9, 29), date(2026, 10, 1))
    ]
    assert exit_code == 1
    assert "2026-09-30 scored=3 errors=1 1.5s FAILED: scan errors" in capsys.readouterr().out


def test_run_refuses_an_end_on_or_after_the_ledgers_first_day(tmp_path, ledger_dir, monkeypatch):
    monkeypatch.setattr(cli, "replay_days", lambda *args, **kwargs: pytest.fail("scored a session"))

    assert run(ledger_dir, tmp_path / "us.jsonl", "2026-09-28", FIRST_RECORDED.isoformat()) == 1
    assert not (tmp_path / "us.jsonl").exists()


def merge(ledger_dir: Path, output: Path, *replays: Path) -> int:
    return cli.main(["merge", "--market", "US", "--ledger-dir", str(ledger_dir), "--replay", *map(str, replays),
                     "--output", str(output)])


def test_merge_puts_replay_days_ahead_of_every_existing_line_byte_for_byte(tmp_path, ledger_dir):
    first = write_replay(tmp_path / "a.jsonl", date(2026, 9, 30), date(2026, 9, 29))
    second = write_replay(tmp_path / "b.jsonl", date(2026, 10, 2))

    assert merge(ledger_dir, tmp_path / "merged", first, second) == 0

    merged = tmp_path / "merged" / asset_name("US")
    assert read_lines(merged, "US") == [
        *(canonical_line(day(as_of)) for as_of in (date(2026, 9, 29), date(2026, 9, 30), date(2026, 10, 2))),
        *RECORDED,
    ]
    assert [ledger_day.origin for ledger_day in load_ledger(merged, "US").values()] == [Origin.REPLAY] * 3 + [
        Origin.ARTIFACT_PRE_STAGE_FIX
    ] * 2


@pytest.mark.parametrize(
    "replays",
    [
        pytest.param([[FIRST_RECORDED]], id="on-the-first-day"),
        pytest.param([[date(2026, 10, 7)]], id="after-the-first-day"),
        pytest.param([[date(2026, 9, 29)], [date(2026, 9, 29)]], id="duplicate-across-files"),
        pytest.param([[date(2026, 9, 29), date(2026, 9, 29)]], id="duplicate-in-a-file"),
    ],
)
def test_merge_refuses_a_replay_date_it_cannot_add_and_writes_nothing(tmp_path, ledger_dir, replays, capsys):
    paths = [write_replay(tmp_path / f"{index}.jsonl", *days) for index, days in enumerate(replays)]

    assert merge(ledger_dir, tmp_path / "merged", *paths) == 1
    assert not (tmp_path / "merged" / asset_name("US")).exists()
    assert "::error::" in capsys.readouterr().out


def test_merge_refuses_a_recorded_day_in_a_replay_file(tmp_path, ledger_dir):
    path = tmp_path / "a.jsonl"
    path.write_text(f"{canonical_line(day(date(2026, 9, 29), Origin.LIVE))}\n", encoding="utf-8")

    assert merge(ledger_dir, tmp_path / "merged", path) == 1


def test_run_drops_a_partial_last_line_and_resumes_after_the_complete_ones(tmp_path, ledger_dir, monkeypatch):
    out = write_replay(tmp_path / "us.jsonl", date(2026, 9, 28))
    with out.open("a", encoding="utf-8") as handle:
        handle.write(canonical_line(day(date(2026, 9, 29)))[:40])
    skipped = []

    def fake_replay_days(session_factory, market, *, start, end, screeners, skip):
        skipped.append(set(skip))
        yield ReplayedSession(date(2026, 9, 29), 3, 0, 1.5, None, day(date(2026, 9, 29)))

    monkeypatch.setattr(cli, "replay_days", fake_replay_days)

    assert run(ledger_dir, out, "2026-09-28", "2026-09-29") == 0
    assert skipped == [{date(2026, 9, 28)}]
    assert out.read_text(encoding="utf-8") == "".join(
        f"{canonical_line(day(as_of))}\n" for as_of in (date(2026, 9, 28), date(2026, 9, 29))
    )


def test_run_refuses_a_file_replayed_with_other_screeners(tmp_path, ledger_dir, monkeypatch):
    out = write_replay(tmp_path / "us.jsonl", date(2026, 9, 28))
    monkeypatch.setattr(cli, "replay_days", lambda *args, **kwargs: pytest.fail("scored a session"))

    assert run(ledger_dir, out, "2026-09-28", "2026-09-30", "minervini,setup_engine") == 1


def test_merge_refuses_replay_files_with_different_screens(tmp_path, ledger_dir):
    first = write_replay(tmp_path / "a.jsonl", date(2026, 9, 29))
    other = LedgerDay(date(2026, 9, 30), day(date(2026, 9, 30)).published_at, Origin.REPLAY,
                      {"minervini": PresetMatch(DEF, ("AAA",)), "vcp": PresetMatch(DEF, ())})
    second = tmp_path / "b.jsonl"
    second.write_text(f"{canonical_line(other)}\n", encoding="utf-8")

    assert merge(ledger_dir, tmp_path / "merged", first, second) == 1
    assert not (tmp_path / "merged" / asset_name("US")).exists()

"""Social run retention (scripts/prune_social_runs.py)."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401  (registers every table)
from app.database import Base
from app.infra.db.models.social_analysis import (
    SocialExtractionWork,
    SocialRunWork,
    SocialThemeAssociation,
    SocialThemeDecision,
)
from app.infra.db.models.social_signals import (
    SocialSignalRun,
    SocialSignalRunPointer,
    SocialSignalSnapshot,
    SocialSourceRegistry,
)
from app.models.theme import ContentItem, ThemeCluster, ThemeMention
from app.services.social_run_retention import SocialRunPruneReport, prune_social_runs

NOW = datetime.now(timezone.utc)


@pytest.fixture
def session_factory():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _foreign_keys(dbapi_conn, _record):
        # ON DELETE RESTRICT is enforced, so a parent deleted before its
        # children fails the test.
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as setup:
        setup.add(SocialSourceRegistry(id=1))
        item = ContentItem(source_type="twitter", external_id="post-1", content="$AAA")
        setup.add(item)
        setup.flush()
        setup.add(
            SocialExtractionWork(
                id=1,
                content_item_id=item.id,
                input_hash="hash",
                prompt_version="v1",
                schema_version="v1",
                selected_model="model",
                input_snapshot_json={},
            )
        )
        setup.commit()
    yield factory
    engine.dispose()


@pytest.fixture
def session(session_factory):
    with session_factory() as sess:
        yield sess


def _run(session, run_id, status, *, age_days=30):
    """A run with one snapshot and one work link, linked while it ran."""
    session.add(
        SocialSignalRun(
            id=run_id,
            registry_id=1,
            registry_version=1,
            mode="live",
            provider="official",
            status="running",
            source_outcomes_json={},
            application_progress_json={},
            feature_run_ids_json={},
            exposure_dates_json={},
            coverage_json={},
            created_at=NOW - timedelta(days=age_days),
        )
    )
    session.flush()
    session.add(
        SocialSignalSnapshot(
            run_id=run_id,
            window_days=1,
            candidate_key="US:AAA",
            state="watch",
            explanation_json={},
            coverage_json={},
            resolution_policy_version="v1",
            formula_version="v1",
            mention_count=1,
            observed_list_count=1,
            enabled_list_count=1,
            normalization_scope="market",
        )
    )
    session.add(SocialRunWork(run_id=run_id, work_id=1, input_hash="hash", included_at=NOW))
    session.flush()
    session.get(SocialSignalRun, run_id).status = status
    session.commit()


def _reference(session, kind, run_id):
    if kind == "pointer":
        session.add(SocialSignalRunPointer(key="latest_published", run_id=run_id))
    elif kind == "mention":
        session.add(ThemeMention(social_run_id=run_id, source_type="twitter", raw_theme="AI"))
    else:
        theme = ThemeCluster(name="AI", canonical_key="ai", display_name="AI")
        session.add(theme)
        session.flush()
        association = SocialThemeAssociation(
            theme_cluster_id=theme.id,
            market="US",
            canonical_symbol="AAA",
            policy_version="v1",
            first_seen_at=NOW,
            updated_at=NOW,
        )
        session.add(association)
        session.flush()
        session.add(
            SocialThemeDecision(
                association_id=association.id,
                run_id=run_id,
                actor="system",
                reason="test",
                before_state="proposed",
                after_state="accepted",
                policy_version="v1",
                evidence_work_ids=[1],
                created_at=NOW,
            )
        )
    session.commit()


def _run_ids(session) -> set[str]:
    return set(session.scalars(select(SocialSignalRun.id)))


def _child_run_ids(session) -> set[str]:
    return set(session.scalars(select(SocialSignalSnapshot.run_id))) | set(
        session.scalars(select(SocialRunWork.run_id))
    )


# ── prune_social_runs ───────────────────────────────────────────────────


def test_dry_run_reports_what_apply_would_delete_and_deletes_nothing(session):
    _run(session, "failed-old", "failed", age_days=30)
    _run(session, "pub-old", "published", age_days=20)
    _run(session, "pub-new", "published", age_days=10)

    report = prune_social_runs(session, keep_published_runs=1)

    assert report == SocialRunPruneReport(
        dry_run=True,
        failed_run_ids=("failed-old",),
        published_run_ids=("pub-old",),
        snapshot_rows=2,
        work_rows=2,
    )
    assert _run_ids(session) == {"failed-old", "pub-old", "pub-new"}
    assert _child_run_ids(session) == {"failed-old", "pub-old", "pub-new"}


def test_apply_deletes_runs_after_their_children_and_converges(session):
    _run(session, "failed-old", "failed", age_days=30)
    _run(session, "pub-old", "published", age_days=20)
    _run(session, "pub-new", "published", age_days=10)

    report = prune_social_runs(session, keep_published_runs=1, dry_run=False)
    session.commit()

    assert (report.failed_run_ids, report.published_run_ids) == (("failed-old",), ("pub-old",))
    assert _run_ids(session) == {"pub-new"}
    assert _child_run_ids(session) == {"pub-new"}
    again = prune_social_runs(session, keep_published_runs=1, dry_run=False)
    assert again == SocialRunPruneReport(
        dry_run=False, failed_run_ids=(), published_run_ids=(), snapshot_rows=0, work_rows=0
    )


@pytest.mark.parametrize(
    ("kind", "run_id"),
    [
        ("pointer", "pub-old"),
        ("mention", "failed-old"),
        ("mention", "pub-old"),
        ("decision", "failed-old"),
        ("decision", "pub-old"),
    ],
)
def test_a_referenced_run_is_never_deleted(session, kind, run_id):
    _run(session, "failed-old", "failed", age_days=30)
    _run(session, "pub-old", "published", age_days=20)
    _run(session, "pub-new", "published", age_days=10)
    _reference(session, kind, run_id)

    prune_social_runs(session, keep_failed_days=0, keep_published_runs=0, dry_run=False)
    session.commit()

    assert _run_ids(session) == {run_id}
    assert _child_run_ids(session) == {run_id}


def test_failed_runs_stay_for_the_window(session):
    _run(session, "young", "failed", age_days=3)
    _run(session, "old", "failed", age_days=8)

    assert prune_social_runs(session, keep_failed_days=7).failed_run_ids == ("old",)
    assert prune_social_runs(session, keep_failed_days=0).failed_run_ids == ("old", "young")


def test_keeps_the_newest_published_runs_by_creation(session):
    # Ids sort opposite to creation, so only creation order can pick the newest.
    for run_id, age_days in (("a", 1), ("b", 2), ("c", 3), ("d", 4)):
        _run(session, run_id, "published", age_days=age_days)

    assert prune_social_runs(session, keep_published_runs=2).published_run_ids == ("c", "d")


def test_none_keeps_every_published_run_and_other_states_always_stay(session):
    _run(session, "published", "published")
    for status in ("running", "staged", "completed"):
        _run(session, status, status, age_days=30)

    report = prune_social_runs(session, keep_failed_days=0)

    assert (report.failed_run_ids, report.published_run_ids) == ((), ())
    assert prune_social_runs(session, keep_published_runs=0).published_run_ids == ("published",)


@pytest.mark.parametrize("kwargs", [{"keep_published_runs": -1}, {"keep_failed_days": -1}])
def test_negative_windows_are_refused(session, kwargs):
    with pytest.raises(ValueError, match=">= 0"):
        prune_social_runs(session, **kwargs)


def test_the_weekly_task_deletes_old_failed_runs_and_keeps_every_published_run(
    monkeypatch, session_factory, session
):
    from app.tasks import social_run_retention_tasks

    for run_id in ("pub-1", "pub-2", "pub-3"):
        _run(session, run_id, "published")
    _run(session, "failed-old", "failed", age_days=8)
    _run(session, "failed-young", "failed", age_days=1)
    monkeypatch.setattr(social_run_retention_tasks, "SessionLocal", session_factory)

    result = social_run_retention_tasks.prune_failed_social_runs()

    assert (result["failed_run_ids"], result["published_run_ids"]) == (("failed-old",), ())
    assert _run_ids(session) == {"pub-1", "pub-2", "pub-3", "failed-young"}


# ── scripts/prune_social_runs.py ─────────────────────────────────────────


def _script():
    path = Path(__file__).parents[2] / "scripts" / "prune_social_runs.py"
    spec = importlib.util.spec_from_file_location("prune_social_runs_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "argv",
    [
        ["--keep-published", "-1"],
        ["--keep-failed-days", "-3"],
        ["--keep-published", "many"],
        ["--vacuum-full"],
        ["--dry-run", "--vacuum-full"],
        ["--dry-run", "--apply"],
    ],
)
def test_script_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        _script().main(argv)
    assert exc.value.code == 2


def _fake_stack(monkeypatch, script):
    calls = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def commit(self):
            calls.append("commit")

    class FakeConnection(FakeSession):
        def execute(self, statement):
            calls.append(str(statement))

    def prune(_session, **kwargs):
        calls.append(("prune", kwargs))
        return SocialRunPruneReport(
            dry_run=kwargs["dry_run"],
            failed_run_ids=(),
            published_run_ids=(),
            snapshot_rows=0,
            work_rows=0,
        )

    monkeypatch.setattr(script, "SessionLocal", FakeSession)
    monkeypatch.setattr(script, "prune_social_runs", prune)
    monkeypatch.setattr(
        script,
        "engine",
        SimpleNamespace(execution_options=lambda **_k: SimpleNamespace(connect=FakeConnection)),
    )
    return calls


def test_script_defaults_to_a_dry_run_of_failed_runs(monkeypatch):
    script = _script()
    calls = _fake_stack(monkeypatch, script)

    assert script.main([]) == 0

    assert calls == [
        ("prune", {"keep_failed_days": 7, "keep_published_runs": None, "dry_run": True})
    ]


def test_script_applies_commits_and_vacuums(monkeypatch):
    script = _script()
    calls = _fake_stack(monkeypatch, script)

    argv = ["--apply", "--keep-published", "30", "--keep-failed-days", "0", "--vacuum-full"]
    assert script.main(argv) == 0

    assert calls == [
        ("prune", {"keep_failed_days": 0, "keep_published_runs": 30, "dry_run": False}),
        "commit",
        "VACUUM FULL ANALYZE social_signal_snapshots",
        "VACUUM FULL ANALYZE social_run_work",
        "VACUUM FULL ANALYZE social_signal_runs",
        "VACUUM FULL ANALYZE scan_results",
    ]

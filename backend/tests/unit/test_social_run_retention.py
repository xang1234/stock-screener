"""Social run retention (scripts/prune_social_runs.py)."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event, select, update
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401  (registers every table)
from app.database import Base
from app.domain.social_signals.records import (
    SocialPostRecord,
    SocialReadRequest,
    SocialSourceBatch,
    SocialSourceOutcome,
)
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
from app.infra.db.repositories.social_refresh_support import (
    RETAINED_EVIDENCE,
    SocialScoringEvidenceReader,
)
from app.infra.db.repositories.social_signal_writer import SocialSignalWriter
from app.models.theme import ContentItem, ThemeCluster, ThemeMention
from app.services.social_run_retention import SocialRunPruneReport, prune_social_runs
from app.services.social_source_admin_service import SocialSourceAdminService

NOW = datetime.now(timezone.utc)


def _sqlite(url):
    engine = create_engine(url)

    @event.listens_for(engine, "connect")
    def _foreign_keys(dbapi_conn, _record):
        # ON DELETE RESTRICT is enforced, so a parent deleted before its
        # children fails the test.
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def session_factory():
    engine = _sqlite("sqlite:///:memory:")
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


def _run(session, run_id, status, *, age_days=30, closed_days=None):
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
    run = session.get(SocialSignalRun, run_id)
    run.status = status
    if closed_days is not None:
        run.completed_at = NOW - timedelta(days=closed_days)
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
    # Spaced wider than RETAINED_EVIDENCE, so scoring the pointer's run reads none.
    _run(session, "failed-old", "failed", age_days=60)
    _run(session, "pub-old", "published", age_days=40)
    _run(session, "pub-new", "published", age_days=20)
    _reference(session, kind, run_id)

    prune_social_runs(session, keep_failed_days=0, keep_published_runs=0, dry_run=False)
    session.commit()

    assert _run_ids(session) == {run_id}
    assert _child_run_ids(session) == {run_id}


def test_failed_runs_stay_for_the_window(session):
    _run(session, "young", "failed", age_days=20)
    _run(session, "old", "failed", age_days=30)

    assert prune_social_runs(session, keep_failed_days=25).failed_run_ids == ("old",)
    assert prune_social_runs(session, keep_failed_days=0).failed_run_ids == ("old", "young")


def test_a_failed_run_ages_from_when_it_closed(session):
    # Open for weeks, closed two days ago.
    _run(session, "closed-late", "failed", age_days=30, closed_days=2)

    assert prune_social_runs(session, keep_failed_days=7).failed_run_ids == ()
    assert prune_social_runs(session, keep_failed_days=1).failed_run_ids == ("closed-late",)


def test_keeps_the_newest_published_runs_by_creation(session):
    # Ids sort opposite to creation, so only creation order can pick the newest.
    for run_id, age_days in (("a", 21), ("b", 22), ("c", 23), ("d", 24)):
        _run(session, run_id, "published", age_days=age_days)

    assert prune_social_runs(session, keep_published_runs=2).published_run_ids == ("c", "d")


def test_none_keeps_every_published_run_and_other_states_always_stay(session):
    # Older than anything the open runs score.
    _run(session, "published", "published", age_days=50)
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
    _run(session, "failed-old", "failed", age_days=RETAINED_EVIDENCE.days + 1)
    _run(session, "failed-young", "failed", age_days=1)
    monkeypatch.setattr(social_run_retention_tasks, "SessionLocal", session_factory)

    result = social_run_retention_tasks.prune_failed_social_runs()

    assert (result["failed_run_ids"], result["published_run_ids"]) == (("failed-old",), ())
    assert _run_ids(session) == {"pub-1", "pub-2", "pub-3", "failed-young"}


# ── runs the social readers still read ──────────────────────────────────


@pytest.fixture
def store(tmp_path):
    """Runs the real writer collects and the real readers score."""
    engine = _sqlite(f"sqlite:///{tmp_path / 'social.sqlite'}")
    factory = sessionmaker(engine, expire_on_commit=False, autoflush=False)
    with factory() as db:
        SocialSourceAdminService(db).ensure_seed_sources()
    with factory.begin() as db:
        registry = db.get(SocialSourceRegistry, 1)
        registry.mode, registry.provider = "live", "official"
    yield factory
    engine.dispose()


def _collect(store, run_id, age_days, *, status="failed", intent="initial"):
    """A generation that read one post from source 1, then closed as ``status``."""
    at = NOW - timedelta(days=age_days)
    writer = SocialSignalWriter(store, clock=lambda: at)
    writer.create_run(run_id, at)
    post_id = f"{age_days}00"
    request = SocialReadRequest(
        f"request-{run_id}", "1", "1522014550211457024", intent, at, 1000, at - timedelta(days=14)
    )
    post = SocialPostRecord(
        "official", post_id, "1", "$AAA supplies cooling",
        f"https://x.com/a/status/{post_id}", "a", at - timedelta(hours=1), at,
    )
    outcome = SocialSourceOutcome(
        "success", "pending", "limited", ("post_cap",), (), post.created_at, post.created_at,
        1, None, None, proposed_progress=f"cursor-{run_id}",
    )
    writer.persist_observations(SocialSourceBatch(request, (post,), outcome), run_id=run_id)
    runs = SocialSignalRun.__table__
    with store.begin() as db:
        if status == "failed":
            # How a published generation closes the older one it supersedes.
            SocialSignalWriter._close_runs(db, "generation_superseded", at, runs.c.id == run_id)
        elif status != "running":
            db.execute(update(runs).where(runs.c.id == run_id).values(status=status, completed_at=at))
    return at


def _prune(store, **kwargs):
    with store() as db:
        report = prune_social_runs(db, dry_run=False, **kwargs)
        db.commit()
    return report


def _post_ids(retained):
    return {post.provider_post_id for _, post in retained}


def test_the_runs_holding_collection_progress_stay_however_old(store):
    # A superseded backfill keeps the newest initial read; its replay would be
    # skipped, so losing it restarts a full initial backfill.
    _collect(store, "older-initial", 60)
    _collect(store, "latest-initial", 50)
    _collect(store, "latest-read", 40, intent="incremental")
    writer = SocialSignalWriter(store)
    before = writer.latest_collection_progress("1", "official")
    assert before.cursor == "cursor-latest-initial"

    report = _prune(store, keep_failed_days=0)

    assert report.failed_run_ids == ("older-initial",)
    with store() as db:
        assert _run_ids(db) == {"latest-initial", "latest-read"}
    assert writer.latest_collection_progress("1", "official") == before


@pytest.mark.parametrize("status", ["failed", "published"])
def test_runs_inside_the_evidence_window_stay_whatever_the_windows(store, status):
    _collect(store, "in-window", RETAINED_EVIDENCE.days - 1, status=status)
    _collect(store, "current", 0, status="running")
    reader = SocialScoringEvidenceReader(store)
    before = reader.retained_posts("current", NOW), reader.read("current", NOW)
    assert _post_ids(before[0]) == {f"{RETAINED_EVIDENCE.days - 1}00"}

    report = _prune(store, keep_failed_days=0, keep_published_runs=0)

    assert (report.failed_run_ids, report.published_run_ids) == ((), ())
    assert (reader.retained_posts("current", NOW), reader.read("current", NOW)) == before


@pytest.mark.parametrize("anchor_status", ["published", "staged"])
def test_runs_the_published_or_an_open_generation_scores_stay(store, anchor_status):
    # The evidence page scores the pointer's run, and staging and publication
    # score an open run, each as of its own creation.
    _collect(store, "outside", 50)
    _collect(store, "read-by-anchor", 30)
    anchor_at = _collect(store, "anchor", 20, status=anchor_status)
    if anchor_status == "published":
        with store.begin() as db:
            db.add(SocialSignalRunPointer(key="latest_published", run_id="anchor"))
    reader = SocialScoringEvidenceReader(store)
    before = reader.retained_posts("anchor", anchor_at)
    assert _post_ids(before) == {"3000"}

    report = _prune(store, keep_failed_days=0, keep_published_runs=0)

    assert (report.failed_run_ids, report.published_run_ids) == (("outside",), ())
    assert reader.retained_posts("anchor", anchor_at) == before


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
        (
            "prune",
            {"keep_failed_days": RETAINED_EVIDENCE.days, "keep_published_runs": None, "dry_run": True},
        )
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

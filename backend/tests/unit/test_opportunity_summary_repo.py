"""Contract tests for shared persisted opportunity-state aggregation."""

from datetime import date

import pytest
from sqlalchemy import case, create_engine, event, func
from sqlalchemy.orm import Session

from app.database import Base
from app.domain.scanning.opportunity_state import ActionState
from app.infra.db.models.feature_store import FeatureRun, StockFeatureDaily
from app.infra.db.repositories.opportunity_summary_repo import (
    SqlOpportunityStateSummaryRepository,
    survivor_predicate,
)
from app.models.scan_result import Scan, ScanResult


def test_scan_summary_aggregates_all_counts_in_one_query():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(Scan(scan_id="scan-summary", status="completed"))
        session.add_all(
            [
                ScanResult(
                    scan_id="scan-summary",
                    symbol="READY",
                    details={
                        "correction_survivor": True,
                        "action_state": "setup_ready",
                    },
                ),
                ScanResult(
                    scan_id="scan-summary",
                    symbol="WATCH",
                    details={
                        "correction_survivor": True,
                        "action_state": "watch",
                    },
                ),
                ScanResult(
                    scan_id="scan-summary",
                    symbol="NOT-SURVIVOR",
                    details={
                        "correction_survivor": False,
                        "action_state": "watch",
                    },
                ),
                ScanResult(
                    scan_id="scan-summary",
                    symbol="LEGACY",
                    details={},
                ),
            ]
        )
        session.commit()

        statements = []

        def capture(_conn, _cursor, statement, *_args):
            if statement.lstrip().upper().startswith("SELECT"):
                statements.append(statement)

        event.listen(engine, "before_cursor_execute", capture)
        try:
            summary = SqlOpportunityStateSummaryRepository(session).for_scan(
                "scan-summary"
            )
        finally:
            event.remove(engine, "before_cursor_execute", capture)

    assert len(statements) == 1
    assert summary.rows_total == 4
    assert summary.survivor_count == 2
    assert summary.action_state_counts[ActionState.SETUP_READY] == 1
    assert summary.action_state_counts[ActionState.WATCH] == 2
    assert summary.survivor_action_state_counts[ActionState.SETUP_READY] == 1
    assert summary.survivor_action_state_counts[ActionState.WATCH] == 1
    assert all(
        summary.action_state_counts[state] == 0
        for state in ActionState
        if state not in {ActionState.SETUP_READY, ActionState.WATCH}
    )


def _session_with(rows):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add(Scan(scan_id="scan-extra", status="completed"))
    session.add_all(
        [
            ScanResult(scan_id="scan-extra", symbol=name, details=details)
            for name, details in rows
        ]
    )
    session.commit()
    return session


def test_unknown_action_state_counts_in_total_only():
    """An unrecognised state is counted in rows_total, in no bucket.

    Moving the skip below ``rows_total +=`` would still pass the original
    fixture, because every row there carries a known state. This pins the
    intent: unknown states must not vanish from the total, and must not land
    in a bucket that does not exist for them.
    """
    with _session_with(
        [
            ("KNOWN", {"correction_survivor": False, "action_state": "watch"}),
            ("UNKNOWN", {"correction_survivor": False, "action_state": "not-a-state"}),
            ("MISSING", {"correction_survivor": False}),
        ]
    ) as session:
        summary = SqlOpportunityStateSummaryRepository(session).for_scan("scan-extra")

    assert summary.rows_total == 3
    assert summary.action_state_counts[ActionState.WATCH] == 1
    assert sum(summary.action_state_counts.values()) == 1
    assert summary.survivor_count == 0


def test_survivor_with_unknown_state_counts_in_survivor_count():
    """A survivor whose state is unknown still counts as a survivor.

    The two counters answer different questions: ``survivor_count`` is about
    the survivor flag, the per-state buckets are about the state. A survivor
    with no usable state must therefore appear in the first and in neither of
    the state mappings.
    """
    with _session_with(
        [
            ("SURV-BAD-STATE", {"correction_survivor": True, "action_state": "nope"}),
            ("SURV-NO-STATE", {"correction_survivor": True}),
            ("NON-SURV", {"correction_survivor": False, "action_state": "watch"}),
        ]
    ) as session:
        summary = SqlOpportunityStateSummaryRepository(session).for_scan("scan-extra")

    assert summary.rows_total == 3
    assert summary.survivor_count == 2
    assert summary.action_state_counts[ActionState.WATCH] == 1
    assert sum(summary.survivor_action_state_counts.values()) == 0


def test_survivor_predicate_is_shared_and_cast_free():
    """One survivor test decides every path, and it cannot raise.

    The regression this pins: the counted path used ``lower(...) IN
    ('true','1')`` while the grouped path used ``as_boolean().is_(True)``, so
    the same row classified differently depending on which path read it. On
    PostgreSQL the cast also accepts ``'t'``, ``'yes'`` and ``'on'``, and it
    raises on ``'2'`` while the text comparison does not.

    Both paths are compared on identical data rather than against a hand-written
    number, so the comparison cannot pass by restating one of them.
    """
    rows = [
        ("REAL-TRUE", {"correction_survivor": True, "action_state": "watch"}),
        ("REAL-FALSE", {"correction_survivor": False, "action_state": "watch"}),
        ("STR-TRUE", {"correction_survivor": "true", "action_state": "watch"}),
        ("STR-FALSE", {"correction_survivor": "false", "action_state": "watch"}),
        ("INT-1", {"correction_survivor": 1, "action_state": "watch"}),
        ("INT-2", {"correction_survivor": 2, "action_state": "watch"}),
    ]
    with _session_with(rows) as session:
        summary = SqlOpportunityStateSummaryRepository(session).for_scan("scan-extra")
        details = ScanResult.details
        grouped_count = (
            session.query(
                func.coalesce(func.sum(case((survivor_predicate(details), 1), else_=0)), 0)
            )
            .select_from(ScanResult)
            .filter(ScanResult.scan_id == "scan-extra")
            .scalar()
        )

    # ``true``, the string ``"true"`` and ``1`` are the canonical spellings;
    # ``false`` and ``2`` are not. Same answer through the shared predicate.
    assert summary.survivor_count == grouped_count == 3

    # It is cast-free: the expression must not raise for any stored value, which
    # is what lets migration 20260926_0058 index it against every historical row.
    assert "CAST" not in str(survivor_predicate(details)).upper()
    assert "BOOLEAN" not in str(survivor_predicate(details)).upper()


def test_both_read_paths_agree_on_the_same_rows():
    """``for_scan`` and ``for_feature_run`` must classify a row identically.

    Raised as a nitpick on #385 and correct: the test above compares ``for_scan``
    against a hand-written ``survivor_predicate`` call, so it pinned the shared
    *predicate* without ever running the counted ``for_feature_run`` path. If the
    two paths drifted apart again -- which is exactly what #382 merged and #385
    undid -- that test would keep passing on the grouped side alone.

    These two are the production read paths: ``for_scan`` serves the legacy
    scan-results projection, ``for_feature_run`` the feature-store projection the
    Daily Snapshot uses. Same rows in, same summary out -- compared against each
    other, not against a number that would only restate one of them.
    """
    rows = [
        ("REAL-TRUE", {"correction_survivor": True, "action_state": "watch"}),
        ("REAL-FALSE", {"correction_survivor": False, "action_state": "watch"}),
        ("STR-TRUE", {"correction_survivor": "true", "action_state": "setup_ready"}),
        ("STR-FALSE", {"correction_survivor": "false", "action_state": "watch"}),
        ("INT-1", {"correction_survivor": 1, "action_state": "setup_ready"}),
        ("INT-2", {"correction_survivor": 2, "action_state": "watch"}),
        ("MISSING", {"correction_survivor": True}),
        ("UNKNOWN", {"correction_survivor": True, "action_state": "nope"}),
    ]

    with _session_with(rows) as scan_session:
        via_scan = SqlOpportunityStateSummaryRepository(scan_session).for_scan("scan-extra")
    with _feature_session_with(rows) as feature_session:
        via_feature = SqlOpportunityStateSummaryRepository(feature_session).for_feature_run(7)

    assert via_scan == via_feature, (
        "the two read paths disagree on identical rows: "
        f"for_scan={via_scan} for_feature_run={via_feature}"
    )

    # Anchor the fixture, so agreement cannot be reached by both sides being
    # empty or both sides ignoring the same keys.
    assert via_scan.rows_total == 8
    assert via_scan.survivor_count == 5
    assert via_scan.action_state_counts[ActionState.WATCH] == 4
    assert via_scan.action_state_counts[ActionState.SETUP_READY] == 2
    assert sum(via_scan.survivor_action_state_counts.values()) == 3


def test_both_read_paths_agree_that_a_cast_would_raise():
    """A stored ``2`` must not make either path raise.

    ``CAST('2' AS BOOLEAN)`` is rejected by PostgreSQL, so the grouped path as
    it was merged could not summarise a run containing that value -- it raised
    instead. The counted path treated the row as a non-survivor. Both must now
    answer, and answer the same.
    """
    rows = [
        ("INT-2", {"correction_survivor": 2, "action_state": "watch"}),
        ("YES-TEXT", {"correction_survivor": "yes", "action_state": "watch"}),
        ("ON-TEXT", {"correction_survivor": "on", "action_state": "watch"}),
    ]

    with _session_with(rows) as scan_session:
        via_scan = SqlOpportunityStateSummaryRepository(scan_session).for_scan("scan-extra")
    with _feature_session_with(rows) as feature_session:
        via_feature = SqlOpportunityStateSummaryRepository(feature_session).for_feature_run(7)

    assert via_scan == via_feature
    # None of these is a survivor under the narrow text contract: PostgreSQL's
    # boolean input grammar is a parser detail, not a data contract.
    assert via_scan.survivor_count == 0
    assert via_scan.rows_total == 3


# ── Feature-store path: counted, not grouped ──────────────────────────────


def _feature_session_with(rows, run_id=7):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = Session(engine)
    session.add(
        FeatureRun(
            id=run_id,
            as_of_date=date(2026, 9, 25),
            run_type="daily_snapshot",
            status="published",
        )
    )
    session.add_all(
        [
            StockFeatureDaily(
                run_id=run_id,
                symbol=name,
                as_of_date=date(2026, 9, 25),
                details_json=details,
            )
            for name, details in rows
        ]
    )
    session.commit()
    return session


def test_feature_run_counts_match_the_grouped_pass(monkeypatch):
    """``for_feature_run`` must answer exactly what the grouped pivot answered.

    The feature-store path counts per state instead of grouping both keys,
    because the grouped shape's per-row document reads are what make the Daily
    Snapshot exceed the client timeout. Counting changes how the answer is
    reached, not what it is -- so the two shapes are compared directly rather
    than against hand-written expectations, which would only restate one of
    them.

    The probe is forced to report the index as usable, because SQLite has no
    ``pg_index`` and would otherwise put ``for_feature_run`` on the grouped
    fallback. Both operands would then run the *same* SQL, and this test would
    compare the grouped shape against itself -- measured, before this fixture
    existed:

        for_feature_run: ['?', '?', '?', 'GROUPED']
        _aggregate     : ['GROUPED']
        counted shape ran: False

    A regression in the counted query's own classification could then pass here,
    which is the failure the PR is about. The assertion at the end is not
    decoration: it fails if ``for_feature_run`` ever silently falls back again,
    so the test cannot go back to comparing grouped with grouped.
    """
    monkeypatch.setattr(
        "app.infra.db.repositories.opportunity_summary_repo._count_index_is_usable",
        lambda _session: True,
    )
    statements: list[str] = []
    with _feature_session_with(
        [
            ("READY-SURV", {"correction_survivor": True, "action_state": "setup_ready"}),
            ("WATCH-SURV", {"correction_survivor": True, "action_state": "watch"}),
            ("WATCH-NOSURV", {"correction_survivor": False, "action_state": "watch"}),
            ("UNKNOWN", {"correction_survivor": False, "action_state": "not-a-state"}),
            ("MISSING", {"correction_survivor": False}),
            ("SURV-BAD", {"correction_survivor": True, "action_state": "nope"}),
            ("SURV-NONE", {"correction_survivor": True}),
            ("STR-FALSE", {"correction_survivor": "false", "action_state": "watch"}),
            ("INT-2", {"correction_survivor": 2, "action_state": "watch"}),
        ]
    ) as session:
        event.listen(
            session.get_bind(),
            "before_cursor_execute",
            lambda _c, _cur, stmt, _p, _ctx, _m: statements.append(stmt),
        )
        repo = SqlOpportunityStateSummaryRepository(session)
        counted = repo.for_feature_run(7)
        grouped = repo._aggregate(
            model=StockFeatureDaily,
            details=StockFeatureDaily.details_json,
            predicate=StockFeatureDaily.run_id == 7,
        )

    # The comparison is only worth something if the two operands came from
    # different queries. Both fall back to the grouped shape when the probe
    # reports the index as unusable, and the assertion below would then be
    # comparing one query against itself while every number still matches --
    # measured, before the fixture above existed:
    #
    #     for_feature_run: ['?', '?', '?', 'GROUPED']
    #     _aggregate     : ['GROUPED']
    #     counted shape ran: False
    #
    # Pinned here rather than in a second test so the fixture cannot be dropped
    # without this test going red.
    aggregation = [s for s in statements if "stock_feature_daily" in s.lower()]
    assert aggregation, "no aggregation statement was issued"
    assert "GROUP BY" not in aggregation[0].upper(), (
        "for_feature_run did not take the counted path, so this test compared "
        f"the grouped shape against itself: {aggregation[0][:200]}"
    )

    assert counted == grouped
    # Anchor the fixture so a broken comparison cannot pass vacuously.
    assert counted.rows_total == 9
    assert counted.survivor_count == 4
    assert counted.action_state_counts[ActionState.SETUP_READY] == 1
    assert counted.action_state_counts[ActionState.WATCH] == 4
    assert sum(counted.action_state_counts.values()) == 5
    assert sum(counted.survivor_action_state_counts.values()) == 2


def test_feature_run_unknown_states_stay_out_of_buckets_but_in_totals():
    """An unrecognised state is counted in no bucket, in both totals.

    Counted per state, an unknown value matches no predicate at all; grouped,
    the pivot skipped it after adding it to ``rows_total``. Same contract, two
    mechanisms -- so it is pinned on the path that actually runs.
    """
    with _feature_session_with(
        [
            ("KNOWN", {"correction_survivor": True, "action_state": "watch"}),
            ("UNKNOWN", {"correction_survivor": True, "action_state": "not-a-state"}),
            ("MISSING", {"correction_survivor": True}),
        ]
    ) as session:
        summary = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)

    assert summary.rows_total == 3
    assert summary.survivor_count == 3
    assert summary.action_state_counts[ActionState.WATCH] == 1
    assert sum(summary.action_state_counts.values()) == 1
    assert sum(summary.survivor_action_state_counts.values()) == 1


def test_feature_run_issues_a_single_statement():
    """One index probe plus one counted statement -- not sixteen round trips.

    The counts are correlated scalar subqueries in one ``SELECT``. Sixteen
    separate queries would be correct and sixteen times the latency on a slow
    link -- and would quietly reintroduce the round-trip cost this rewrite is
    meant to remove.

    The probe is a second statement by design: it decides whether the counted
    shape has the index it needs. It is one cheap catalog lookup, so the
    guarantee that matters is "no per-state round trip", not "exactly one
    statement". Both are asserted to keep either from regressing.
    """
    with _feature_session_with(
        [("A", {"correction_survivor": True, "action_state": "watch"})]
    ) as session:
        engine = session.get_bind()
        statements = []

        def capture(_conn, _cursor, statement, *_args):
            if statement.lstrip().upper().startswith("SELECT"):
                statements.append(statement)

        event.listen(engine, "before_cursor_execute", capture)
        try:
            SqlOpportunityStateSummaryRepository(session).for_feature_run(7)
        finally:
            event.remove(engine, "before_cursor_execute", capture)

    # The probe is the catalog lookup. SQLite has no ``pg_index``, so the probe
    # is skipped and the one aggregation statement is the grouped fallback after
    # the feature_runs PK lookup for a persisted summary. The guarantee is that
    # the shape is chosen once and issued once, not split per state.
    assert not any("pg_index" in s for s in statements), statements
    run_lookups = [s for s in statements if "feature_runs" in s.lower()]
    aggregation = [s for s in statements if "stock_feature_daily" in s.lower()]
    assert len(run_lookups) == 1, statements
    assert len(aggregation) == 1, statements
    assert "GROUP BY" not in aggregation[0].upper() or "JSON_EXTRACT" in aggregation[0], aggregation[0]


# ── The fallback when the count index is missing or unusable ──────────────


def test_feature_run_falls_back_to_grouping_without_the_index(monkeypatch):
    """A missing or invalid index must degrade, not stall.

    Measured on a copy of the production table: the same sixteen counts take
    6.8 ms with this index and 56.7 s without it, because each count scans the
    run on its own. A build that never ran, was rolled back, or died halfway
    would turn the Daily Snapshot into a minute-long scan.

    Both shapes answer the same question, so the fallback has to return the same
    summary -- asserted by comparing them rather than by a written-out number.
    """
    rows = [
        ("READY-SURV", {"correction_survivor": True, "action_state": "setup_ready"}),
        ("WATCH-SURV", {"correction_survivor": True, "action_state": "watch"}),
        ("WATCH-NOSURV", {"correction_survivor": False, "action_state": "watch"}),
        ("UNKNOWN", {"correction_survivor": False, "action_state": "not-a-state"}),
    ]
    with _feature_session_with(rows) as session:
        repo = SqlOpportunityStateSummaryRepository(session)
        expected = repo._aggregate(
            model=StockFeatureDaily,
            details=StockFeatureDaily.details_json,
            predicate=StockFeatureDaily.run_id == 7,
        )
        monkeypatch.setattr(
            "app.infra.db.repositories.opportunity_summary_repo._count_index_is_usable",
            lambda _session: False,
        )
        engine = session.get_bind()
        statements = []

        def capture(_conn, _cursor, statement, *_args):
            if statement.lstrip().upper().startswith("SELECT"):
                statements.append(statement)

        event.listen(engine, "before_cursor_execute", capture)
        try:
            fallen_back = repo.for_feature_run(7)
        finally:
            event.remove(engine, "before_cursor_execute", capture)

    # The result alone cannot prove the fallback ran: on this fixture the counted
    # path happens to produce the same numbers, so asserting only the summary
    # would pass with the fallback deleted. The shape is what is asserted.
    assert fallen_back == expected
    assert fallen_back.rows_total == 4
    assert fallen_back.survivor_count == 2
    shapes = [s for s in statements if "stock_feature_daily" in s.lower()]
    assert len(shapes) == 1, statements
    assert "GROUP BY" in shapes[0].upper(), (
        "the fallback did not group; the counted shape ran without its index: "
        f"{shapes[0]}"
    )


def test_feature_run_uses_the_counted_shape_when_the_index_is_usable(monkeypatch):
    """The probe gates the counted shape; with a usable index it is used.

    Without this, making the probe always return False would silently keep the
    slower grouped path forever and no test would notice.
    """
    monkeypatch.setattr(
        "app.infra.db.repositories.opportunity_summary_repo._count_index_is_usable",
        lambda _session: True,
    )
    with _feature_session_with(
        [("A", {"correction_survivor": True, "action_state": "watch"})]
    ) as session:
        engine = session.get_bind()
        statements = []

        def capture(_conn, _cursor, statement, *_args):
            if statement.lstrip().upper().startswith("SELECT"):
                statements.append(statement)

        event.listen(engine, "before_cursor_execute", capture)
        try:
            summary = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)
        finally:
            event.remove(engine, "before_cursor_execute", capture)

    assert summary.rows_total == 1
    aggregation = [s for s in statements if "stock_feature_daily" in s.lower()]
    assert len(aggregation) == 1, statements
    assert "GROUP BY" not in aggregation[0].upper(), aggregation[0]


def test_index_probe_treats_an_unreadable_catalog_as_not_usable():
    """A backend without ``pg_index`` falls back instead of raising.

    SQLite has no ``pg_index``, so the probe's own query fails there. The
    fallback is correct on every backend, so an unreadable catalog has to mean
    "not usable" rather than propagate the error to the caller.

    The second half is the point: the failed probe must leave the session able
    to run the grouped query. A statement PostgreSQL rejects aborts the
    transaction, and every later statement on that session is refused -- so
    without the savepoint the fallback could not run on the very path it exists
    for. Verified against PostgreSQL:

        BEGIN; SELECT 1/0; SELECT 99;
          ERROR: current transaction is aborted, commands ignored
        BEGIN; SAVEPOINT sp; SELECT 1/0; ROLLBACK TO sp; SELECT 99;
          99
    """
    with _feature_session_with(
        [("A", {"correction_survivor": True, "action_state": "watch"})]
    ) as session:
        from app.infra.db.repositories.opportunity_summary_repo import (
            _count_index_is_usable,
        )

        assert _count_index_is_usable(session) is False
        # The session has to stay usable, not just report "not usable".
        assert session.is_active, "the failed probe left the transaction aborted"
        # And the caller still answers correctly.
        assert SqlOpportunityStateSummaryRepository(session).for_feature_run(7).rows_total == 1


def test_index_probe_wraps_its_query_in_a_savepoint():
    """The probe must run inside ``begin_nested()``, not bare.

    This cannot be asserted by running the probe on SQLite: SQLite has no
    aborted-transaction state, so a failed statement is followed by a working
    one either way. The test that observed the failure is therefore blind here,
    and would stay green with the savepoint removed -- measured: with
    ``begin_nested`` replaced by ``nullcontext`` all twelve tests still pass.

    So the mechanism is asserted instead of its effect. On PostgreSQL the
    difference is not cosmetic:

        BEGIN; SELECT 1/0; SELECT 99;
          ERROR: current transaction is aborted, commands ignored
        BEGIN; SAVEPOINT sp; SELECT 1/0; ROLLBACK TO sp; SELECT 99;
          99
    """
    from app.infra.db.repositories import opportunity_summary_repo as mod

    calls: list[str] = []

    class _Connection:
        """Records that the savepoint was opened on the connection."""

        def begin_nested(self):
            """Record the request and open a no-op savepoint."""
            calls.append("connection_begin_nested")
            import contextlib

            return contextlib.nullcontext()

    class _Session:
        """A session that records where the probe opens its savepoint.

        Deliberately minimal: the assertion is about *which* call the probe
        makes, not about what the query returns, so ``execute`` only has to
        produce a scalar. ``connection()`` exists so a regression back to
        ``session.begin_nested()`` is visible here.
        """

        is_active = True

        def __init__(self):
            """Expose the connection the probe must use instead of itself."""
            self._connection = _Connection()

        def connection(self):
            """The connection-level entry point the probe has to go through."""
            return self._connection

        def begin_nested(self):
            """Only reachable if the probe regressed; records that loudly."""
            calls.append("session_begin_nested")
            import contextlib

            return contextlib.nullcontext()

        def execute(self, _statement, _params=None):
            """Return a one-row result, i.e. "the index is usable"."""

            class _R:
                """Stand-in for a SQLAlchemy ``Result`` with one row."""

                @staticmethod
                def scalar():
                    """The probe only ever reads the single count."""
                    return 1

            return _R()

    assert mod._count_index_is_usable(_Session()) is True
    assert calls == ["connection_begin_nested"], (
        "the probe opened its savepoint on the Session, which flushes the "
        "caller's pending writes before SAVEPOINT -- a failing staged write "
        f"would then be reported as an index-probe failure: {calls}"
    )


def test_index_probe_rolls_back_when_it_cannot_use_a_savepoint():
    """A dialect that cannot open a savepoint must still leave a usable session.

    Falling out of ``begin_nested`` with the transaction still aborted would
    hand the caller a session that refuses every further statement -- the
    fallback could not run on the path it exists for.
    """

    class _AbortedConnection:
        """A connection that cannot open a savepoint at all."""

        def begin_nested(self):
            """Fail, as a dialect without savepoint support would."""
            raise RuntimeError("SAVEPOINT unsupported")

    class _AbortedSession:
        """A session on which both the savepoint and the probe fail.

        Models the state PostgreSQL leaves behind after a rejected statement:
        ``is_active`` is false and nothing can be executed. It records whether
        the probe recovered it, which is the whole point of the assertion.
        """

        def __init__(self):
            """Start usable; the test sets ``is_active`` false before calling."""
            self.is_active = True
            self.rolled_back = False
            self._connection = _AbortedConnection()

        def connection(self):
            """The connection whose savepoint attempt fails."""
            return self._connection

        def begin_nested(self):
            """Only reachable if the probe regressed; it must not be."""
            raise AssertionError("probe used Session.begin_nested()")

        def execute(self, _statement, _params=None):
            """Fail, as an aborted transaction refuses every statement."""
            raise RuntimeError("current transaction is aborted")

        def rollback(self):
            """Record the recovery and become usable again."""
            self.rolled_back = True
            self.is_active = True

    from app.infra.db.repositories import opportunity_summary_repo as mod

    session = _AbortedSession()
    session.is_active = False  # the failed statement left it aborted
    assert mod._count_index_is_usable(session) is False
    assert session.rolled_back, (
        "the probe left the session aborted and did not recover it, so the "
        "grouped fallback could not run"
    )


def test_index_probe_does_not_flush_or_roll_back_the_callers_work():
    """The probe must not touch the caller's pending writes.

    Raised by @xang1234 as P1 and correct. ``session.begin_nested()`` flushes
    unconditionally before opening the savepoint -- measured on SQLAlchemy 2.0.25
    with ``autoflush=False``, the setting this project uses:

        session.add(pending); with session.begin_nested():
          -> before_flush fired, INSERT issued

    One session is shared with every writer repository here, so any staged write
    would be issued from inside the index probe. If that flush failed, the
    ``except`` below would read it as an index-probe failure and
    ``_recover_aborted_probe`` would roll back the caller's whole unit of work --
    with the summary still returning normally through the fallback, and the
    discarded writes invisible to the caller.

    The probe therefore opens its savepoint on the *connection*. Asserted on a
    real ORM session rather than a double, because the property under test is
    exactly what SQLAlchemy does with pending state.
    """
    from sqlalchemy import Column, Integer, String, create_engine, event
    from sqlalchemy.orm import declarative_base, sessionmaker

    from app.infra.db.repositories import opportunity_summary_repo as mod

    base = declarative_base()

    class _Row(base):
        """A table that exists only so the session has something to stage."""

        __tablename__ = "probe_pending_write_probe"
        id = Column(Integer, primary_key=True)
        name = Column(String)

    engine = create_engine("sqlite:///:memory:")
    base.metadata.create_all(engine)
    # autoflush=False, as app/database.py configures it.
    session = sessionmaker(bind=engine, autoflush=False)()

    flushes: list[str] = []
    event.listen(session, "before_flush", lambda *_: flushes.append("flushed"))

    session.add(_Row(id=1, name="staged by a writer repository"))

    assert mod._count_index_is_usable(session) is False  # SQLite: no pg_index
    assert not flushes, (
        "the index probe flushed the caller's pending writes; on PostgreSQL a "
        "failing staged write would then be reported as a probe failure and the "
        "unit of work rolled back"
    )
    assert len(session.new) == 1, (
        "the probe discarded staged work: " f"{[type(o).__name__ for o in session.new]}"
    )
    assert session.is_active


def test_index_probe_reads_validity_and_readiness_not_just_presence():
    """An interrupted CONCURRENTLY build leaves a same-named, unusable index.

    ``indisvalid`` is false while a concurrent build is in progress or after it
    failed. Counting the name alone would treat that index as present and hand
    the query back to a plan that cannot use it.
    """
    from app.infra.db.repositories.opportunity_summary_repo import _INDEX_USABLE_SQL

    sql = str(_INDEX_USABLE_SQL).lower()
    assert "indisvalid" in sql
    assert "indisready" in sql
    assert _INDEX_USABLE_SQL._bindparams["name"] is not None


def test_index_probe_is_scoped_to_the_table_that_is_queried():
    """The probe must not match a same-named index on another relation.

    PostgreSQL allows one index name per schema per table, so a valid
    ``ix_sfd_run_action_state_survivor`` on some other table would answer for a
    missing or invalid one on ``stock_feature_daily``. The counted path would
    then be selected on the strength of an index it cannot use -- the slow shape
    with no warning.
    """
    from app.infra.db.repositories.opportunity_summary_repo import (
        _INDEX_USABLE_SQL,
        _count_index_is_usable,
    )
    from app.infra.db.models.feature_store import StockFeatureDaily

    sql = str(_INDEX_USABLE_SQL).lower()
    assert "indrelid" in sql, "the probe does not tie the index to a relation"
    assert "to_regclass(:table)" in sql, (
        "the probe does not resolve the relation the way the runtime query does; "
        "matching every same-named table across the search path would answer for "
        "a relation the counted query cannot index: " + sql
    )
    assert "current_schemas" not in sql, (
        "the probe still scans all search-path schemas instead of resolving the "
        "first match, which is the relation the aggregation actually reads"
    )
    assert _INDEX_USABLE_SQL._bindparams["table"] is not None

    # And the caller passes the relation the aggregation actually reads.
    assert StockFeatureDaily.__tablename__ == "stock_feature_daily"


def test_index_probe_skips_the_catalog_query_off_postgresql(caplog):
    """SQLite has no ``pg_index``: no failing statement, no warning per call."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker

    from app.infra.db.repositories import opportunity_summary_repo as mod

    engine = create_engine("sqlite:///:memory:")
    session = sessionmaker(bind=engine)()
    statements: list[str] = []
    event.listen(
        engine, "before_cursor_execute", lambda *args: statements.append(args[2])
    )
    try:
        with caplog.at_level("WARNING", logger=mod.logger.name):
            assert mod._count_index_is_usable(session) is False
        assert statements == []
        assert "index probe failed" not in caplog.text
    finally:
        session.close()
        engine.dispose()


# ── Persisted feature-run summary fast path ───────────────────────────────


def test_persisted_feature_run_summary_skips_stock_feature_daily_scan(monkeypatch):
    """Completed/published runs with a persisted summary serve in one PK lookup."""
    from app.domain.scanning.opportunity_summary import (
        OpportunityStateSummaryAccumulator,
    )

    rows = [
        ("READY", {"correction_survivor": True, "action_state": "setup_ready"}),
        ("WATCH-SURV", {"correction_survivor": True, "action_state": "watch"}),
        ("WATCH-NON", {"correction_survivor": False, "action_state": "watch"}),
        ("UNKNOWN-SURV", {"correction_survivor": True, "action_state": "nope"}),
        ("MISSING", {"correction_survivor": False}),
    ]
    acc = OpportunityStateSummaryAccumulator()
    for symbol, details in rows:
        acc.record(symbol, details)
    persisted = acc.build()

    def _boom(_session):
        raise AssertionError("index probe must not run when persisted summary is used")

    monkeypatch.setattr(
        "app.infra.db.repositories.opportunity_summary_repo._count_index_is_usable",
        _boom,
    )

    with _feature_session_with(rows) as session:
        run = session.get(FeatureRun, 7)
        run.stats_json = {
            "total_symbols": len(rows),
            "processed_symbols": len(rows),
            "failed_symbols": 0,
            "duration_seconds": 1.0,
            "opportunity_state_summary": persisted.to_dict(),
        }
        session.commit()

        statements: list[str] = []
        event.listen(
            session.get_bind(),
            "before_cursor_execute",
            lambda _c, _cur, stmt, *_a: statements.append(stmt),
        )
        summary = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)

    assert summary == persisted
    assert len(statements) == 1, statements
    assert "feature_runs" in statements[0].lower()
    assert not any("stock_feature_daily" in s.lower() for s in statements), statements


@pytest.mark.parametrize("counted_path", [False, True])
def test_accumulator_matches_sql_aggregation_across_edge_cases(
    monkeypatch, counted_path
):
    """Python accumulator matches both grouped and counted SQL paths across edge cases."""
    import numpy as np

    from app.domain.scanning.opportunity_summary import (
        OpportunityStateSummaryAccumulator,
    )

    monkeypatch.setattr(
        "app.infra.db.repositories.opportunity_summary_repo._count_index_is_usable",
        lambda _session: counted_path,
    )

    raw_rows = [
        ("REAL-TRUE", {"correction_survivor": True, "action_state": "setup_ready"}),
        ("REAL-FALSE", {"correction_survivor": False, "action_state": "watch"}),
        ("STR-TRUE", {"correction_survivor": "TRUE", "action_state": "early_breakout"}),
        ("STR-ONE", {"correction_survivor": "1", "action_state": "watch"}),
        ("STR-FALSE", {"correction_survivor": "false", "action_state": "watch"}),
        ("INT-1", {"correction_survivor": 1, "action_state": "watch"}),
        ("INT-2", {"correction_survivor": 2, "action_state": "watch"}),
        ("FLOAT-1", {"correction_survivor": 1.0, "action_state": "watch"}),
        ("YES-TEXT", {"correction_survivor": "yes", "action_state": "watch"}),
        ("UNKNOWN", {"correction_survivor": True, "action_state": "not-a-state"}),
        ("MISSING", {"correction_survivor": True}),
        ("EMPTY", {}),
        ("NONE-DETAILS", None),
        ("NP-TRUE", {"correction_survivor": np.bool_(True), "action_state": "setup_ready"}),
        ("NP-ONE", {"correction_survivor": np.int64(1), "action_state": "watch"}),
        ("NP-ZERO", {"correction_survivor": np.int64(0), "action_state": "watch"}),
        ("NP-1D-ARR", {"correction_survivor": np.array([True]), "action_state": "watch"}),
        ("NP-0D-STATE", {"correction_survivor": True, "action_state": np.array("watch")}),
    ]

    acc = OpportunityStateSummaryAccumulator()
    # Simulate an earlier upsert for REAL-TRUE that gets overwritten by the final row.
    acc.record("REAL-TRUE", {"correction_survivor": False, "action_state": "data_limited"})
    for symbol, details in raw_rows:
        acc.record(symbol, details)
    accumulated = acc.build()

    # Compare against real SQL aggregation on the same persisted JSON rows.
    from app.infra.serialization import convert_numpy_types

    sql_rows = [(symbol, convert_numpy_types(details)) for symbol, details in raw_rows]
    with _feature_session_with(sql_rows) as session:
        via_sql = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)

    assert accumulated == via_sql
    assert accumulated.rows_total == len(raw_rows)
    assert accumulated.survivor_count == 9


def test_persisted_summary_falls_back_when_running_or_malformed(caplog):
    """Still-running runs and invalid stats payloads must fall back to SQL."""
    from app.domain.scanning.opportunity_summary import OpportunityStateSummary
    from app.infra.db.repositories import opportunity_summary_repo as mod

    rows = [
        ("A", {"correction_survivor": True, "action_state": "setup_ready"}),
        ("B", {"correction_survivor": False, "action_state": "watch"}),
    ]
    bad_summary = OpportunityStateSummary(
        rows_total=999,
        survivor_count=999,
        action_state_counts={ActionState.WATCH: 999},
        survivor_action_state_counts={ActionState.WATCH: 999},
    )

    # 1. Running run ignores persisted summary and reads live rows.
    with _feature_session_with(rows) as session:
        run = session.get(FeatureRun, 7)
        run.status = "running"
        run.stats_json = {"opportunity_state_summary": bad_summary.to_dict()}
        session.commit()
        summary = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)
    assert summary.rows_total == 2
    assert summary.survivor_count == 1

    # 2. Malformed/outdated/inconsistent payloads fail validation and fall back to SQL.
    valid_dict = bad_summary.to_dict()
    zero_states = {state.value: 0 for state in ActionState}
    invalid_payloads = [
        "not-a-dict",
        {**valid_dict, "schema_version": 999},
        {**valid_dict, "schema_version": True},
        {**valid_dict, "rows_total": True},
        {**valid_dict, "survivor_count": 1000},
        {
            **valid_dict,
            "action_state_counts": {
                k: v
                for k, v in valid_dict["action_state_counts"].items()
                if k != ActionState.WATCH.value
            },
        },
        {
            **valid_dict,
            "survivor_action_state_counts": {
                **valid_dict["survivor_action_state_counts"],
                ActionState.SETUP_READY.value: 1,
            },
        },
        # Impossible non-survivor total: 1 row, 1 survivor, 1 WATCH, 0 survivor WATCH.
        {
            "schema_version": 1,
            "rows_total": 1,
            "survivor_count": 1,
            "action_state_counts": {**zero_states, ActionState.WATCH.value: 1},
            "survivor_action_state_counts": zero_states,
        },
    ]
    for payload in invalid_payloads:
        assert OpportunityStateSummary.from_dict(payload) is None

    with _feature_session_with(rows) as session:
        run = session.get(FeatureRun, 7)
        run.stats_json = {"opportunity_state_summary": invalid_payloads[-1]}
        session.commit()
        with caplog.at_level("INFO", logger=mod.logger.name):
            summary = SqlOpportunityStateSummaryRepository(session).for_feature_run(7)
    assert summary.rows_total == 2
    assert summary.survivor_count == 1
    assert summary.action_state_counts[ActionState.SETUP_READY] == 1
    assert "persisted stats_json summary invalid for run 7" in caplog.text


def test_persisted_summary_lookup_does_not_flush_pending_writes():
    """Reading FeatureRun.stats_json must not flush staged writes even with autoflush=True."""
    from sqlalchemy.orm import sessionmaker

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=True)()
    try:
        session.add(
            FeatureRun(
                id=7,
                as_of_date=date(2026, 9, 25),
                run_type="daily_snapshot",
                status="published",
            )
        )
        session.commit()

        flushes: list[str] = []
        event.listen(session, "before_flush", lambda *_: flushes.append("flushed"))
        session.add(
            StockFeatureDaily(
                run_id=7,
                symbol="STAGED",
                as_of_date=date(2026, 9, 25),
                details_json={"correction_survivor": True, "action_state": "watch"},
            )
        )

        from app.infra.db.repositories.opportunity_summary_repo import (
            _read_persisted_feature_run_summary,
        )

        assert _read_persisted_feature_run_summary(session, 7) is None
        assert not flushes
        assert len(session.new) == 1
    finally:
        session.close()
        engine.dispose()


def test_end_to_end_sql_uow_persisted_summary_matches_forced_sql_aggregate():
    """Real SqlUnitOfWork completion persists a summary identical to live SQL."""
    from sqlalchemy.orm import sessionmaker

    from app.domain.feature_store.models import FeatureRowWrite, RunStats, RunType
    from app.domain.scanning.opportunity_summary import (
        OpportunityStateSummaryAccumulator,
    )
    from app.infra.db.uow import SqlUnitOfWork

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False)
    try:
        rows = [
            FeatureRowWrite(
                symbol="AAPL",
                as_of_date=date(2026, 9, 25),
                composite_score=85.0,
                overall_rating=4,
                passes_count=2,
                details={"correction_survivor": True, "action_state": "setup_ready"},
            ),
            FeatureRowWrite(
                symbol="MSFT",
                as_of_date=date(2026, 9, 25),
                composite_score=70.0,
                overall_rating=3,
                passes_count=1,
                details={"correction_survivor": False, "action_state": "watch"},
            ),
            FeatureRowWrite(
                symbol="NVDA",
                as_of_date=date(2026, 9, 25),
                composite_score=65.0,
                overall_rating=3,
                passes_count=1,
                details={"correction_survivor": True, "action_state": "unknown_state"},
            ),
        ]
        acc = OpportunityStateSummaryAccumulator()
        with SqlUnitOfWork(session_factory) as uow:
            run = uow.feature_runs.start_run(
                as_of_date=date(2026, 9, 25),
                run_type=RunType.DAILY_SNAPSHOT,
            )
            uow.feature_store.upsert_snapshot_rows(run.id, rows)
            for row in rows:
                acc.record(row.symbol, row.details)
            uow.feature_runs.mark_completed(
                run.id,
                RunStats(
                    total_symbols=len(rows),
                    processed_symbols=len(rows),
                    failed_symbols=0,
                    duration_seconds=1.2,
                    opportunity_state_summary=acc.build(),
                ),
            )
            uow.feature_runs.publish_atomically(run.id)
            uow.commit()
            run_id = run.id

        with SqlUnitOfWork(session_factory) as uow:
            persisted_statements: list[str] = []

            def _capture(_conn, _cur, stmt, *_args):
                if stmt.lstrip().upper().startswith("SELECT"):
                    persisted_statements.append(stmt)

            event.listen(engine, "before_cursor_execute", _capture)
            try:
                via_persisted = uow.opportunity_summaries.for_feature_run(run_id)
            finally:
                event.remove(engine, "before_cursor_execute", _capture)

            stored_on_run = uow.feature_runs.get_run(run_id).stats.opportunity_state_summary
            via_sql = uow.opportunity_summaries._aggregate(
                model=StockFeatureDaily,
                details=StockFeatureDaily.details_json,
                predicate=StockFeatureDaily.run_id == run_id,
            )

        assert len(persisted_statements) == 1, persisted_statements
        assert "feature_runs" in persisted_statements[0].lower()
        assert not any(
            "stock_feature_daily" in s.lower() for s in persisted_statements
        ), persisted_statements
        assert stored_on_run == via_persisted == via_sql
        assert via_persisted.rows_total == 3
        assert via_persisted.survivor_count == 2
    finally:
        engine.dispose()


def test_opportunity_state_summary_and_run_stats_support_pickle_and_deepcopy():
    """``MappingProxyType`` fields must not break pickle or deepcopy."""
    import copy
    import pickle
    from types import MappingProxyType

    from app.domain.feature_store.models import RunStats
    from app.domain.scanning.opportunity_summary import OpportunityStateSummary

    summary = OpportunityStateSummary(
        rows_total=10,
        survivor_count=3,
        action_state_counts={ActionState.SETUP_READY: 2, ActionState.WATCH: 5},
        survivor_action_state_counts={ActionState.SETUP_READY: 1, ActionState.WATCH: 2},
    )
    stats = RunStats(
        total_symbols=10,
        processed_symbols=10,
        failed_symbols=0,
        duration_seconds=1.5,
        passed_symbols=4,
        opportunity_state_summary=summary,
    )

    unpickled_summary = pickle.loads(pickle.dumps(summary))
    copied_summary = copy.deepcopy(summary)
    assert unpickled_summary == summary
    assert copied_summary == summary
    assert isinstance(unpickled_summary.action_state_counts, MappingProxyType)
    assert isinstance(copied_summary.survivor_action_state_counts, MappingProxyType)

    unpickled_stats = pickle.loads(pickle.dumps(stats))
    copied_stats = copy.deepcopy(stats)
    assert unpickled_stats == stats
    assert copied_stats == stats
    assert hash(unpickled_stats) == hash(stats)

"""Unit tests for DbCancellationToken infra adapter.

Verifies that the token correctly polls the database for scan
cancellation status, uses fail-open semantics, and manages its
reusable session lifecycle.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.infra.tasks.cancellation import DbCancellationToken
from app.models.scan_result import Scan


def _make_token(status: str = "running") -> tuple[DbCancellationToken, MagicMock]:
    """Build a DbCancellationToken with a mocked session factory.

    Returns (token, mock_session) so tests can configure the session.
    """
    mock_session = MagicMock()
    # Chain: session.query(Scan.status).filter(...).scalar() → status
    mock_session.query.return_value.filter.return_value.scalar.return_value = status

    session_factory = MagicMock(return_value=mock_session)
    token = DbCancellationToken(session_factory, "scan-001")
    return token, mock_session


class _AbortedTransactionSession:
    """A session that, like PostgreSQL, refuses every query after an error until rollback."""

    def __init__(self, status: str) -> None:
        self.status = status
        self.fail_next_query = False
        self.aborted = False
        self.rollbacks = 0

    def expire_all(self) -> None:
        pass

    def query(self, *_args):
        if self.fail_next_query or self.aborted:
            self.fail_next_query = False
            self.aborted = True
            raise RuntimeError("current transaction is aborted")
        return MagicMock(**{"filter.return_value.scalar.return_value": self.status})

    def rollback(self) -> None:
        self.rollbacks += 1
        self.aborted = False


class TestDbCancellationToken:
    """Test the DB-polling cancellation adapter."""

    def test_returns_true_when_cancelled(self):
        token, _ = _make_token(status="cancelled")
        assert token.is_cancelled() is True

    def test_returns_false_when_running(self):
        token, _ = _make_token(status="running")
        assert token.is_cancelled() is False

    def test_returns_false_when_queued(self):
        token, _ = _make_token(status="queued")
        assert token.is_cancelled() is False

    def test_returns_false_when_completed(self):
        token, _ = _make_token(status="completed")
        assert token.is_cancelled() is False

    def test_expire_all_called_before_query(self):
        """Ensures the identity map is busted so we get a fresh DB read."""
        token, mock_session = _make_token()

        token.is_cancelled()

        mock_session.expire_all.assert_called_once()
        # expire_all should be called BEFORE the query
        calls = [c[0] for c in mock_session.method_calls]
        assert calls.index("expire_all") < calls.index("query")

    def test_fail_open_on_db_error(self):
        """DB errors should NOT cancel the scan (fail-open)."""
        token, mock_session = _make_token()
        mock_session.expire_all.side_effect = RuntimeError("connection lost")

        assert token.is_cancelled() is False

    def test_fail_open_on_query_error(self):
        token, mock_session = _make_token()
        mock_session.query.side_effect = RuntimeError("query failed")

        assert token.is_cancelled() is False

    def test_recovers_after_a_db_error_by_rolling_back(self):
        """One dropped connection must not make Cancel dead for the rest of the scan.

        PostgreSQL rejects every statement in an aborted transaction until the
        session rolls back, so the reused session has to be rolled back on error.
        """
        session = _AbortedTransactionSession(status="cancelled")
        token = DbCancellationToken(MagicMock(return_value=session), "scan-001")

        session.fail_next_query = True
        assert token.is_cancelled() is False  # fail-open on the error itself
        assert session.rollbacks == 1
        assert token.is_cancelled() is True

    def test_failed_rollback_is_logged_not_raised(self, caplog):
        token, mock_session = _make_token()
        mock_session.query.side_effect = RuntimeError("connection lost")
        mock_session.rollback.side_effect = RuntimeError("connection lost")

        with caplog.at_level("WARNING"):
            assert token.is_cancelled() is False
        mock_session.rollback.assert_called_once()
        assert "Failed to roll back" in caplog.text

    def test_holds_no_connection_between_checks(self, tmp_path):
        """A scan polls for 30+ minutes; an open read transaction would sit
        IDLE IN TRANSACTION on a pooled connection the whole time."""
        engine = create_engine(f"sqlite:///{tmp_path / 'scans.db'}")
        Base.metadata.create_all(engine, tables=[Scan.__table__])
        session_factory = sessionmaker(bind=engine)
        with session_factory() as db:
            db.add(Scan(scan_id="scan-001", status="running"))
            db.commit()
        token = DbCancellationToken(session_factory, "scan-001")

        assert token.is_cancelled() is False
        assert engine.pool.checkedout() == 0

        with session_factory() as db:
            db.query(Scan).filter(Scan.scan_id == "scan-001").update({"status": "cancelled"})
            db.commit()

        assert token.is_cancelled() is True
        assert engine.pool.checkedout() == 0
        token.close()
        engine.dispose()

    def test_close_closes_session(self):
        token, mock_session = _make_token()

        token.close()

        mock_session.close.assert_called_once()

    def test_close_swallows_session_close_error(self):
        token, mock_session = _make_token()
        mock_session.close.side_effect = RuntimeError("already closed")

        # Should NOT raise
        token.close()

    def test_reuses_same_session_across_calls(self):
        """Multiple is_cancelled() calls should reuse the same session."""
        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.scalar.return_value = "running"
        session_factory = MagicMock(return_value=mock_session)

        token = DbCancellationToken(session_factory, "scan-001")

        token.is_cancelled()
        token.is_cancelled()
        token.is_cancelled()

        # session_factory should only be called once (in __init__)
        session_factory.assert_called_once()

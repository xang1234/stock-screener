"""DB-polling implementation of the CancellationToken port.

Checks the scan's status column to detect user-initiated cancellation.
Reuses one session for the whole scan and ends its read transaction after
every check, so the connection goes back to the pool between polls instead
of sitting IDLE IN TRANSACTION for the length of the scan, and each poll
reads a fresh snapshot.

Fail-open: returns ``False`` on DB errors so the scan continues
rather than being silently killed by an infrastructure glitch.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import sessionmaker

from app.domain.scanning.ports import CancellationToken
from app.models.scan_result import Scan

logger = logging.getLogger(__name__)


class DbCancellationToken(CancellationToken):
    """Poll the database for scan cancellation."""

    def __init__(self, session_factory: sessionmaker, scan_id: str) -> None:
        self._session = session_factory()
        self._scan_id = scan_id

    def is_cancelled(self) -> bool:
        try:
            status = (
                self._session.query(Scan.status)
                .filter(Scan.scan_id == self._scan_id)
                .scalar()
            )
            return status == "cancelled"
        except Exception:
            logger.warning(
                "Failed to check cancellation for scan %s",
                self._scan_id,
                exc_info=True,
            )
            return False  # fail-open: don't cancel on error
        finally:
            # Also clears an aborted transaction, which would otherwise reject
            # every later check.
            try:
                self._session.rollback()
            except Exception:
                logger.warning(
                    "Failed to roll back cancellation session for scan %s",
                    self._scan_id,
                    exc_info=True,
                )

    def close(self) -> None:
        """Close the reusable session. Call in a finally block."""
        try:
            self._session.close()
        except Exception:
            logger.debug("Error closing cancellation session", exc_info=True)

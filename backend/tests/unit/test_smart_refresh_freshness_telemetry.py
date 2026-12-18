"""A price refresh must feed the freshness gauge with what it actually wrote.

``freshness_lag`` used to be emitted only by ``weekly_full_refresh``, so the
gauge measured the age of the last weekly run rather than the age of the
newest data: a market that refreshed daily but not weekly kept a critical
``freshness_lag`` alert open for the rest of the week.

Both write paths now report where they write — the bundle import at commit,
the live writes before finalization — so a later failure cannot drop the
evidence of data that is already stored.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.services.price_refresh_accounting import (
    PriceRefreshAccounting,
    PriceRefreshCounts,
    PriceRefreshCoverageAccounting,
)
from app.services.price_refresh_planning import PriceRefreshSource
from app.tasks.cache_tasks import _record_committed_bundle_import, _record_live_writes_freshness


def _telemetry_patch():
    return patch("app.services.telemetry.get_telemetry")


# ---------------------------------------------------------------------------
# Live writes
# ---------------------------------------------------------------------------
def test_live_writes_are_recorded():
    telemetry = MagicMock()
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value = telemetry
        _record_live_writes_freshness("US", 42)

    telemetry.record_freshness.assert_called_once_with(
        "US", source="smart_refresh", symbols_refreshed=42
    )


def test_unscoped_market_passes_through():
    telemetry = MagicMock()
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value = telemetry
        _record_live_writes_freshness(None, 5)

    telemetry.record_freshness.assert_called_once_with(
        None, source="smart_refresh", symbols_refreshed=5
    )


@pytest.mark.parametrize("symbols", [0, -1])
def test_no_writes_are_not_recorded(symbols):
    with _telemetry_patch() as get_telemetry:
        _record_live_writes_freshness("US", symbols)

    get_telemetry.return_value.record_freshness.assert_not_called()


def test_telemetry_failure_never_escapes():
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value.record_freshness.side_effect = RuntimeError("redis down")
        # Must not raise: a telemetry outage cannot fail a price refresh.
        _record_live_writes_freshness("US", 1)


# ---------------------------------------------------------------------------
# Coverage is not a write count
# ---------------------------------------------------------------------------
class TestWritesThisRun:
    """``counts.refreshed`` counts coverage; the gauge needs the writes."""

    @staticmethod
    def _accounting(*, refreshed, already_fresh=None, live_top_up=None):
        coverage = None
        if already_fresh is not None:
            coverage = PriceRefreshCoverageAccounting(
                counts=PriceRefreshCounts(
                    refreshed=already_fresh, failed=0, total=already_fresh
                ),
                already_fresh=already_fresh,
            )
        live_top_up_counts = None
        if live_top_up is not None:
            live_top_up_counts = PriceRefreshCounts(
                refreshed=live_top_up, failed=0, total=live_top_up
            )
        return PriceRefreshAccounting(
            status="completed",
            source=PriceRefreshSource.LIVE,
            counts=PriceRefreshCounts(refreshed=refreshed, failed=0, total=refreshed),
            message="Price refresh completed",
            coverage=coverage,
            live_top_up_counts=live_top_up_counts,
        )

    def test_plain_live_refresh_counts_every_refreshed_symbol(self):
        assert self._accounting(refreshed=7).writes_this_run == 7

    def test_seeded_refresh_counts_only_the_live_top_up(self):
        accounting = self._accounting(refreshed=9, already_fresh=5, live_top_up=4)
        assert accounting.writes_this_run == 4

    def test_refresh_that_only_recounted_fresh_symbols_wrote_nothing(self):
        accounting = self._accounting(refreshed=5, already_fresh=5, live_top_up=0)
        assert accounting.writes_this_run == 0


# ---------------------------------------------------------------------------
# Committed bundle import
# ---------------------------------------------------------------------------
class TestCommittedBundleImport:
    """A committed import is a write and is recorded where it commits.

    Coverage classification runs after the import transaction, so a failure
    there loses the import from the task result, and a rerun of the same
    revision reports ``up_to_date``.
    """

    def test_committed_import_records_the_imported_symbols(self):
        telemetry = MagicMock()
        with _telemetry_patch() as get_telemetry:
            get_telemetry.return_value = telemetry
            _record_committed_bundle_import(
                {
                    "status": "success",
                    "imported_symbols": 1200,
                    "imported_rows": 300000,
                    "symbol_count": 1200,
                },
                market="US",
            )

        telemetry.record_freshness.assert_called_once_with(
            "US", source="github_bundle", symbols_refreshed=1200
        )

    def test_manifest_symbol_count_is_the_fallback(self):
        telemetry = MagicMock()
        with _telemetry_patch() as get_telemetry:
            get_telemetry.return_value = telemetry
            _record_committed_bundle_import(
                {"status": "success", "symbol_count": 88}, market="DE"
            )

        telemetry.record_freshness.assert_called_once_with(
            "DE", source="github_bundle", symbols_refreshed=88
        )

    def test_stale_bundle_imported_with_allow_stale_is_not_freshness(self):
        """The plan builder syncs with ``allow_stale=True``.

        An outdated bundle then reports ``success`` with ``stale_reason`` set.
        Writing older prices is not a fresher market, and recording it would
        close the freshness alert even when the live top-up that follows fails.
        """
        with _telemetry_patch() as get_telemetry:
            _record_committed_bundle_import(
                {
                    "status": "success",
                    "imported_symbols": 1200,
                    "symbol_count": 1200,
                    "stale_reason": "as_of_date 2026-12-04 is older than the last session",
                },
                market="US",
            )

        get_telemetry.return_value.record_freshness.assert_not_called()

    @pytest.mark.parametrize(
        "result",
        [
            {"status": "up_to_date"},
            {"status": "stale", "reason": "as_of too old"},
            {"status": "invalid_manifest", "error": "bad schema"},
            {"status": "success", "imported_symbols": 0, "symbol_count": 0},
            None,
        ],
    )
    def test_import_that_did_not_commit_writes_nothing(self, result):
        with _telemetry_patch() as get_telemetry:
            _record_committed_bundle_import(result, market="US")

        get_telemetry.return_value.record_freshness.assert_not_called()

"""The smart refresh must feed the same freshness gauge as the weekly pass.

``freshness_lag`` used to be emitted only by ``weekly_full_refresh``, so the
gauge measured the age of the last weekly run rather than the age of the
newest data. These tests pin the smart-refresh emit: a completed refresh
reports, a skipped or empty one does not, and a telemetry failure never
escapes into the price refresh.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.tasks.cache_tasks import _record_smart_refresh_freshness


def _telemetry_patch():
    return patch("app.services.telemetry.get_telemetry")


def test_completed_refresh_records_freshness():
    telemetry = MagicMock()
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value = telemetry
        _record_smart_refresh_freshness(
            {"status": "completed", "refreshed": 42, "failed": 0, "total": 42},
            market="US",
        )

    telemetry.record_freshness.assert_called_once_with(
        "US", source="smart_refresh", symbols_refreshed=42
    )


def test_partial_refresh_still_records_what_it_wrote():
    telemetry = MagicMock()
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value = telemetry
        _record_smart_refresh_freshness(
            {"status": "partial", "refreshed": 7, "failed": 3, "total": 10},
            market="DE",
        )

    telemetry.record_freshness.assert_called_once_with(
        "DE", source="smart_refresh", symbols_refreshed=7
    )


def test_unscoped_refresh_passes_market_through():
    telemetry = MagicMock()
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value = telemetry
        _record_smart_refresh_freshness({"status": "completed", "refreshed": 5}, market=None)

    telemetry.record_freshness.assert_called_once_with(
        None, source="smart_refresh", symbols_refreshed=5
    )


@pytest.mark.parametrize(
    "result",
    [
        {"status": "skipped", "reason": "market disabled"},
        {"skipped": True, "reason": "Not a trading day"},
    ],
)
def test_skipped_refresh_does_not_record(result):
    with _telemetry_patch() as get_telemetry:
        _record_smart_refresh_freshness(result, market="US")

    get_telemetry.return_value.record_freshness.assert_not_called()


@pytest.mark.parametrize(
    "result",
    [
        {"status": "completed", "refreshed": 0, "total": 0},
        {"status": "completed"},
        {"status": "completed", "refreshed": True},
        {"status": "completed", "refreshed": "42"},
        None,
        "not-a-dict",
    ],
)
def test_refresh_without_a_positive_symbol_count_does_not_record(result):
    with _telemetry_patch() as get_telemetry:
        _record_smart_refresh_freshness(result, market="US")

    get_telemetry.return_value.record_freshness.assert_not_called()


class TestCoverageIsNotAWriteCount:
    """``refreshed`` counts covered symbols, not symbols written this run.

    The terminal path sets ``refreshed`` to ``already_fresh``; recording that
    would reset the freshness timestamp after a refresh that fetched nothing.
    """

    def test_all_already_fresh_records_nothing(self):
        with _telemetry_patch() as get_telemetry:
            _record_smart_refresh_freshness(
                {
                    "status": "completed",
                    "source": "github",
                    "refreshed": 5,
                    "already_fresh": 5,
                    "total": 5,
                    "github_sync_status": "up_to_date",
                },
                market="US",
            )

        get_telemetry.return_value.record_freshness.assert_not_called()

    def test_seeded_refresh_counts_only_the_live_writes(self):
        telemetry = MagicMock()
        with _telemetry_patch() as get_telemetry:
            get_telemetry.return_value = telemetry
            _record_smart_refresh_freshness(
                {
                    "status": "completed",
                    "source": "github+live",
                    "refreshed": 9,
                    "already_fresh": 5,
                    "total": 9,
                    "github_sync_status": "up_to_date",
                },
                market="US",
            )

        telemetry.record_freshness.assert_called_once_with(
            "US", source="smart_refresh", symbols_refreshed=4
        )

    def test_bundle_imported_in_this_run_counts_the_whole_import(self):
        telemetry = MagicMock()
        with _telemetry_patch() as get_telemetry:
            get_telemetry.return_value = telemetry
            _record_smart_refresh_freshness(
                {
                    "status": "completed",
                    "source": "github",
                    "refreshed": 5,
                    "already_fresh": 5,
                    "total": 5,
                    "github_sync_status": "success",
                },
                market="US",
            )

        telemetry.record_freshness.assert_called_once_with(
            "US", source="smart_refresh", symbols_refreshed=5
        )


def test_telemetry_failure_never_escapes():
    with _telemetry_patch() as get_telemetry:
        get_telemetry.return_value.record_freshness.side_effect = RuntimeError("redis down")
        # Must not raise: a telemetry outage cannot fail a price refresh.
        _record_smart_refresh_freshness({"status": "completed", "refreshed": 1}, market="US")

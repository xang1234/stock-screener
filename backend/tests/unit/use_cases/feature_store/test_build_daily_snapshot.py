"""Tests for BuildDailyFeatureSnapshotUseCase.

Uses in-memory fakes from conftest.py — no DB, no mocks, pure behaviour tests.
"""

from __future__ import annotations

import inspect
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.domain.common.errors import ValidationError
from app.domain.feature_store.models import RunStatus
from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.ports import (
    MarketRsResolution,
    SerialStockScanBatchRunner,
    StockScanOutcome,
    serial_stock_scan_batch_runner,
)
from app.use_cases.feature_store.build_daily_snapshot import (
    BootstrapCacheCoverageInsufficient,
    BuildDailyFeatureSnapshotUseCase,
    BuildDailySnapshotCommand,
    _map_orchestrator_to_feature_row,
)
from tests.unit.use_cases.conftest import (
    CancelAfterProgressToken,
    FakeCancellationToken,
    FakeFeatureRunRepository,
    FakeFeatureStoreRepository,
    FakeProgressSink,
    FakeScanner,
    FakeStockDataProvider,
    FakeUnitOfWork,
    FakeUniverseRepository,
    JournalingRunnerFactory,
    with_test_opportunity_projection,
)

# All tests patch _is_us_trading_day to avoid real calendar lookups.
_PATCH_TRADING_DAY = patch(
    "app.use_cases.feature_store.build_daily_snapshot._is_us_trading_day",
    return_value=True,
)

AS_OF = date(2026, 2, 17)  # Tuesday


def _make_cmd(**overrides) -> BuildDailySnapshotCommand:
    """Build a command with sensible defaults; override any field."""
    defaults = dict(
        as_of_date=AS_OF,
        screener_names=["minervini"],
        universe_def={"name": "test"},
    )
    defaults.update(overrides)
    return BuildDailySnapshotCommand(**defaults)


def _make_uow(
    symbols: list[str] | None = None,
    scanner_results: dict[str, dict] | None = None,
) -> tuple[FakeUnitOfWork, FakeScanner]:
    """Create a UoW + Scanner pair with configurable symbol list."""
    universe = FakeUniverseRepository(
        symbols if symbols is not None else ["AAPL", "MSFT", "GOOGL"]
    )
    feature_runs = FakeFeatureRunRepository()
    feature_store = FakeFeatureStoreRepository()
    uow = FakeUnitOfWork(
        universe=universe,
        feature_runs=feature_runs,
        feature_store=feature_store,
    )
    scanner = FakeScanner(results=scanner_results)
    return uow, scanner


# ---------------------------------------------------------------------------
# Pure function tests
# ---------------------------------------------------------------------------


class TestMapOrchestratorToFeatureRow:
    def test_maps_all_fields(self):
        input_dict = {
            "composite_score": 85.5,
            "rating": "Strong Buy",
            "screeners_passed": 2,
            "details": {"screeners": {}},
        }
        row = _map_orchestrator_to_feature_row("AAPL", AS_OF, input_dict)
        assert row.symbol == "AAPL"
        assert row.as_of_date == AS_OF
        assert row.composite_score == 85.5
        assert row.overall_rating == 5  # Strong Buy → 5
        assert row.passes_count == 2
        # details stores the FULL orchestrator dict (not just the nested "details" key)
        assert row.details is input_dict

    def test_unknown_rating_defaults_to_watch(self):
        row = _map_orchestrator_to_feature_row(
            "X", AS_OF, {"rating": "Unknown-Rating"}
        )
        assert row.overall_rating == 3  # Watch

    def test_missing_fields_are_none(self):
        row = _map_orchestrator_to_feature_row("X", AS_OF, {})
        assert row.composite_score is None
        assert row.passes_count is None
        # details is the full dict (empty but not None)
        assert row.details == {}

    def test_all_rating_values(self):
        for rating, expected_int in [
            ("Strong Buy", 5),
            ("Buy", 4),
            ("Watch", 3),
            ("Pass", 2),
            ("Error", 1),
        ]:
            row = _map_orchestrator_to_feature_row(
                "X", AS_OF, {"rating": rating}
            )
            assert row.overall_rating == expected_int, f"Failed for {rating}"


# ---------------------------------------------------------------------------
# Command validation tests
# ---------------------------------------------------------------------------


class TestBuildDailySnapshotCommand:
    def test_valid_defaults(self):
        cmd = _make_cmd()
        assert cmd.chunk_size == 50
        assert cmd.dq_thresholds.row_count_threshold == 0.9
        assert cmd.dq_thresholds.null_max_rate == 0.05

    def test_chunk_size_must_be_positive(self):
        with pytest.raises(ValueError, match="chunk_size"):
            _make_cmd(chunk_size=0)

    def test_dq_thresholds_validation_propagated(self):
        """DQThresholds validation fires during command construction."""
        from app.domain.feature_store.quality import DQThresholds

        with pytest.raises(ValueError, match="row_count_threshold"):
            _make_cmd(dq_thresholds=DQThresholds(row_count_threshold=1.5))

    def test_custom_dq_thresholds(self):
        from app.domain.feature_store.quality import DQThresholds

        thresholds = DQThresholds(row_count_threshold=0.5, null_max_rate=0.1)
        cmd = _make_cmd(dq_thresholds=thresholds)
        assert cmd.dq_thresholds.row_count_threshold == 0.5
        assert cmd.dq_thresholds.null_max_rate == 0.1

    def test_parallel_workers_must_be_positive(self):
        with pytest.raises(ValueError, match="parallel_workers"):
            _make_cmd(parallel_workers=0)

    def test_static_chunk_size_must_be_positive_when_provided(self):
        with pytest.raises(ValueError, match="static_chunk_size"):
            _make_cmd(static_chunk_size=0)

    def test_market_defaults_to_us(self):
        assert _make_cmd().market == "US"

    def test_market_normalizes_to_uppercase(self):
        assert _make_cmd(market="hk").market == "HK"

    def test_bootstrap_coverage_threshold_is_not_publicly_overridable(self):
        assert "bootstrap_coverage_threshold" not in inspect.signature(
            BuildDailySnapshotCommand
        ).parameters


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


class TestHappyPath:
    @_PATCH_TRADING_DAY
    def test_missing_opportunity_projection_fails_before_chunk_persistence(
        self, _mock_td
    ):
        """Break caught: publishing non-error rows after a systemic materialization omission."""
        class ProjectionOmittingScanner:
            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                return {
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "result_status": "ok",
                }

        uow, _scanner = _make_uow(symbols=["AAPL"])
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=ProjectionOmittingScanner()
        )

        with pytest.raises(RuntimeError, match="opportunity projection"):
            use_case.execute(
                uow,
                _make_cmd(),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert uow.feature_store.count_by_run_id(1) == 0
        assert uow.feature_runs.get_run(1).status == RunStatus.FAILED

    def test_execute_uses_market_calendar_for_requested_market(self, monkeypatch):
        calls = []

        class _Calendar:
            def is_trading_day(self, market, day):
                calls.append((market, day))
                return False

        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            market_calendar=_Calendar(),
        )

        with pytest.raises(ValidationError, match="HK trading day"):
            use_case.execute(
                uow,
                _make_cmd(market="hk"),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert calls == [("HK", AS_OF)]

    @_PATCH_TRADING_DAY
    def test_scans_all_symbols_and_publishes(self, _mock_td):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        progress = FakeProgressSink()

        result = use_case.execute(
            uow, _make_cmd(), progress, FakeCancellationToken()
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert result.total_symbols == 3
        assert result.processed_symbols == 3
        assert result.failed_symbols == 0
        assert result.skipped_symbols == 0
        assert result.dq_passed is True
        assert result.run_id == 1

    @_PATCH_TRADING_DAY
    def test_progress_events_emitted(self, _mock_td):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        progress = FakeProgressSink()

        use_case.execute(
            uow, _make_cmd(chunk_size=2), progress, FakeCancellationToken()
        )

        # 3 symbols, chunk_size=2 → 2 chunk progress + 1 completion = 3 events
        assert len(progress.events) >= 3
        # Final event should show all symbols processed
        final = progress.events[-1]
        assert final.current == 3
        assert final.total == 3

    @_PATCH_TRADING_DAY
    def test_feature_rows_persisted(self, _mock_td):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        # All 3 symbols should have feature rows in the store
        count = uow.feature_store.count_by_run_id(result.run_id)
        assert count == 3
        row = uow.feature_store.get_row_by_symbol(result.run_id, "AAPL")
        assert row is not None
        assert {
            "correction_survivor",
            "resilience_score",
            "action_state",
            "opportunity_state",
        }.issubset(row.details)

    @_PATCH_TRADING_DAY
    def test_publish_dq_inputs_are_loaded_from_persisted_rows(self, _mock_td):
        class RecordingFeatureStore(FakeFeatureStoreRepository):
            def __init__(self) -> None:
                super().__init__()
                self.dq_input_run_ids: list[int] = []

            def get_run_dq_inputs(self, run_id: int):
                self.dq_input_run_ids.append(run_id)
                return super().get_run_dq_inputs(run_id)

        universe = FakeUniverseRepository(["AAPL", "MSFT", "GOOGL"])
        feature_runs = FakeFeatureRunRepository()
        feature_store = RecordingFeatureStore()
        uow = FakeUnitOfWork(
            universe=universe,
            feature_runs=feature_runs,
            feature_store=feature_store,
        )
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=FakeScanner())

        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert feature_store.dq_input_run_ids == [result.run_id]

    @_PATCH_TRADING_DAY
    def test_universe_symbols_saved(self, _mock_td):
        uow, scanner = _make_uow(symbols=["AAPL", "TSLA"])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        saved_universe = uow.feature_store._universe.get(result.run_id)
        assert saved_universe == ["AAPL", "TSLA"]

    @_PATCH_TRADING_DAY
    def test_run_persists_signature_and_config(self, _mock_td):
        uow, scanner = _make_uow(symbols=["AAPL", "TSLA"])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        run = uow.feature_runs.get_run(result.run_id)
        assert run.input_hash is not None
        assert run.universe_hash is not None
        assert run.config is not None
        assert run.config["signature_version"] == 1
        assert run.config["signature"]["signature_version"] == 1
        assert run.config["publish_pointer_key"] == "latest_published"
        assert run.config["universe"] == {}
        assert run.config["materialization_versions"] == {"opportunity_state": 1}

    @_PATCH_TRADING_DAY
    def test_exact_balanced_rs_is_hydrated_and_audited_on_feature_run(
        self, _mock_td
    ):
        uow, _scanner = _make_uow(symbols=["AAPL", "MSFT"])
        captured_data = []

        class _Scanner:
            @staticmethod
            def get_merged_requirements(_names, _criteria=None):
                return {"needs": "price"}

            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                captured_data.append(kwargs["pre_fetched_data"])
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        class _Reader:
            def __init__(self):
                self.calls = []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                return MarketRsResolution.canonical(
                    market="US",
                    as_of_date=AS_OF,
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=42,
                    universe_size=5000,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": 87,
                            "rs_rating_1m": 80,
                            "rs_rating_3m": 85,
                            "rs_rating_12m": 90,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        reader = _Reader()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=_Scanner(),
            data_provider=FakeStockDataProvider(),
            market_rs_reader=reader,
        )

        result = use_case.execute(
            uow,
            _make_cmd(market="US"),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert reader.calls == [
            {
                "market": "US",
                "symbols": ("AAPL", "MSFT"),
                "as_of_date": AS_OF,
            }
        ]
        assert len(captured_data) == 2
        assert all(data.rs_source.ratings["rs_rating"] == 87 for data in captured_data)
        assert all(
            data.rs_source.audit_fields()
            == {
                "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                "market_rs_run_id": 42,
                "rs_universe_size": 5000,
            }
            for data in captured_data
        )
        run = uow.feature_runs.get_run(result.run_id)
        assert run.config["rs_formula_version"] == BALANCED_RS_FORMULA_VERSION
        assert run.config["market_rs_run_id"] == 42
        assert run.config["rs_as_of_date"] == AS_OF.isoformat()
        assert run.config["rs_universe_size"] == 5000

    @_PATCH_TRADING_DAY
    def test_symbol_fallback_receives_pinned_market_rs_resolution(self, _mock_td):
        uow, _scanner = _make_uow(symbols=["AAPL"])
        captured_resolutions: list[MarketRsResolution | None] = []

        class FallbackProvider(FakeStockDataProvider):
            def prepare_data_bulk(self, *_args, **_kwargs):
                return {}

        class RecordingScanner:
            @staticmethod
            def get_merged_requirements(_names, _criteria=None):
                return {"needs": "price"}

            def scan_stock_multi(
                self,
                symbol,
                screener_names,
                *,
                market_rs_resolution=None,
                **_kwargs,
            ):
                del symbol, screener_names
                captured_resolutions.append(market_rs_resolution)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        pinned = MarketRsResolution.canonical(
            market="US",
            as_of_date=AS_OF,
            formula_version=BALANCED_RS_FORMULA_VERSION,
            run_id=42,
            universe_size=5000,
            ratings_by_symbol={
                "AAPL": {
                    "rs_rating": 87,
                    "rs_rating_1m": 80,
                    "rs_rating_3m": 85,
                    "rs_rating_12m": 90,
                }
            },
        )

        class Reader:
            @staticmethod
            def get(**_kwargs):
                return pinned

        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=RecordingScanner(),
            data_provider=FallbackProvider(),
            market_rs_reader=Reader(),
        )

        result = use_case.execute(
            uow,
            _make_cmd(market="US"),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert captured_resolutions == [pinned]

    @_PATCH_TRADING_DAY
    def test_run_stats_include_passed_symbols(self, _mock_td):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        run = uow.feature_runs.get_run(result.run_id)
        assert run.stats is not None
        assert run.stats.passed_symbols == 3

    @_PATCH_TRADING_DAY
    def test_passed_symbols_tracks_template_passes_only(self, _mock_td):
        uow, scanner = _make_uow(
            symbols=["AAPL", "MSFT", "TSLA"],
            scanner_results={
                "AAPL": {
                    "composite_score": 91.0,
                    "rating": "Buy",
                    "passes_template": True,
                },
                "MSFT": {
                    "composite_score": 88.0,
                    "rating": "Buy",
                    "passes_template": False,
                },
                "TSLA": {
                    "composite_score": 82.0,
                    "rating": "Watch",
                    "passes_template": True,
                },
            },
        )
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        run = uow.feature_runs.get_run(result.run_id)
        assert run.stats is not None
        assert run.stats.passed_symbols == 2

    @_PATCH_TRADING_DAY
    def test_idempotent_rerun_creates_new_run(self, _mock_td):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        cmd = _make_cmd()

        r1 = use_case.execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )
        r2 = use_case.execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        assert r1.run_id != r2.run_id
        assert r1.status == RunStatus.PUBLISHED.value
        assert r2.status == RunStatus.PUBLISHED.value


class TestBulkDataPreparation:
    @_PATCH_TRADING_DAY
    def test_uses_bulk_data_prep_per_chunk(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "GOOGL"])

        class RecordingProvider(FakeStockDataProvider):
            def __init__(self) -> None:
                super().__init__()
                self.bulk_calls: list[tuple[tuple[str, ...], object, bool]] = []

            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                self.bulk_calls.append(
                    (
                        tuple(symbols),
                        requirements,
                        allow_partial,
                        batch_only_prices,
                        batch_only_fundamentals,
                    )
                )
                return super().prepare_data_bulk(
                    symbols,
                    requirements,
                    allow_partial=allow_partial,
                    batch_only_prices=batch_only_prices,
                    batch_only_fundamentals=batch_only_fundamentals,
                )

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.requirements_calls: list[tuple[tuple[str, ...], dict]] = []
                self.calls: list[dict[str, object]] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                self.requirements_calls.append((tuple(screener_names), criteria or {}))
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(
                self,
                symbol: str,
                screener_names: list[str],
                criteria: dict | None = None,
                composite_method: str = "weighted_average",
                pre_merged_requirements: object | None = None,
                pre_fetched_data: object | None = None,
            ) -> dict:
                self.calls.append(
                    {
                        "symbol": symbol,
                        "pre_merged_requirements": pre_merged_requirements,
                        "pre_fetched_data": pre_fetched_data,
                    }
                )
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        provider = RecordingProvider()
        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=provider,
        )

        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert scanner.requirements_calls == [(("minervini",), {})]
        assert provider.bulk_calls == [
            (("AAPL", "MSFT"), {"needs": "price+fundamentals"}, True, False, False),
            (("GOOGL",), {"needs": "price+fundamentals"}, True, False, False),
        ]
        assert [call["symbol"] for call in scanner.calls] == ["AAPL", "MSFT", "GOOGL"]
        assert all(
            call["pre_merged_requirements"] == {"needs": "price+fundamentals"}
            for call in scanner.calls
        )
        assert all(call["pre_fetched_data"] is not None for call in scanner.calls)

    @_PATCH_TRADING_DAY
    def test_bulk_data_prep_failure_falls_back_to_symbol_fetch(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT"])

        class FailingProvider(FakeStockDataProvider):
            def __init__(self) -> None:
                super().__init__()
                self.bulk_calls = 0

            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                self.bulk_calls += 1
                raise RuntimeError("bulk prep failed")

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(
                self,
                symbol: str,
                screener_names: list[str],
                criteria: dict | None = None,
                composite_method: str = "weighted_average",
                pre_merged_requirements: object | None = None,
                pre_fetched_data: object | None = None,
            ) -> dict:
                self.calls.append(
                    {
                        "symbol": symbol,
                        "pre_merged_requirements": pre_merged_requirements,
                        "pre_fetched_data": pre_fetched_data,
                    }
                )
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        provider = FailingProvider()
        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=provider,
        )

        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert provider.bulk_calls == 1
        assert [call["symbol"] for call in scanner.calls] == ["AAPL", "MSFT"]
        assert all(
            call["pre_merged_requirements"] == {"needs": "price+fundamentals"}
            for call in scanner.calls
        )
        assert all(call["pre_fetched_data"] is None for call in scanner.calls)

    @_PATCH_TRADING_DAY
    def test_static_daily_mode_refuses_per_symbol_fallback_when_bulk_prep_fails(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT"])

        class FailingProvider(FakeStockDataProvider):
            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                raise RuntimeError("bulk prep failed")

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol: str, **_kwargs) -> dict:
                self.calls.append(symbol)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        provider = FailingProvider()
        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=provider,
        )

        with pytest.raises(RuntimeError, match="refusing per-symbol fallback"):
            use_case.execute(
                uow,
                _make_cmd(
                    chunk_size=2,
                    require_bulk_prefetch=True,
                    batch_only_prices=True,
                    batch_only_fundamentals=True,
                ),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert scanner.calls == []

    @_PATCH_TRADING_DAY
    def test_static_daily_mode_requires_bulk_requirements_support(self, _mock_td):
        uow, scanner = _make_uow(symbols=["AAPL", "MSFT"])
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
        )

        with pytest.raises(RuntimeError, match="requires scanner bulk requirements support"):
            use_case.execute(
                uow,
                _make_cmd(
                    require_bulk_prefetch=True,
                    batch_only_prices=True,
                    batch_only_fundamentals=True,
                ),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

    @_PATCH_TRADING_DAY
    def test_static_daily_mode_excludes_unsupported_symbols_before_hashing(self, _mock_td):
        uow, scanner = _make_uow(symbols=["AAPL", "MZYX-U", "MSFT-WS", "NVDA"])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow,
            _make_cmd(exclude_unsupported_price_symbols=True),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert result.total_symbols == 2
        assert result.skipped_symbols == 2
        assert scanner.calls == ["AAPL", "NVDA"]
        assert any("Skipped unsupported Yahoo price symbols" in warning for warning in result.warnings)
        assert uow.feature_store._universe[result.run_id] == ["AAPL", "NVDA"]

    @_PATCH_TRADING_DAY
    def test_static_daily_mode_uses_static_chunk_size_for_bulk_prefetch(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "GOOGL", "NVDA"])

        class CountingProvider(FakeStockDataProvider):
            def __init__(self) -> None:
                super().__init__()
                self.bulk_calls: list[list[str]] = []

            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                self.bulk_calls.append(list(symbols))
                return super().prepare_data_bulk(
                    symbols,
                    requirements,
                    allow_partial=allow_partial,
                    batch_only_prices=batch_only_prices,
                    batch_only_fundamentals=batch_only_fundamentals,
                )

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol: str, **_kwargs) -> dict:
                self.calls.append(symbol)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        provider = CountingProvider()
        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=provider,
        )

        result = use_case.execute(
            uow,
            _make_cmd(
                chunk_size=2,
                require_bulk_prefetch=True,
                batch_only_prices=True,
                batch_only_fundamentals=True,
                static_chunk_size=4,
                parallel_workers=2,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert provider.bulk_calls == [["AAPL", "MSFT", "GOOGL", "NVDA"]]

    @_PATCH_TRADING_DAY
    def test_bootstrap_gate_uses_injected_coverage_evaluator(self, _mock_td):
        uow, scanner = _make_uow(symbols=["AAPL"])
        session = object()
        uow.session = session
        calls: list[dict[str, object]] = []

        def evaluate(persistence_session, **kwargs):
            calls.append({"session": persistence_session, **kwargs})
            return {
                "price_coverage_ratio": 0.9,
                "fundamentals_coverage_ratio": 1.0,
            }

        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            bootstrap_coverage_evaluator=evaluate,
        )

        with pytest.raises(BootstrapCacheCoverageInsufficient):
            use_case.execute(
                uow,
                _make_cmd(bootstrap_cache_only_if_covered=True),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert calls == [
            {
                "session": session,
                "market": "US",
                "symbols": ["AAPL"],
                "as_of_date": AS_OF,
            }
        ]
        assert scanner.calls == []

    @_PATCH_TRADING_DAY
    def test_bootstrap_gate_pass_records_coverage_and_skips_live_fallback_for_missing_bulk_symbol(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "BAD-WT"])

        class PartialProvider(FakeStockDataProvider):
            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                assert batch_only_prices is True
                assert batch_only_fundamentals is True
                return {
                    symbol: self._make_stock_data(symbol)
                    for symbol in symbols
                    if symbol == "AAPL"
                }

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol: str, **_kwargs) -> dict:
                self.calls.append(symbol)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=PartialProvider(),
        )

        result = use_case.execute(
            uow,
            _make_cmd(
                bootstrap_cache_only_if_covered=True,
                bootstrap_coverage_report={
                    "eligible": True,
                    "price_coverage_date": "2026-02-17",
                    "fundamentals_coverage_date": "2026-02-14",
                    "price_coverage_ratio": 1.0,
                    "fundamentals_coverage_ratio": 1.0,
                },
                static_chunk_size=10,
                parallel_workers=2,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        run = uow.feature_runs.get_run(result.run_id)
        gate = run.config["bootstrap_cache_only_gate"]
        assert gate["mode"] == "cache_only"
        assert gate["unsupported_skipped_count"] == 1
        assert result.total_symbols == 2
        assert result.skipped_symbols == 1
        assert result.failed_symbols == 1
        assert scanner.calls == ["AAPL"]
        assert uow.feature_store._universe[result.run_id] == ["AAPL", "MSFT"]

    @_PATCH_TRADING_DAY
    def test_bulk_prefetch_missing_records_failure_diagnostics_in_parallel(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "GOOGL"])

        class PartialProvider(FakeStockDataProvider):
            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                return {
                    symbol: self._make_stock_data(symbol)
                    for symbol in symbols
                    if symbol == "AAPL"
                }

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol: str, **_kwargs) -> dict:
                self.calls.append(symbol)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=PartialProvider(),
        )

        result = use_case.execute(
            uow,
            _make_cmd(
                chunk_size=3,
                require_bulk_prefetch=True,
                batch_only_prices=True,
                batch_only_fundamentals=True,
                parallel_workers=2,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.failed_symbols == 2
        assert scanner.calls == ["AAPL"]
        assert result.failure_diagnostics["reason_counts"] == {
            "bulk_prefetch_missing": 2
        }
        assert result.failure_diagnostics["samples"] == [
            {
                "symbol": "MSFT",
                "reason": "bulk_prefetch_missing",
                "error": None,
                "data_errors": {},
            },
            {
                "symbol": "GOOGL",
                "reason": "bulk_prefetch_missing",
                "error": None,
                "data_errors": {},
            },
        ]

    @_PATCH_TRADING_DAY
    def test_bootstrap_gate_fail_raises_before_live_fallback(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "BAD-WT"])

        class EmptyProvider(FakeStockDataProvider):
            def prepare_data_bulk(
                self,
                symbols: list[str],
                requirements: object,
                *,
                allow_partial: bool = True,
                batch_only_prices: bool = False,
                batch_only_fundamentals: bool = False,
            ) -> dict[str, object]:
                assert batch_only_prices is False
                assert batch_only_fundamentals is False
                return {}

        class BulkAwareScanner:
            def __init__(self) -> None:
                self.calls: list[tuple[str, object | None]] = []

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol: str, **kwargs) -> dict:
                self.calls.append((symbol, kwargs.get("pre_fetched_data")))
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        scanner = BulkAwareScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=EmptyProvider(),
        )

        with pytest.raises(BootstrapCacheCoverageInsufficient) as exc_info:
            use_case.execute(
                uow,
                _make_cmd(
                    bootstrap_cache_only_if_covered=True,
                    bootstrap_coverage_report={
                        "eligible": False,
                        "price_coverage_ratio": 0.9,
                        "fundamentals_coverage_ratio": 1.0,
                    },
                ),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert exc_info.value.coverage_report["mode"] == "waiting_for_cache_coverage"
        assert exc_info.value.coverage_report["unsupported_skipped_count"] == 0
        assert exc_info.value.coverage_report["unsupported_symbols_preview"] == []
        assert uow.feature_runs._runs == {}
        assert scanner.calls == []

    @_PATCH_TRADING_DAY
    def test_bootstrap_gate_fail_raises_when_all_symbols_are_unsupported(self, _mock_td):
        uow, _ = _make_uow(symbols=["BAD-WT", "MSFT-WS"])

        class RecordingScanner:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def scan_stock_multi(self, symbol: str, **_kwargs) -> dict:
                self.calls.append(symbol)
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                })

        scanner = RecordingScanner()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        with pytest.raises(BootstrapCacheCoverageInsufficient) as exc_info:
            use_case.execute(
                uow,
                _make_cmd(
                    bootstrap_cache_only_if_covered=True,
                    bootstrap_coverage_report={
                        "eligible": False,
                        "price_coverage_ratio": 0.0,
                        "fundamentals_coverage_ratio": 0.0,
                    },
                ),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert exc_info.value.coverage_report["mode"] == "waiting_for_cache_coverage"
        assert uow.feature_runs._runs == {}
        assert scanner.calls == []


# ---------------------------------------------------------------------------
# Non-trading day
# ---------------------------------------------------------------------------


class TestTradingDayValidation:
    def test_non_trading_day_raises(self):
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            market_calendar=SimpleNamespace(is_trading_day=lambda _market, _day: False),
        )

        with pytest.raises(ValidationError, match="not a US trading day"):
            use_case.execute(
                uow,
                _make_cmd(),
                FakeProgressSink(),
                FakeCancellationToken(),
            )


# ---------------------------------------------------------------------------
# Empty universe
# ---------------------------------------------------------------------------


class TestEmptyUniverse:
    @_PATCH_TRADING_DAY
    def test_empty_universe_raises(self, _mock_td):
        uow, scanner = _make_uow(symbols=[])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        with pytest.raises(ValidationError, match="zero symbols"):
            use_case.execute(
                uow,
                _make_cmd(),
                FakeProgressSink(),
                FakeCancellationToken(),
            )


# ---------------------------------------------------------------------------
# DQ quarantine
# ---------------------------------------------------------------------------


class TestDQQuarantine:
    @_PATCH_TRADING_DAY
    def test_quarantine_on_low_row_count(self, _mock_td):
        """If too many symbols fail, row_count DQ check blocks publish."""
        # 10 symbols, 8 return errors → only 2 rows → 2/10 = 20% < 90%
        error_result = {"error": "No data"}
        results = {
            f"SYM{i}": error_result for i in range(8)
        }
        # 2 symbols succeed
        results["SYM8"] = {
            "composite_score": 75.0,
            "rating": "Buy",
            "screeners_passed": 1,
        }
        results["SYM9"] = {
            "composite_score": 80.0,
            "rating": "Buy",
            "screeners_passed": 1,
        }
        symbols = [f"SYM{i}" for i in range(10)]
        uow, scanner = _make_uow(symbols=symbols, scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.status == RunStatus.QUARANTINED.value
        assert result.dq_passed is False
        assert result.failed_symbols == 8

    @_PATCH_TRADING_DAY
    def test_publish_with_acceptable_failures(self, _mock_td):
        """If failures are below threshold, DQ passes and run publishes."""
        # 10 symbols, 1 fails → 9/10 = 90% = threshold → passes
        results = {}
        for i in range(9):
            results[f"SYM{i}"] = {
                "composite_score": 50.0 + i,
                "rating": "Watch",
                "screeners_passed": 1,
            }
        results["SYM9"] = {"error": "Bad data"}

        symbols = [f"SYM{i}" for i in range(10)]
        uow, scanner = _make_uow(symbols=symbols, scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert result.dq_passed is True
        assert result.failed_symbols == 1


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    @_PATCH_TRADING_DAY
    def test_cancel_between_chunks(self, _mock_td):
        """Cancellation between chunks returns early with COMPLETED status."""
        symbols = [f"SYM{i}" for i in range(10)]
        uow, scanner = _make_uow(symbols=symbols)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        # Cancel immediately (before first chunk processes)
        cancel = FakeCancellationToken(cancel_after=0)

        result = use_case.execute(
            uow, _make_cmd(chunk_size=5), FakeProgressSink(), cancel
        )

        assert result.processed_symbols == 0
        assert result.status == RunStatus.COMPLETED.value
        assert result.dq_passed is False
        assert "Cancelled" in result.warnings[0]


class TestFailureLifecycle:
    @_PATCH_TRADING_DAY
    def test_marks_running_run_failed_when_chunk_persist_crashes(self, _mock_td):
        class ExplodingFeatureStore(FakeFeatureStoreRepository):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def upsert_snapshot_rows(self, run_id, rows) -> int:
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("disk full")
                return super().upsert_snapshot_rows(run_id, rows)

        universe = FakeUniverseRepository(["AAPL", "MSFT", "GOOGL"])
        feature_runs = FakeFeatureRunRepository()
        feature_store = ExplodingFeatureStore()
        uow = FakeUnitOfWork(
            universe=universe,
            feature_runs=feature_runs,
            feature_store=feature_store,
        )
        use_case = BuildDailyFeatureSnapshotUseCase(
            scanner=FakeScanner(
                results={
                    "AAPL": {
                        "composite_score": 91.0,
                        "rating": "Buy",
                        "passes_template": True,
                    },
                    "MSFT": {"error": "missing fundamentals"},
                    "GOOGL": {
                        "composite_score": 88.0,
                        "rating": "Buy",
                        "passes_template": True,
                    },
                }
            )
        )

        with pytest.raises(RuntimeError, match="disk full"):
            use_case.execute(
                uow,
                _make_cmd(chunk_size=2),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        run = feature_runs.get_run(1)
        assert run.status == RunStatus.FAILED
        assert run.stats is not None
        assert run.stats.processed_symbols == 2
        assert run.stats.failed_symbols == 1
        assert run.stats.total_symbols == 3
        assert run.warnings
        assert "disk full" in run.warnings[0]


# ---------------------------------------------------------------------------
# Partial failures
# ---------------------------------------------------------------------------


class TestPartialFailures:
    @_PATCH_TRADING_DAY
    def test_failed_symbols_dont_block_others(self, _mock_td):
        """Per-symbol errors are counted but don't crash the run."""
        results = {
            "AAPL": {
                "composite_score": 85.0,
                "rating": "Strong Buy",
                "screeners_passed": 1,
            },
            "MSFT": {"error": "Data fetch failed"},
            "GOOGL": {
                "composite_score": 70.0,
                "rating": "Buy",
                "screeners_passed": 1,
            },
        }
        uow, scanner = _make_uow(scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.processed_symbols == 3
        assert result.failed_symbols == 1
        # 2/3 ≈ 66.7% < 90% threshold → quarantined
        assert result.status == RunStatus.QUARANTINED.value

    @_PATCH_TRADING_DAY
    def test_scanner_exception_counted_as_failure(self, _mock_td):
        """If scanner.scan_stock_multi raises, symbol is counted as failed."""

        class ExplodingScanner:
            def scan_stock_multi(self, symbol, screener_names, **kw):
                if symbol == "BOOM":
                    raise RuntimeError("kaboom")
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "screeners_passed": 1,
                })

        uow, _ = _make_uow(symbols=["AAPL", "BOOM", "GOOGL"])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=ExplodingScanner())

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.processed_symbols == 3
        assert result.failed_symbols == 1

    @_PATCH_TRADING_DAY
    def test_error_result_is_reported_in_failure_diagnostics(self, _mock_td):
        results = {
            "AAPL": {
                "composite_score": 85.0,
                "rating": "Strong Buy",
                "screeners_passed": 1,
            },
            "MSFT": {
                "result_status": "error",
                "error": "Screener execution failed: setup_engine",
                "details": {
                    "data_errors": {
                        "price_data": "No price data returned from batch-only price path"
                    }
                },
            },
            "GOOGL": {
                "composite_score": 70.0,
                "rating": "Buy",
                "screeners_passed": 1,
            },
        }
        uow, scanner = _make_uow(scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed_symbols == 1
        assert result.failure_diagnostics["reason_counts"] == {
            "scanner_error_result": 1
        }
        assert result.failure_diagnostics["samples"] == [
            {
                "symbol": "MSFT",
                "reason": "scanner_error_result",
                "error": "Screener execution failed: setup_engine",
                "data_errors": {
                    "price_data": "No price data returned from batch-only price path"
                },
            }
        ]

    @_PATCH_TRADING_DAY
    def test_scanner_exception_is_reported_in_failure_diagnostics(self, _mock_td):
        class ExplodingScanner:
            def scan_stock_multi(self, symbol, screener_names, **kw):
                if symbol == "BOOM":
                    raise RuntimeError("kaboom")
                return with_test_opportunity_projection({
                    "composite_score": 75.0,
                    "rating": "Buy",
                    "screeners_passed": 1,
                })

        uow, _ = _make_uow(symbols=["AAPL", "BOOM", "GOOGL"])
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=ExplodingScanner())

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed_symbols == 1
        assert result.failure_diagnostics["reason_counts"] == {"scan_exception": 1}
        assert result.failure_diagnostics["samples"] == [
            {
                "symbol": "BOOM",
                "reason": "scan_exception",
                "error": "RuntimeError: kaboom",
                "data_errors": {},
            }
        ]

    @_PATCH_TRADING_DAY
    def test_error_result_diagnostics_coerce_non_string_error(self, _mock_td):
        results = {
            "AAPL": {
                "result_status": "error",
                "error": {"reason": "bad setup", "code": 42},
            },
        }
        uow, scanner = _make_uow(symbols=["AAPL"], scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed_symbols == 1
        assert result.failure_diagnostics["samples"] == [
            {
                "symbol": "AAPL",
                "reason": "scanner_error_result",
                "error": "{'reason': 'bad setup', 'code': 42}",
                "data_errors": {},
            }
        ]

    @_PATCH_TRADING_DAY
    def test_failure_diagnostic_samples_are_capped(self, _mock_td):
        symbols = [f"SYM{i:03d}" for i in range(55)]
        results = {
            symbol: {
                "result_status": "error",
                "error": f"failed {symbol}",
            }
            for symbol in symbols
        }
        uow, scanner = _make_uow(symbols=symbols, scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=55),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        samples = result.failure_diagnostics["samples"]
        assert result.failed_symbols == 55
        assert result.failure_diagnostics["reason_counts"] == {
            "scanner_error_result": 55
        }
        assert result.failure_diagnostics["sample_limit"] == 50
        assert len(samples) == 50
        assert samples[0]["symbol"] == "SYM000"
        assert samples[-1]["symbol"] == "SYM049"

    @_PATCH_TRADING_DAY
    def test_insufficient_history_rows_are_persisted_without_counting_as_failures(self, _mock_td):
        results = {
            "AAPL": {
                "composite_score": None,
                "rating": "Insufficient Data",
                "current_price": 12.5,
                "screeners_passed": 0,
                "result_status": "insufficient_history",
                "data_status": "insufficient_history",
                "scan_mode": "listing_only",
                "is_scannable": False,
                "history_bars": 20,
                "applicable_screeners": [],
                "unavailable_screeners": ["ipo", "minervini"],
            },
        }
        uow, scanner = _make_uow(symbols=["AAPL"], scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed_symbols == 0
        assert uow.feature_store.count_by_run_id(result.run_id) == 1
        row = uow.feature_store.get_row_by_symbol(result.run_id, "AAPL")
        assert row is not None
        assert row.composite_score is None
        assert row.overall_rating is None
        assert row.details["scan_mode"] == "listing_only"
        assert row.details["data_status"] == "insufficient_history"

    @_PATCH_TRADING_DAY
    def test_hard_error_results_do_not_persist_rows(self, _mock_td):
        results = {
            "AAPL": {
                "rating": "Error",
                "error": "boom",
                "result_status": "error",
            },
        }
        uow, scanner = _make_uow(symbols=["AAPL"], scanner_results=results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed_symbols == 1
        assert uow.feature_store.count_by_run_id(result.run_id) == 0


# ---------------------------------------------------------------------------
# Chunking behaviour
# ---------------------------------------------------------------------------


class TestChunking:
    @_PATCH_TRADING_DAY
    def test_commits_after_each_chunk(self, _mock_td):
        """UoW.commit() is called after each chunk + completion steps."""
        uow, scanner = _make_uow(
            symbols=[f"SYM{i}" for i in range(10)]
        )
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)

        use_case.execute(
            uow, _make_cmd(chunk_size=3), FakeProgressSink(), FakeCancellationToken()
        )

        # 10 symbols / 3 per chunk = 4 chunks (3+3+3+1)
        # Commits: 1 (start_run) + 1 (save_universe) + 4 (chunks)
        #        + 1 (mark_completed) + 1 (publish) = 8
        assert uow.committed >= 8


# ---------------------------------------------------------------------------
# DQ delegation regression
# ---------------------------------------------------------------------------


class TestDQDelegation:
    @_PATCH_TRADING_DAY
    def test_five_dq_checks_run_after_delegation(self, _mock_td):
        """Verify all 5 DQ checks run after refactoring to delegate."""
        uow, scanner = _make_uow()
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )
        assert result.status == RunStatus.PUBLISHED.value
        # A published result with dq_passed=True means all CRITICAL checks
        # passed (the 4 WARNING checks are non-blocking).
        assert result.dq_passed is True

    @_PATCH_TRADING_DAY
    def test_same_rating_produces_warning(self, _mock_td):
        """When all symbols get the same rating, rating_distribution warns."""
        # All symbols return the same score/rating → 1 distinct rating
        same_result = {
            "composite_score": 50.0,
            "rating": "Watch",
            "screeners_passed": 1,
        }
        scanner_results = {
            "AAPL": same_result,
            "MSFT": same_result,
            "GOOGL": same_result,
        }
        uow, scanner = _make_uow(scanner_results=scanner_results)
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        result = use_case.execute(
            uow, _make_cmd(), FakeProgressSink(), FakeCancellationToken()
        )
        # Still publishes (rating_distribution is WARNING, not CRITICAL)
        assert result.status == RunStatus.PUBLISHED.value
        assert result.dq_passed is True
        # But warnings should mention rating distribution
        assert any("distinct rating" in w for w in result.warnings)


class _BulkAwareScanner(FakeScanner):
    def get_merged_requirements(self, screener_names, criteria=None):
        return {"needs": "price+fundamentals"}


class _RecordingRunnerFactory:
    """Stands in for the compute pool and records the batches it is given."""

    def __init__(self, outcome_override=None):
        self.opened_with: list[int] = []
        self.batches: list[list[str]] = []
        self._outcome_override = outcome_override

    def __call__(self, scanner, processes):
        self.opened_with.append(processes)
        factory = self
        serial = SerialStockScanBatchRunner(scanner)

        class _Runner:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return None

            def submit_batch(self, calls):
                factory.batches.append([call.symbol for call in calls])
                if factory._outcome_override is not None:
                    return lambda: [factory._outcome_override for _ in calls]
                return serial.submit_batch(calls)

        return _Runner()


class TestComputeRunnerRouting:
    @_PATCH_TRADING_DAY
    def test_fully_prefetched_live_chunks_use_the_compute_runner(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT", "GOOGL"])
        runners = _RecordingRunnerFactory()
        scanner = _BulkAwareScanner()

        result = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            uow,
            _make_cmd(chunk_size=2, parallel_workers=3),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == RunStatus.PUBLISHED.value
        assert runners.opened_with == [3]
        assert runners.batches == [["AAPL", "MSFT"], ["GOOGL"]]
        assert scanner.calls == ["AAPL", "MSFT", "GOOGL"]

    @_PATCH_TRADING_DAY
    def test_partially_prefetched_live_chunks_compute_in_process(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT"])
        runners = _RecordingRunnerFactory()
        scanner = _BulkAwareScanner()

        class PartialProvider(FakeStockDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                del requirements, kwargs
                return {symbols[0]: self._make_stock_data(symbols[0])}

        BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=PartialProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            uow,
            _make_cmd(chunk_size=2, parallel_workers=3),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.batches == []
        assert scanner.calls == ["AAPL", "MSFT"]

    @_PATCH_TRADING_DAY
    def test_runner_errors_are_recorded_as_scan_exceptions(self, _mock_td):
        uow, _ = _make_uow(symbols=["AAPL", "MSFT"])
        runners = _RecordingRunnerFactory(
            outcome_override=StockScanOutcome(error=ValueError("boom")),
        )

        result = BuildDailyFeatureSnapshotUseCase(
            scanner=_BulkAwareScanner(),
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            uow,
            _make_cmd(chunk_size=2, parallel_workers=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.failed_symbols == 2
        assert result.failure_diagnostics["reason_counts"] == {"scan_exception": 2}
        assert result.failure_diagnostics["samples"][0] == {
            "symbol": "AAPL",
            "reason": "scan_exception",
            "error": "ValueError: boom",
            "data_errors": {},
        }



# ---------------------------------------------------------------------------
# Chunk pipeline: the parent persists chunk N while the pool computes N+1
# ---------------------------------------------------------------------------


class _JournalingFeatureStoreRepository(FakeFeatureStoreRepository):
    def __init__(self, journal: list):
        super().__init__()
        self._journal = journal

    def upsert_snapshot_rows(self, run_id, rows):
        self._journal.append(("persist", [row.symbol for row in rows]))
        return super().upsert_snapshot_rows(run_id, rows)


class _JournalingFeatureRunRepository(FakeFeatureRunRepository):
    def __init__(self, journal: list):
        super().__init__()
        self._journal = journal

    def mark_completed(self, run_id, stats, warnings=()):
        self._journal.append(
            (
                "completed",
                stats.processed_symbols,
                stats.failed_symbols,
                stats.passed_symbols,
                tuple(warnings),
            )
        )
        return super().mark_completed(run_id, stats, warnings=warnings)


class _JournalingScanner(_BulkAwareScanner):
    def __init__(self, journal: list, results=None):
        super().__init__(results=results)
        self._journal = journal

    def scan_stock_multi(self, symbol, **kwargs):
        self._journal.append(("compute", symbol))
        return super().scan_stock_multi(symbol, **kwargs)


class TestChunkPipeline:
    def _run(
        self,
        symbols,
        *,
        chunk_size,
        cancel_after=None,
        cancel_on_progress=False,
        in_process=False,
    ):
        journal: list = []
        uow = FakeUnitOfWork(
            universe=FakeUniverseRepository(symbols),
            feature_runs=_JournalingFeatureRunRepository(journal),
            feature_store=_JournalingFeatureStoreRepository(journal),
        )
        progress = FakeProgressSink()
        scanner_results = {"C": {"error": "No data available"}}
        if in_process:
            scanner = _JournalingScanner(journal, results=scanner_results)
            runner_factory = serial_stock_scan_batch_runner
        else:
            scanner = _BulkAwareScanner(results=scanner_results)
            runner_factory = JournalingRunnerFactory(journal)
        cancel = (
            CancelAfterProgressToken(progress)
            if cancel_on_progress
            else FakeCancellationToken(cancel_after=cancel_after)
        )
        result = BuildDailyFeatureSnapshotUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runner_factory,
        ).execute(
            uow,
            _make_cmd(chunk_size=chunk_size, parallel_workers=2),
            progress,
            cancel,
        )
        return result, journal, progress

    @_PATCH_TRADING_DAY
    def test_cancel_raised_by_the_first_progress_event_stops_after_that_chunk(self, _mock_td):
        result, journal, progress = self._run(
            ["A", "B", "C", "D"], chunk_size=2, cancel_on_progress=True
        )

        assert journal == [
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("completed", 2, 0, 2, ("Cancelled by user",)),
        ]
        assert result.status == RunStatus.COMPLETED.value
        assert (result.processed_symbols, result.failed_symbols, result.row_count) == (2, 0, 2)
        assert result.warnings[-1] == "Cancelled by user"
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
        ]

    @_PATCH_TRADING_DAY
    def test_in_process_chunks_compute_only_when_collected(self, _mock_td):
        result, journal, progress = self._run(
            ["A", "B", "C", "D", "E", "F"], chunk_size=2, in_process=True
        )

        assert journal == [
            ("compute", "A"),
            ("compute", "B"),
            ("persist", ["A", "B"]),
            ("compute", "C"),
            ("compute", "D"),
            ("persist", ["D"]),
            ("compute", "E"),
            ("compute", "F"),
            ("persist", ["E", "F"]),
            ("completed", 5, 1, 5, ()),
        ]
        assert (result.processed_symbols, result.failed_symbols, result.row_count) == (6, 1, 5)
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
            (6, 5, 1),
            (6, 5, 1),
        ]

    @_PATCH_TRADING_DAY
    def test_next_chunk_is_submitted_before_the_pending_chunk_is_persisted(self, _mock_td):
        result, journal, progress = self._run(["A", "B", "C", "D", "E", "F"], chunk_size=2)

        assert journal == [
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("submit", ["E", "F"]),
            ("collect", ["C", "D"]),
            ("persist", ["D"]),
            ("collect", ["E", "F"]),
            ("persist", ["E", "F"]),
            ("completed", 5, 1, 5, ()),
        ]
        assert (result.processed_symbols, result.failed_symbols, result.row_count) == (6, 1, 5)
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
            (6, 5, 1),
            (6, 5, 1),
        ]

    @_PATCH_TRADING_DAY
    def test_cancellation_persists_the_pending_chunk_and_drops_the_submitted_one(
        self, _mock_td
    ):
        result, journal, progress = self._run(
            ["A", "B", "C", "D", "E", "F"], chunk_size=2, cancel_after=2
        )

        assert journal == [
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("submit", ["E", "F"]),
            ("collect", ["C", "D"]),
            ("persist", ["D"]),
            ("completed", 3, 1, 3, ("Cancelled by user",)),
        ]
        assert result.status == RunStatus.COMPLETED.value
        assert (result.processed_symbols, result.failed_symbols, result.row_count) == (4, 1, 3)
        assert result.warnings[-1] == "Cancelled by user"
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
        ]


class TestPersistedOpportunityStateSummary:
    @_PATCH_TRADING_DAY
    def test_persists_opportunity_state_summary_on_completed_run(self, _mock_td):
        from app.domain.scanning.opportunity_state import ActionState

        results = {
            "AAPL": {
                "composite_score": 88.0,
                "rating": "Strong Buy",
                "passes_template": True,
                "correction_survivor": True,
                "action_state": "setup_ready",
            },
            "MSFT": {
                "composite_score": 76.0,
                "rating": "Buy",
                "passes_template": True,
                "correction_survivor": True,
                "action_state": "watch",
            },
            "NVDA": {
                "composite_score": 60.0,
                "rating": "Watch",
                "passes_template": False,
                "correction_survivor": False,
                "action_state": "watch",
            },
            "BAD": {"error": "missing price data"},
        }
        uow, scanner = _make_uow(
            symbols=["AAPL", "MSFT", "NVDA", "BAD"],
            scanner_results=results,
        )
        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        run = uow.feature_runs.get_run(result.run_id)
        assert run.stats is not None
        summary = run.stats.opportunity_state_summary
        assert summary is not None
        assert summary.rows_total == 3
        assert summary.survivor_count == 2
        assert summary.action_state_counts[ActionState.SETUP_READY] == 1
        assert summary.action_state_counts[ActionState.WATCH] == 2
        assert summary.survivor_action_state_counts[ActionState.SETUP_READY] == 1
        assert summary.survivor_action_state_counts[ActionState.WATCH] == 1

    @_PATCH_TRADING_DAY
    def test_cancelled_run_summary_counts_only_committed_chunks(self, _mock_td):
        from app.domain.scanning.opportunity_state import ActionState

        results = {
            "AAPL": {
                "composite_score": 88.0,
                "rating": "Strong Buy",
                "passes_template": True,
                "correction_survivor": True,
                "action_state": "setup_ready",
            },
            "MSFT": {
                "composite_score": 76.0,
                "rating": "Buy",
                "passes_template": True,
                "correction_survivor": False,
                "action_state": "watch",
            },
            "NVDA": {
                "composite_score": 92.0,
                "rating": "Strong Buy",
                "passes_template": True,
                "correction_survivor": True,
                "action_state": "event_risk",
            },
            "GOOGL": {
                "composite_score": 81.0,
                "rating": "Buy",
                "passes_template": True,
                "correction_survivor": True,
                "action_state": "setup_ready",
            },
        }
        uow, scanner = _make_uow(
            symbols=["AAPL", "MSFT", "NVDA", "GOOGL"],
            scanner_results=results,
        )
        # Cancel after the first chunk (AAPL, MSFT) is persisted; NVDA/GOOGL
        # are in the dropped/unpersisted chunk and must stay out of the summary.
        class _CancelAfterFirstChunk:
            def __init__(self) -> None:
                self._checks = 0

            def is_cancelled(self) -> bool:
                self._checks += 1
                return self._checks >= 2

        use_case = BuildDailyFeatureSnapshotUseCase(scanner=scanner)
        result = use_case.execute(
            uow,
            _make_cmd(chunk_size=2),
            FakeProgressSink(),
            _CancelAfterFirstChunk(),
        )

        run = uow.feature_runs.get_run(result.run_id)
        assert run.stats is not None
        summary = run.stats.opportunity_state_summary
        assert summary is not None
        assert result.row_count == 2
        assert summary.rows_total == 2
        assert summary.survivor_count == 1
        assert summary.action_state_counts[ActionState.SETUP_READY] == 1
        assert summary.action_state_counts[ActionState.WATCH] == 1
        assert summary.action_state_counts[ActionState.EVENT_RISK] == 0

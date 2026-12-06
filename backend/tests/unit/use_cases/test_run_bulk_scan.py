"""Unit tests for RunBulkScanUseCase using in-memory fakes.

No DB, no Redis, no Celery — pure domain logic testing.
"""

from __future__ import annotations

from datetime import date
import time
from threading import Lock

import pytest

from app.domain.common.errors import EntityNotFoundError
from app.domain.relative_strength import BALANCED_RS_FORMULA_VERSION
from app.domain.scanning.models import ScanStatus
from app.domain.scanning.ports import (
    MarketRsResolution,
    SerialStockScanBatchRunner,
    serial_stock_scan_batch_runner,
)
from app.use_cases.scanning.run_bulk_scan import (
    RunBulkScanCommand,
    RunBulkScanUseCase,
)

from tests.unit.use_cases.conftest import (
    CancelAfterProgressToken,
    FakeCancellationToken,
    FakeProgressSink,
    FakeScan,
    FakeScanRepository,
    FakeScanResultRepository,
    FakeScanner,
    FakeStockDataProvider,
    FakeUnitOfWork,
    JournalingRunnerFactory,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_scan(
    scan_id: str = "test-scan-001",
    screener_types: list[str] | None = None,
    composite_method: str = "weighted_average",
) -> FakeScan:
    return FakeScan(
        scan_id=scan_id,
        screener_types=screener_types or ["minervini"],
        composite_method=composite_method,
    )


def _make_use_case(scanner: FakeScanner | None = None) -> RunBulkScanUseCase:
    return RunBulkScanUseCase(scanner=scanner or FakeScanner())


class _SpyDataProvider(FakeStockDataProvider):
    """FakeStockDataProvider that records keyword args passed to prepare_data_bulk."""

    def __init__(self):
        super().__init__()
        self.captured_bulk_kwargs: list[dict] = []

    def prepare_data_bulk(self, symbols, requirements, **kwargs):
        self.captured_bulk_kwargs.append(kwargs)
        return super().prepare_data_bulk(symbols, requirements, **kwargs)


class _BulkAwareScanner:
    """Minimal scanner that advertises merged-requirements support so the
    use case exercises the prepare_data_bulk path."""

    def get_merged_requirements(self, screener_names, criteria=None):
        return {"needs": "all"}

    def scan_stock_multi(self, symbol, screener_names, **_):
        return {
            "composite_score": 80.0,
            "rating": "Buy",
            "passes_template": True,
            "current_price": 100.0,
        }


class _BulkAwareFakeScanner(FakeScanner):
    def get_merged_requirements(self, screener_names, criteria=None):
        return {"needs": "price+fundamentals"}


class _RecordingRunnerFactory:
    """Stands in for the compute pool and records the batches it is given."""

    def __init__(self):
        self.opened_with: list[int] = []
        self.batches: list[list[str]] = []
        self.closed = 0

    def __call__(self, scanner, processes):
        self.opened_with.append(processes)
        factory = self
        serial = SerialStockScanBatchRunner(scanner)

        class _Runner:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                factory.closed += 1

            def submit_batch(self, calls):
                factory.batches.append([call.symbol for call in calls])
                return serial.submit_batch(calls)

        return _Runner()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRunBulkScanHappyPath:
    """The normal completion path."""

    def test_scans_all_symbols_and_completes(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        scanner = FakeScanner()
        uc = _make_use_case(scanner)
        progress = FakeProgressSink()
        cancel = FakeCancellationToken()

        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["AAPL", "MSFT", "GOOG"],
            chunk_size=2,
        )

        result = uc.execute(uow, cmd, progress, cancel)

        assert result.status == ScanStatus.COMPLETED.value
        assert result.total_scanned == 3
        assert result.passed == 3
        assert result.failed == 0
        assert result.scan_id == "s1"

    def test_scanner_called_with_correct_params(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan(
            "s1",
            screener_types=["minervini", "canslim"],
            composite_method="maximum",
        )
        uow = FakeUnitOfWork(scans=scan_repo)
        scanner = FakeScanner()
        uc = _make_use_case(scanner)

        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["AAPL"],
            criteria={"include_vcp": True},
        )
        uc.execute(uow, cmd, FakeProgressSink(), FakeCancellationToken())

        assert scanner.calls == ["AAPL"]

    def test_results_persisted_per_chunk(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        uc = _make_use_case()
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["A", "B", "C", "D", "E"],
            chunk_size=2,
        )
        uc.execute(uow, cmd, FakeProgressSink(), FakeCancellationToken())

        # 5 symbols -> 3 chunks (2+2+1) -> 5 results persisted
        assert result_repo.count_by_scan_id("s1") == 5

    def test_progress_events_emitted_per_chunk(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        uow = FakeUnitOfWork(scans=scan_repo)

        progress = FakeProgressSink()
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["A", "B", "C", "D", "E"],
            chunk_size=2,
        )
        _make_use_case().execute(uow, cmd, progress, FakeCancellationToken())

        # 3 chunks -> 3 progress events
        assert len(progress.events) == 3
        assert progress.events[-1].current == 5
        assert progress.events[-1].total == 5

    def test_uses_bulk_data_prep_when_scanner_supports_merged_requirements(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)
        data_provider = FakeStockDataProvider()

        class BulkAwareScanner:
            def __init__(self):
                self.calls = []
                self.requirements_calls = []

            def get_merged_requirements(self, screener_names, criteria=None):
                self.requirements_calls.append((tuple(screener_names), criteria))
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(
                self,
                symbol,
                screener_names,
                criteria=None,
                composite_method="weighted_average",
                pre_merged_requirements=None,
                pre_fetched_data=None,
            ):
                self.calls.append(
                    {
                        "symbol": symbol,
                        "pre_merged_requirements": pre_merged_requirements,
                        "pre_fetched_data": pre_fetched_data,
                    }
                )
                return {
                    "composite_score": 82.0,
                    "rating": "Buy",
                    "passes_template": True,
                    "current_price": 100.0,
                }

        scanner = BulkAwareScanner()
        uc = RunBulkScanUseCase(scanner=scanner, data_provider=data_provider)
        result = uc.execute(
            uow,
            RunBulkScanCommand(scan_id="s1", symbols=["AAPL", "MSFT"], chunk_size=2),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert data_provider.prepare_calls == ["AAPL", "MSFT"]
        assert scanner.requirements_calls == [(("minervini",), {})]
        assert len(scanner.calls) == 2
        assert all(
            call["pre_merged_requirements"] == {"needs": "price+fundamentals"}
            for call in scanner.calls
        )
        assert all(call["pre_fetched_data"] is not None for call in scanner.calls)

    def test_hydrates_prefetched_rows_once_per_market_from_canonical_reader(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)
        captured = {}

        class _Provider(FakeStockDataProvider):
            def _make_stock_data(self, symbol):
                data = super()._make_stock_data(symbol)
                data.market = "HK" if symbol.endswith(".HK") else "US"
                return data

        class _Scanner(_BulkAwareScanner):
            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                captured[symbol] = kwargs["pre_fetched_data"]
                return super().scan_stock_multi(symbol, screener_names, **kwargs)

        class _Reader:
            def __init__(self):
                self.calls = []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                rating = 87 if kwargs["market"] == "US" else 77
                return MarketRsResolution.canonical(
                    market=kwargs["market"],
                    as_of_date=date(2026, 4, 10),
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=42 if kwargs["market"] == "US" else 43,
                    universe_size=5000 if kwargs["market"] == "US" else 2500,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": rating,
                            "rs_rating_1m": rating - 2,
                            "rs_rating_3m": rating - 1,
                            "rs_rating_12m": rating + 1,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        reader = _Reader()
        result = RunBulkScanUseCase(
            scanner=_Scanner(),
            data_provider=_Provider(),
            market_rs_reader=reader,
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1", symbols=["AAPL", "0700.HK"], chunk_size=2
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert {(call["market"], call["symbols"]) for call in reader.calls} == {
            ("US", ("AAPL",)),
            ("HK", ("0700.HK",)),
        }
        assert all(call["as_of_date"] is None for call in reader.calls)
        assert captured["AAPL"].rs_source.ratings["rs_rating"] == 87
        assert captured["AAPL"].rs_source.audit_fields() == {
            "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
            "market_rs_run_id": 42,
            "rs_universe_size": 5000,
        }
        assert captured["0700.HK"].rs_source.ratings["rs_rating"] == 77

    @pytest.mark.parametrize("bulk_mode", ("partial", "failure"))
    def test_passes_pinned_market_rs_to_bulk_prefetch_fallbacks(
        self,
        bulk_mode,
    ):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan(
            "s1",
            screener_types=["minervini"],
        )
        uow = FakeUnitOfWork(scans=scan_repo)
        captured: dict[str, dict] = {}

        class _FallbackProvider(FakeStockDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                if bulk_mode == "failure":
                    raise RuntimeError("bulk unavailable")
                return {symbols[0]: self._make_stock_data(symbols[0])}

        class _Scanner(_BulkAwareFakeScanner):
            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                captured[symbol] = kwargs
                return super().scan_stock_multi(symbol, screener_names, **kwargs)

        class _Reader:
            def __init__(self):
                self.calls: list[dict] = []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                return MarketRsResolution.canonical(
                    market=kwargs["market"],
                    as_of_date=date(2026, 4, 10),
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=42,
                    universe_size=5000,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": 80,
                            "rs_rating_1m": 80,
                            "rs_rating_3m": 80,
                            "rs_rating_12m": 80,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        reader = _Reader()
        result = RunBulkScanUseCase(
            scanner=_Scanner(),
            data_provider=_FallbackProvider(),
            market_rs_reader=reader,
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAA", "BBB"],
                chunk_size=2,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert reader.calls[0]["symbols"] == ("AAA", "BBB")
        fallback_symbols = ("BBB",) if bulk_mode == "partial" else ("AAA", "BBB")
        for symbol in fallback_symbols:
            assert "pre_fetched_data" not in captured[symbol]
            assert captured[symbol]["market_rs_resolution"].run_id == 42

    def test_pins_market_rs_publication_across_scan_chunks(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        class _Reader:
            def __init__(self):
                self.calls: list[dict] = []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs["as_of_date"] is None and len(self.calls) > 1:
                    publication_date = date(2026, 4, 11)
                    run_id = 43
                else:
                    publication_date = date(2026, 4, 10)
                    run_id = 42
                return MarketRsResolution.canonical(
                    market=kwargs["market"],
                    as_of_date=publication_date,
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=run_id,
                    universe_size=5000,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": 80,
                            "rs_rating_1m": 80,
                            "rs_rating_3m": 80,
                            "rs_rating_12m": 80,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        reader = _Reader()
        result = RunBulkScanUseCase(
            scanner=_BulkAwareFakeScanner(),
            data_provider=FakeStockDataProvider(),
            market_rs_reader=reader,
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAA", "BBB", "CCC", "DDD"],
                chunk_size=2,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert [call["as_of_date"] for call in reader.calls] == [
            None,
            date(2026, 4, 10),
        ]
        assert [call["formula_version"] for call in reader.calls] == [
            None,
            BALANCED_RS_FORMULA_VERSION,
        ]

    def test_fails_if_pinned_market_rs_run_changes_between_chunks(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        class _Reader:
            def __init__(self):
                self.calls = 0

            def get(self, **kwargs):
                self.calls += 1
                return MarketRsResolution.canonical(
                    market=kwargs["market"],
                    as_of_date=date(2026, 4, 10),
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=41 + self.calls,
                    universe_size=5000,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": 80,
                            "rs_rating_1m": 80,
                            "rs_rating_3m": 80,
                            "rs_rating_12m": 80,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        with pytest.raises(RuntimeError, match="Market RS publication changed for US"):
            RunBulkScanUseCase(
                scanner=_BulkAwareFakeScanner(),
                data_provider=FakeStockDataProvider(),
                market_rs_reader=_Reader(),
            ).execute(
                uow,
                RunBulkScanCommand(
                    scan_id="s1",
                    symbols=["AAA", "BBB", "CCC", "DDD"],
                    chunk_size=2,
                ),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert scan_repo.scans["s1"].status == ScanStatus.FAILED.value
        # The first chunk was still pending when the second chunk's Market RS
        # read failed; only committed chunks count towards the resume checkpoint.
        assert uow.scan_results.count_by_scan_id("s1") == 0

    def test_cache_only_flag_propagates_to_bulk_data_fetch(self):
        """cache_only=True on the command must disable live-fetch fallback inside
        prepare_data_bulk. This is the teeth behind the API-level staleness gate:
        even if a scan slips past the 409, the data layer refuses to hit yfinance.
        """
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        data_provider = _SpyDataProvider()
        uc = RunBulkScanUseCase(scanner=_BulkAwareScanner(), data_provider=data_provider)

        uc.execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT"],
                chunk_size=10,
                cache_only=True,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert data_provider.captured_bulk_kwargs, "prepare_data_bulk was not invoked"
        call = data_provider.captured_bulk_kwargs[0]
        assert call["batch_only_prices"] is True
        assert call["batch_only_fundamentals"] is True
        # batch_only_* only stop the per-symbol fallback; this stops the bulk
        # read's provider fetch too (#451).
        assert call["cache_only"] is True

    def test_cache_only_skips_per_symbol_fallback_when_bulk_fetch_fails(self):
        """When prepare_data_bulk raises AND cache_only=True, the per-symbol
        scan path must NOT be invoked — otherwise the orchestrator would call
        prepare_data() which falls through to yfinance on cache miss, defeating
        the cache-only guarantee for manual scans.
        """
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        class FailingBulkProvider(_SpyDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                self.captured_bulk_kwargs.append(kwargs)
                raise RuntimeError("simulated bulk fetch failure")

        scan_calls: list[str] = []

        class TrackingScanner(_BulkAwareScanner):
            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                scan_calls.append(symbol)
                return super().scan_stock_multi(symbol, screener_names, **kwargs)

        data_provider = FailingBulkProvider()
        uc = RunBulkScanUseCase(scanner=TrackingScanner(), data_provider=data_provider)

        result = uc.execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT", "GOOG"],
                chunk_size=10,
                cache_only=True,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert data_provider.captured_bulk_kwargs, "bulk fetch was not attempted"
        assert scan_calls == [], (
            "scan_stock_multi must not be called when bulk fails in cache-only mode "
            "(per-symbol prepare_data would re-enter live yfinance fallback)"
        )
        assert result.failed == 3
        assert result.passed == 0

    def test_cache_only_skips_per_symbol_when_get_merged_requirements_raises(self):
        """When get_merged_requirements() raises, merged_requirements stays None
        and the bulk fetch block is never entered. The cache-only invariant must
        still hold — symbols must NOT flow through the per-symbol prepare_data()
        path which can still hit live yfinance/Finviz.
        """
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        scan_calls: list[str] = []
        bulk_calls: list[list[str]] = []

        class FailingMergeScanner:
            def get_merged_requirements(self, screener_names, criteria=None):
                raise RuntimeError("simulated merge failure")

            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                scan_calls.append(symbol)
                return {"composite_score": 0.0, "rating": "Buy", "passes_template": False}

        class TrackingProvider(_SpyDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                bulk_calls.append(list(symbols))
                return super().prepare_data_bulk(symbols, requirements, **kwargs)

        uc = RunBulkScanUseCase(scanner=FailingMergeScanner(), data_provider=TrackingProvider())
        result = uc.execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT"],
                chunk_size=10,
                cache_only=True,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert bulk_calls == [], "bulk fetch should be skipped when merged_requirements is None"
        assert scan_calls == [], (
            "scan_stock_multi must not be called when cache_only=True and bulk path was never attempted"
        )
        assert result.failed == 2
        assert result.passed == 0

    def test_bulk_fetch_failure_falls_back_to_per_symbol_when_not_cache_only(self):
        """When cache_only=False (default), bulk failure SHOULD fall back to
        per-symbol scanning — preserves legacy behavior for any non-manual caller.
        """
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        class FailingBulkProvider(_SpyDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                self.captured_bulk_kwargs.append(kwargs)
                raise RuntimeError("simulated bulk fetch failure")

        scan_calls: list[str] = []

        class TrackingScanner(_BulkAwareScanner):
            def scan_stock_multi(self, symbol, screener_names, **kwargs):
                scan_calls.append(symbol)
                return super().scan_stock_multi(symbol, screener_names, **kwargs)

        uc = RunBulkScanUseCase(scanner=TrackingScanner(), data_provider=FailingBulkProvider())
        uc.execute(
            uow,
            RunBulkScanCommand(scan_id="s1", symbols=["AAPL", "MSFT"], chunk_size=10),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert scan_calls == ["AAPL", "MSFT"]

    def test_cache_only_false_leaves_live_fetch_enabled(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1", screener_types=["minervini"])
        uow = FakeUnitOfWork(scans=scan_repo)

        data_provider = _SpyDataProvider()
        uc = RunBulkScanUseCase(scanner=_BulkAwareScanner(), data_provider=data_provider)
        uc.execute(
            uow,
            RunBulkScanCommand(scan_id="s1", symbols=["AAPL"]),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert data_provider.captured_bulk_kwargs[0]["batch_only_prices"] is False
        assert data_provider.captured_bulk_kwargs[0]["batch_only_fundamentals"] is False
        assert data_provider.captured_bulk_kwargs[0]["cache_only"] is False

    @pytest.mark.parametrize("parallel_workers", [1, 4])
    def test_parallel_workers_preserve_result_order_counts_and_progress(
        self, parallel_workers
    ):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)
        progress = FakeProgressSink()
        scanner = _BulkAwareFakeScanner(
            results={
                "AAPL": {
                    "composite_score": 90,
                    "rating": "Strong Buy",
                    "passes_template": True,
                },
                "MSFT": {
                    "composite_score": 65,
                    "rating": "Watch",
                    "passes_template": False,
                },
                "GOOG": {"error": "No data available"},
                "AMZN": {
                    "composite_score": 82,
                    "rating": "Buy",
                    "passes_template": True,
                },
            }
        )

        result = RunBulkScanUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT", "GOOG", "AMZN"],
                chunk_size=2,
                cache_only=True,
                parallel_workers=parallel_workers,
            ),
            progress,
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert result.total_scanned == 4
        assert result.passed == 2
        assert result.failed == 1
        assert [
            symbol for _scan_id, symbol, _result in result_repo._persisted_results
        ] == ["AAPL", "MSFT", "AMZN"]
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 1, 0),
            (4, 2, 1),
        ]

    @pytest.mark.parametrize("parallel_workers", [1, 4])
    def test_duplicate_symbols_are_accounted_per_input_position(
        self, parallel_workers
    ):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)
        progress = FakeProgressSink()

        class DuplicateAwareScanner:
            def __init__(self):
                self._lock = Lock()
                self._aapl_calls = 0

            def get_merged_requirements(self, screener_names, criteria=None):
                return {"needs": "price+fundamentals"}

            def scan_stock_multi(self, symbol, screener_names, **_):
                if symbol == "AAPL":
                    with self._lock:
                        self._aapl_calls += 1
                        call_number = self._aapl_calls
                    if parallel_workers > 1 and call_number == 1:
                        time.sleep(0.05)
                    if call_number == 2:
                        return {"error": "duplicate failed independently"}
                return {
                    "composite_score": 80,
                    "rating": "Buy",
                    "passes_template": True,
                }

        result = RunBulkScanUseCase(
            scanner=DuplicateAwareScanner(),
            data_provider=FakeStockDataProvider(),
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "aapl", "MSFT"],
                chunk_size=3,
                cache_only=True,
                parallel_workers=parallel_workers,
            ),
            progress,
            FakeCancellationToken(),
        )

        assert result.total_scanned == 3
        assert result.passed == 2
        assert result.failed == 1
        assert [
            symbol for _scan_id, symbol, _result in result_repo._persisted_results
        ] == ["AAPL", "MSFT"]
        assert [
            (event.current, event.passed, event.failed)
            for event in progress.events
        ] == [(3, 2, 1)]

    def test_parallel_workers_open_one_compute_runner_per_scan(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        runners = _RecordingRunnerFactory()

        RunBulkScanUseCase(
            scanner=_BulkAwareFakeScanner(),
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            FakeUnitOfWork(scans=scan_repo),
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT", "GOOG"],
                chunk_size=2,
                cache_only=True,
                parallel_workers=10,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.opened_with == [10]
        assert runners.closed == 1
        assert runners.batches == [["AAPL", "MSFT"], ["GOOG"]]

    def test_single_symbol_scan_computes_in_process(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        runners = _RecordingRunnerFactory()

        RunBulkScanUseCase(
            scanner=_BulkAwareFakeScanner(),
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            FakeUnitOfWork(scans=scan_repo),
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL"],
                cache_only=True,
                parallel_workers=4,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.opened_with == [1]

    def test_cache_only_symbols_missing_from_prefetch_never_reach_the_runner(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        runners = _RecordingRunnerFactory()

        class PartialPrefetchProvider(FakeStockDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                del requirements, kwargs
                return {symbols[0]: self.prepare_data(symbols[0], object())}

        result = RunBulkScanUseCase(
            scanner=_BulkAwareFakeScanner(),
            data_provider=PartialPrefetchProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            FakeUnitOfWork(scans=scan_repo),
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT"],
                chunk_size=2,
                cache_only=True,
                parallel_workers=4,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.batches == [["AAPL"]]
        assert result.total_scanned == 2
        assert result.failed == 1

    def test_parallel_workers_used_for_prefetched_cache_populating_scans(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        runners = _RecordingRunnerFactory()

        scanner = _BulkAwareFakeScanner()
        RunBulkScanUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            FakeUnitOfWork(scans=scan_repo),
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT"],
                chunk_size=2,
                cache_only=False,
                parallel_workers=4,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.batches == [["AAPL", "MSFT"]]
        assert sorted(scanner.calls) == ["AAPL", "MSFT"]

    def test_parallel_workers_ignored_for_partial_prefetch_cache_populating_scans(
        self,
    ):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        runners = _RecordingRunnerFactory()

        class PartialPrefetchProvider(FakeStockDataProvider):
            def prepare_data_bulk(self, symbols, requirements, **kwargs):
                del requirements, kwargs
                return {symbols[0]: self.prepare_data(symbols[0], object())}

        scanner = _BulkAwareFakeScanner()
        RunBulkScanUseCase(
            scanner=scanner,
            data_provider=PartialPrefetchProvider(),
            scan_batch_runner_factory=runners,
        ).execute(
            FakeUnitOfWork(scans=scan_repo),
            RunBulkScanCommand(
                scan_id="s1",
                symbols=["AAPL", "MSFT"],
                chunk_size=2,
                cache_only=False,
                parallel_workers=4,
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert runners.batches == []
        assert scanner.calls == ["AAPL", "MSFT"]

    def test_scan_status_transitions(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        uow = FakeUnitOfWork(scans=scan_repo)

        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL"])
        _make_use_case().execute(uow, cmd, FakeProgressSink(), FakeCancellationToken())

        # Should transition: running -> completed
        assert scan_repo.status_history == [
            ("s1", "running"),
            ("s1", "completed"),
        ]

    def test_scan_not_found_raises(self):
        uow = FakeUnitOfWork()

        cmd = RunBulkScanCommand(scan_id="nonexistent", symbols=["AAPL"])
        with pytest.raises(EntityNotFoundError):
            _make_use_case().execute(
                uow, cmd, FakeProgressSink(), FakeCancellationToken()
            )


class TestCancellation:
    """Cancellation token stops processing between chunks."""

    def test_cancellation_stops_after_first_chunk(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        # Cancel after 1 check (i.e. after the first chunk processes
        # and the second chunk's cancellation gate fires)
        cancel = FakeCancellationToken(cancel_after=1)
        scanner = FakeScanner()

        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["A", "B", "C", "D"],
            chunk_size=2,
        )
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), cancel
        )

        assert result.status == ScanStatus.CANCELLED.value
        # First chunk (A, B) processed; second chunk cancelled before processing
        assert result.total_scanned == 2
        assert len(scanner.calls) == 2

    def test_cancelled_scan_status_set(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        uow = FakeUnitOfWork(scans=scan_repo)

        cancel = FakeCancellationToken(cancel_after=1)
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["A", "B", "C", "D"],
            chunk_size=2,
        )
        _make_use_case().execute(uow, cmd, FakeProgressSink(), cancel)

        assert scan_repo.scans["s1"].status == ScanStatus.CANCELLED.value


class TestResume:
    """Checkpoint recovery skips already-processed symbols."""

    def test_resume_reuses_persisted_market_rs_run(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            (
                "s1",
                "AAA",
                {
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": 42,
                },
            )
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        class _Reader:
            def __init__(self):
                self.calls: list[dict] = []

            def get(self, **kwargs):
                self.calls.append(kwargs)
                return MarketRsResolution.canonical(
                    market=kwargs["market"],
                    as_of_date=date(2026, 4, 10),
                    formula_version=BALANCED_RS_FORMULA_VERSION,
                    run_id=42,
                    universe_size=5000,
                    ratings_by_symbol={
                        symbol: {
                            "rs_rating": 80,
                            "rs_rating_1m": 80,
                            "rs_rating_3m": 80,
                            "rs_rating_12m": 80,
                        }
                        for symbol in kwargs["symbols"]
                    },
                )

        reader = _Reader()
        result = RunBulkScanUseCase(
            scanner=_BulkAwareFakeScanner(),
            data_provider=FakeStockDataProvider(),
            market_rs_reader=reader,
        ).execute(
            uow,
            RunBulkScanCommand(scan_id="s1", symbols=["AAA", "BBB"]),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert result.status == ScanStatus.COMPLETED.value
        assert reader.calls[0]["formula_version"] == BALANCED_RS_FORMULA_VERSION
        assert reader.calls[0]["run_id"] == 42

    def test_resume_rejects_mixed_persisted_market_rs_runs(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            (
                "s1",
                symbol,
                {
                    "rs_formula_version": BALANCED_RS_FORMULA_VERSION,
                    "market_rs_run_id": run_id,
                },
            )
            for symbol, run_id in (("AAA", 42), ("BBB", 43))
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        class _Reader:
            def get(self, **_kwargs):
                raise AssertionError("mixed persisted runs must fail before reading RS")

        with pytest.raises(RuntimeError, match="persisted Market RS publications disagree"):
            RunBulkScanUseCase(
                scanner=_BulkAwareFakeScanner(),
                data_provider=FakeStockDataProvider(),
                market_rs_reader=_Reader(),
            ).execute(
                uow,
                RunBulkScanCommand(scan_id="s1", symbols=["AAA", "BBB", "CCC"]),
                FakeProgressSink(),
                FakeCancellationToken(),
            )

        assert scan_repo.scans["s1"].status == ScanStatus.FAILED.value

    def test_resume_skips_already_processed(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        # Pre-populate 2 existing results (simulating a previous partial run)
        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            ("s1", "AAPL", {}),
            ("s1", "MSFT", {}),
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        scanner = FakeScanner()
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["AAPL", "MSFT", "GOOG", "AMZN"],
            chunk_size=10,
            parallel_workers=4,
        )
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        # Only GOOG and AMZN should be scanned (first 2 skipped)
        assert scanner.calls == ["GOOG", "AMZN"]
        assert result.total_scanned == 4  # total including resumed
        assert result.status == ScanStatus.COMPLETED.value

    def test_resume_counts_prior_passes_from_persisted_rows(self):
        """A crash leaves passed_stocks unwritten; the persisted rows hold the truth."""
        scan_repo = FakeScanRepository()
        scan = _make_scan("s1")
        scan.passed_stocks = None
        scan_repo.scans["s1"] = scan

        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            ("s1", f"SYM{i}", {"passes_template": i < 5}) for i in range(10)
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        # Scanner returns 2 more passing symbols
        scanner = FakeScanner()
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=[f"SYM{i}" for i in range(12)],  # 10 done + 2 new
            chunk_size=50,
        )
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        # 5 from before + 2 new passes = 7
        assert result.passed == 7
        assert scan_repo.scans["s1"].passed_stocks == 7

    def test_resume_with_all_done_completes_immediately(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            ("s1", "AAPL", {}),
            ("s1", "MSFT", {}),
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        scanner = FakeScanner()
        cmd = RunBulkScanCommand(
            scan_id="s1",
            symbols=["AAPL", "MSFT"],
            chunk_size=10,
        )
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        assert scanner.calls == []
        assert result.status == ScanStatus.COMPLETED.value

    def test_resume_scans_only_symbols_without_a_persisted_row(self):
        """BBB errored last run, so it has no row; CCC after it does."""
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [
            ("s1", "AAA", {"passes_template": True}),
            ("s1", "CCC", {"passes_template": True}),
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)
        scanner = FakeScanner()
        progress = FakeProgressSink()

        result = _make_use_case(scanner).execute(
            uow,
            RunBulkScanCommand(scan_id="s1", symbols=["AAA", "BBB", "CCC", "DDD"]),
            progress,
            FakeCancellationToken(),
        )

        assert scanner.calls == ["BBB", "DDD"]
        assert sorted(symbol for _, symbol, _ in result_repo._persisted_results) == [
            "AAA", "BBB", "CCC", "DDD",
        ]
        assert (result.total_scanned, result.passed) == (4, 4)
        assert [(event.current, event.total) for event in progress.events] == [(4, 4)]

    def test_duplicate_input_symbols_are_scanned_once(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)
        scanner = FakeScanner()

        result = _make_use_case(scanner).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1", symbols=["AAA", "BBB", "aaa"], chunk_size=2
            ),
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert scanner.calls == ["AAA", "BBB"]
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == [
            "AAA", "BBB",
        ]
        assert (result.total_scanned, result.passed) == (2, 2)
        assert scan_repo.scans["s1"].total_stocks == 2

    def test_crash_then_resume_finishes_with_the_true_passed_count(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        not_passing = {
            "C": {
                "composite_score": 40.0,
                "rating": "Pass",
                "passes_template": False,
                "current_price": 10.0,
            }
        }
        cmd = RunBulkScanCommand(
            scan_id="s1", symbols=["A", "B", "C", "D", "E", "F"], chunk_size=2
        )

        class _WorkerLost(FakeProgressSink):
            def emit(self, event):
                raise RuntimeError("worker lost")

        with pytest.raises(RuntimeError, match="worker lost"):
            _make_use_case(FakeScanner(results=not_passing)).execute(
                FakeUnitOfWork(scans=scan_repo, scan_results=result_repo),
                cmd,
                _WorkerLost(),
                FakeCancellationToken(),
            )
        # The scan list reads passed_stocks; it covers the chunk already persisted.
        assert scan_repo.scans["s1"].passed_stocks == 2

        resumed_scanner = FakeScanner(results=not_passing)
        result = _make_use_case(resumed_scanner).execute(
            FakeUnitOfWork(scans=scan_repo, scan_results=result_repo),
            cmd,
            FakeProgressSink(),
            FakeCancellationToken(),
        )

        assert resumed_scanner.calls == ["C", "D", "E", "F"]
        assert result.passed == 5
        assert scan_repo.scans["s1"].passed_stocks == 5

    def test_cancel_issued_while_a_chunk_computes_is_honoured(self):
        """Per-chunk progress writes must not overwrite a user's cancel."""
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()

        class _CancelFromApiDuringC(FakeScanner):
            def scan_stock_multi(self, symbol, *args, **kwargs):
                if symbol == "C":
                    scan_repo.scans["s1"].status = ScanStatus.CANCELLED.value
                return super().scan_stock_multi(symbol, *args, **kwargs)

        class _ReadsScanStatus(FakeCancellationToken):
            def is_cancelled(self):
                return scan_repo.scans["s1"].status == ScanStatus.CANCELLED.value

        result = _make_use_case(_CancelFromApiDuringC()).execute(
            FakeUnitOfWork(scans=scan_repo, scan_results=result_repo),
            RunBulkScanCommand(
                scan_id="s1", symbols=["A", "B", "C", "D", "E", "F"], chunk_size=2
            ),
            FakeProgressSink(),
            _ReadsScanStatus(),
        )

        assert result.status == ScanStatus.CANCELLED.value
        assert scan_repo.scans["s1"].status == ScanStatus.CANCELLED.value
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == [
            "A", "B", "C", "D",
        ]


class TestErrorHandling:
    """Per-stock errors and fatal errors."""

    def test_per_stock_error_counted_as_failed(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        # MSFT returns an error result
        scanner = FakeScanner(
            results={
                "AAPL": {"composite_score": 80, "rating": "Buy", "passes_template": True},
                "MSFT": {"error": "No data available"},
                "GOOG": {"composite_score": 70, "rating": "Watch", "passes_template": False},
            }
        )

        uow = FakeUnitOfWork(scans=scan_repo)
        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL", "MSFT", "GOOG"])
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        assert result.passed == 1  # AAPL only
        assert result.failed == 1  # MSFT
        assert result.total_scanned == 3
        assert result.status == ScanStatus.COMPLETED.value

    def test_scanner_exception_counted_as_failed(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        class ExplodingScanner:
            calls = []

            def scan_stock_multi(
                self, symbol, screener_names, criteria=None, composite_method="weighted_average"
            ):
                self.calls.append(symbol)
                if symbol == "MSFT":
                    raise RuntimeError("boom")
                return {"composite_score": 80, "rating": "Buy", "passes_template": True}

        scanner = ExplodingScanner()
        uow = FakeUnitOfWork(scans=scan_repo)
        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL", "MSFT", "GOOG"])
        result = RunBulkScanUseCase(scanner=scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed == 1
        assert result.passed == 2
        assert result.status == ScanStatus.COMPLETED.value

    def test_insufficient_history_result_is_persisted_in_legacy_scan_results(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        scanner = FakeScanner(
            results={
                "AAPL": {
                    "composite_score": None,
                    "rating": "Insufficient Data",
                    "reason": "Insufficient price history",
                    "result_status": "insufficient_history",
                    "scan_mode": "ipo_weighted",
                    "is_scannable": False,
                    "rs_rating_1m": 50.0,
                    "adr_percent": 3.5,
                    "price_change_1d": 2.1,
                },
            }
        )

        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL"])
        result = _make_use_case(scanner).execute(
            uow, cmd, FakeProgressSink(), FakeCancellationToken()
        )

        assert result.failed == 0
        assert result.passed == 0
        assert result_repo.count_by_scan_id("s1") == 1
        _, symbol, persisted = result_repo._persisted_results[0]
        assert symbol == "AAPL"
        assert persisted["composite_score"] is None
        assert persisted["scan_mode"] == "ipo_weighted"
        assert persisted["is_scannable"] is False
        assert persisted["rs_rating_1m"] == 50.0
        assert persisted["adr_percent"] == 3.5
        assert persisted["price_change_1d"] == 2.1

    def test_fatal_error_marks_scan_failed(self):
        """A fatal error (e.g. commit failure) marks the scan as FAILED."""
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        # Simulate a fatal error during result persistence
        class ExplodingResultRepo(FakeScanResultRepository):
            def persist_orchestrator_results(self, scan_id, results):
                raise RuntimeError("disk full")

        uow = FakeUnitOfWork(
            scans=scan_repo,
            scan_results=ExplodingResultRepo(),
        )
        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL"])

        with pytest.raises(RuntimeError, match="disk full"):
            _make_use_case().execute(
                uow, cmd, FakeProgressSink(), FakeCancellationToken()
            )

        assert scan_repo.scans["s1"].status == ScanStatus.FAILED.value


class TestProgressEvents:
    """Progress event contents are accurate."""

    def test_progress_tracks_passed_and_failed(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")

        scanner = FakeScanner(
            results={
                "AAPL": {"composite_score": 80, "rating": "Buy", "passes_template": True},
                "MSFT": {"error": "No data"},
            }
        )
        progress = FakeProgressSink()
        uow = FakeUnitOfWork(scans=scan_repo)

        cmd = RunBulkScanCommand(scan_id="s1", symbols=["AAPL", "MSFT"], chunk_size=10)
        _make_use_case(scanner).execute(uow, cmd, progress, FakeCancellationToken())

        assert len(progress.events) == 1
        evt = progress.events[0]
        assert evt.current == 2
        assert evt.total == 2
        assert evt.passed == 1
        assert evt.failed == 1
        assert evt.throughput is not None

    def test_no_progress_events_on_empty_resume(self):
        scan_repo = FakeScanRepository()
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = FakeScanResultRepository()
        result_repo._persisted_results = [("s1", "A", {})]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)

        progress = FakeProgressSink()
        cmd = RunBulkScanCommand(scan_id="s1", symbols=["A"])
        _make_use_case().execute(uow, cmd, progress, FakeCancellationToken())

        # All symbols already processed -> no chunks -> no progress events
        assert len(progress.events) == 0


class TestInputValidation:
    """Command-level validation."""

    def test_chunk_size_zero_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be >= 1"):
            RunBulkScanCommand(scan_id="s1", symbols=["A"], chunk_size=0)

    def test_chunk_size_negative_raises(self):
        with pytest.raises(ValueError, match="chunk_size must be >= 1"):
            RunBulkScanCommand(scan_id="s1", symbols=["A"], chunk_size=-5)

    def test_parallel_workers_zero_raises(self):
        with pytest.raises(ValueError, match="parallel_workers must be >= 1"):
            RunBulkScanCommand(scan_id="s1", symbols=["A"], parallel_workers=0)


# ---------------------------------------------------------------------------
# Chunk pipeline: the parent persists chunk N while the pool computes N+1
# ---------------------------------------------------------------------------


class _JournalingScanResultRepository(FakeScanResultRepository):
    def __init__(self, journal: list):
        super().__init__()
        self._journal = journal

    def persist_orchestrator_results(self, scan_id, results):
        self._journal.append(("persist", [symbol for symbol, _ in results]))
        return super().persist_orchestrator_results(scan_id, results)


class _JournalingScanRepository(FakeScanRepository):
    def __init__(self, journal: list):
        super().__init__()
        self._journal = journal

    def update_status(self, scan_id, status, **fields):
        self._journal.append(("status", status))
        super().update_status(scan_id, status, **fields)


class _JournalingScanner(_BulkAwareFakeScanner):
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
        already_done=(),
        in_process=False,
    ):
        journal: list = []
        scan_repo = _JournalingScanRepository(journal)
        scan_repo.scans["s1"] = _make_scan("s1")
        result_repo = _JournalingScanResultRepository(journal)
        result_repo._persisted_results = [
            ("s1", symbol, {"passes_template": True}) for symbol in already_done
        ]
        uow = FakeUnitOfWork(scans=scan_repo, scan_results=result_repo)
        progress = FakeProgressSink()
        scanner_results = {"C": {"error": "No data available"}}
        if in_process:
            scanner = _JournalingScanner(journal, results=scanner_results)
            runner_factory = serial_stock_scan_batch_runner
        else:
            scanner = _BulkAwareFakeScanner(results=scanner_results)
            runner_factory = JournalingRunnerFactory(journal)
        cancel = (
            CancelAfterProgressToken(progress)
            if cancel_on_progress
            else FakeCancellationToken(cancel_after=cancel_after)
        )

        result = RunBulkScanUseCase(
            scanner=scanner,
            data_provider=FakeStockDataProvider(),
            scan_batch_runner_factory=runner_factory,
        ).execute(
            uow,
            RunBulkScanCommand(
                scan_id="s1",
                symbols=symbols,
                chunk_size=chunk_size,
                cache_only=True,
                parallel_workers=2,
            ),
            progress,
            cancel,
        )
        return result, journal, result_repo, scan_repo, progress

    def test_in_process_chunks_compute_only_when_collected(self):
        result, journal, result_repo, _, progress = self._run(
            ["A", "B", "C", "D", "E", "F"], chunk_size=2, in_process=True
        )

        assert journal == [
            ("status", ScanStatus.RUNNING.value),
            ("compute", "A"),
            ("compute", "B"),
            ("persist", ["A", "B"]),
            ("compute", "C"),
            ("compute", "D"),
            ("persist", ["D"]),
            ("compute", "E"),
            ("compute", "F"),
            ("persist", ["E", "F"]),
            ("status", ScanStatus.COMPLETED.value),
        ]
        assert (result.total_scanned, result.passed, result.failed) == (6, 5, 1)
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == [
            "A", "B", "D", "E", "F",
        ]
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
            (6, 5, 1),
        ]

    def test_next_chunk_is_submitted_before_the_pending_chunk_is_persisted(self):
        result, journal, result_repo, _, progress = self._run(
            ["A", "B", "C", "D", "E", "F"], chunk_size=2
        )

        assert journal == [
            ("status", ScanStatus.RUNNING.value),
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("submit", ["E", "F"]),
            ("collect", ["C", "D"]),
            ("persist", ["D"]),
            ("collect", ["E", "F"]),
            ("persist", ["E", "F"]),
            ("status", ScanStatus.COMPLETED.value),
        ]
        assert result.status == ScanStatus.COMPLETED.value
        assert (result.total_scanned, result.passed, result.failed) == (6, 5, 1)
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == [
            "A", "B", "D", "E", "F",
        ]
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
            (6, 5, 1),
        ]

    def test_cancellation_persists_the_pending_chunk_and_drops_the_submitted_one(self):
        result, journal, result_repo, scan_repo, progress = self._run(
            ["A", "B", "C", "D", "E", "F"], chunk_size=2, cancel_after=2
        )

        assert journal == [
            ("status", ScanStatus.RUNNING.value),
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("submit", ["E", "F"]),
            ("collect", ["C", "D"]),
            ("persist", ["D"]),
            ("status", ScanStatus.CANCELLED.value),
        ]
        assert result.status == ScanStatus.CANCELLED.value
        assert (result.total_scanned, result.passed, result.failed) == (4, 3, 1)
        assert scan_repo.scans["s1"].passed_stocks == 3
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == ["A", "B", "D"]
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
            (4, 3, 1),
        ]

    def test_cancel_raised_by_the_first_progress_event_stops_after_that_chunk(self):
        result, journal, result_repo, scan_repo, progress = self._run(
            ["A", "B", "C", "D"], chunk_size=2, cancel_on_progress=True
        )

        assert journal == [
            ("status", ScanStatus.RUNNING.value),
            ("submit", ["A", "B"]),
            ("submit", ["C", "D"]),
            ("collect", ["A", "B"]),
            ("persist", ["A", "B"]),
            ("status", ScanStatus.CANCELLED.value),
        ]
        assert result.status == ScanStatus.CANCELLED.value
        assert (result.total_scanned, result.passed, result.failed) == (2, 2, 0)
        assert scan_repo.scans["s1"].passed_stocks == 2
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == ["A", "B"]
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (2, 2, 0),
        ]

    def test_resume_pipelines_only_the_remaining_chunks(self):
        result, journal, result_repo, scan_repo, progress = self._run(
            ["A", "B", "C", "D", "E", "F"],
            chunk_size=2,
            already_done=("A", "B"),
        )

        assert [entry for entry in journal if entry[0] == "submit"] == [
            ("submit", ["C", "D"]),
            ("submit", ["E", "F"]),
        ]
        assert [symbol for _, symbol, _ in result_repo._persisted_results] == [
            "A", "B", "D", "E", "F",
        ]
        assert (result.total_scanned, result.passed, result.failed) == (6, 5, 1)
        assert scan_repo.scans["s1"].passed_stocks == 5
        assert [(event.current, event.passed, event.failed) for event in progress.events] == [
            (4, 3, 1),
            (6, 5, 1),
        ]

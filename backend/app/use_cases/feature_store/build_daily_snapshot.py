"""BuildDailyFeatureSnapshotUseCase — builds a complete feature snapshot for a trading day.

This use case contains the business rules for building a daily feature
snapshot:
  1. Validate as_of_date is a trading day for the requested market
  2. Start a feature run (status=RUNNING)
  3. Resolve universe of active symbols and save snapshot
  4. Submit each chunk to the batch runner; while it computes, collect the
     previous chunk, set its rows' industry group fields, upsert the rows
     (checkpoint) and report progress; cancellation is checked before the
     first chunk and after each upserted chunk except the last, dropping a
     chunk already submitted
  5. Mark run COMPLETED with stats
  6. Delegate DQ evaluation and publish/quarantine to PublishFeatureRunUseCase
  7. Emit completion ProgressEvent

The use case depends ONLY on domain ports — never on SQLAlchemy, Celery,
Redis, or any other infrastructure.

Zero Celery imports.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Callable, Iterator, Mapping, Protocol, Sequence

from app.domain.common.errors import ValidationError
from app.domain.common.uow import UnitOfWork
from app.domain.feature_store.bootstrap_coverage import normalize_bootstrap_gate_report
from app.domain.feature_store.models import (
    RATING_TO_INT,
    FeatureRowWrite,
    RunStats,
    RunStatus,
    RunType,
)
from app.domain.feature_store.quality import DQThresholds
from app.domain.providers.price_symbol_support import split_supported_price_symbols
from app.domain.scanning.materialization import (
    with_opportunity_state_materialization,
)
from app.domain.scanning.models import ProgressEvent
from app.domain.scanning.opportunity_state.model import OPPORTUNITY_PROJECTION_KEYS
from app.domain.scanning.opportunity_summary import OpportunityStateSummaryAccumulator
from app.domain.scanning.ports import (
    CancellationToken,
    MarketRsReader,
    MarketRsResolution,
    PendingScanBatch,
    ProgressSink,
    SerialStockScanBatchRunner,
    StockDataProvider,
    StockScanBatchRunner,
    StockScanBatchRunnerFactory,
    StockScanCall,
    StockScanner,
    StockScanOutcome,
    serial_stock_scan_batch_runner,
)
from app.domain.scanning.signature import (
    build_scan_signature_payload,
    hash_scan_signature,
    hash_universe_symbols,
)
from app.use_cases.feature_store.publish_run import (
    PublishFeatureRunUseCase,
    PublishRunCommand,
)

logger = logging.getLogger(__name__)

MAX_FAILURE_DIAGNOSTIC_SAMPLES = 50


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_us_trading_day(dt: date) -> bool:
    """Compatibility hook for tests that construct the use case without wiring."""
    raise ValidationError(f"No market calendar configured for US on {dt}")


def _chunked(seq: Sequence[str], size: int) -> Iterator[list[str]]:
    """Yield successive chunks of *size* from *seq*."""
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])


def _map_orchestrator_to_feature_row(
    symbol: str,
    as_of_date: date,
    result_dict: dict,
) -> FeatureRowWrite:
    """Map ScanOrchestrator dict output to a FeatureRowWrite domain object.

    Pure function — no I/O, fully deterministic.

    Stores the full ``result_dict`` as details so that JSON paths like
    ``$.rs_rating`` and ``$.minervini_score`` resolve correctly in the
    feature store query builder.
    """
    rating = result_dict.get("rating")
    if rating == "Insufficient Data":
        overall_rating = None
    elif rating is None:
        overall_rating = None
    else:
        overall_rating = RATING_TO_INT.get(rating, RATING_TO_INT["Watch"])

    return FeatureRowWrite(
        symbol=symbol,
        as_of_date=as_of_date,
        composite_score=result_dict.get("composite_score"),
        overall_rating=overall_rating,
        passes_count=result_dict.get("screeners_passed"),
        details=result_dict,
    )


def _resolve_result_status(result_dict: object) -> str:
    """Normalize legacy and new scanner payloads into snapshot persistence states."""
    if not isinstance(result_dict, dict):
        return "error"

    explicit_status = result_dict.get("result_status")
    if explicit_status in {"ok", "insufficient_history", "error"}:
        return explicit_status

    if "error" in result_dict:
        return "error"

    if result_dict.get("rating") == "Insufficient Data":
        return "insufficient_history"

    return "ok"


def _extract_data_errors(result: object) -> dict[str, str]:
    """Extract scanner data errors from a result payload."""
    if not isinstance(result, dict):
        return {}

    details = result.get("details")
    if not isinstance(details, dict):
        return {}

    data_errors = details.get("data_errors")
    if not isinstance(data_errors, dict):
        return {}

    return {str(key): str(value) for key, value in data_errors.items()}


def _format_exception(exc: Exception) -> str:
    """Format an exception for bounded per-symbol diagnostics."""
    return f"{exc.__class__.__name__}: {exc}"


def _assert_chunk_opportunity_projections(rows: Sequence[FeatureRowWrite]) -> None:
    """Refuse to checkpoint non-error rows missing materialized policy fields."""
    omissions: list[str] = []
    for row in rows:
        details = row.details
        present = set(details) if isinstance(details, Mapping) else set()
        missing = sorted(set(OPPORTUNITY_PROJECTION_KEYS) - present)
        if missing:
            omissions.append(f"{row.symbol}: {', '.join(missing)}")
    if omissions:
        raise RuntimeError(
            "Non-error snapshot rows are missing the opportunity projection: "
            + "; ".join(omissions)
        )


def _serialize_universe_definition(universe_def: object) -> dict[str, object]:
    """Best-effort JSON-safe snapshot of the requested universe definition."""
    model_dump = getattr(universe_def, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")

    result: dict[str, object] = {}
    for key in (
        "type",
        "market",
        "mic",
        "exchange",
        "index",
        "listing_tier",
        "symbols",
        "allow_inactive_symbols",
    ):
        value = getattr(universe_def, key, None)
        if value is None:
            continue
        result[key] = getattr(value, "value", value)
    return result


# ── Command (input) ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class BuildDailySnapshotCommand:
    """Immutable value object describing the snapshot to build.

    ``parallel_workers`` is how many processes may compute a chunk's scan
    results. Only chunks that cannot trigger per-symbol provider fetches
    (cache-only, or fully prefetched) are spread across them.
    """

    as_of_date: date
    screener_names: list[str]
    universe_def: object  # UniverseSpec or similar
    criteria: dict = field(default_factory=dict)
    composite_method: str = "weighted_average"
    chunk_size: int = 50
    correlation_id: str | None = None
    code_version: str | None = None
    exclude_unsupported_price_symbols: bool = False
    batch_only_prices: bool = False
    batch_only_fundamentals: bool = False
    require_bulk_prefetch: bool = False
    parallel_workers: int = 1
    static_chunk_size: int | None = None
    bootstrap_cache_only_if_covered: bool = False
    bootstrap_coverage_report: dict | None = None
    publish_pointer_key: str = "latest_published"
    market: str = "US"
    skip_group_metadata_enrichment: bool = False

    # DQ thresholds (overridable per-invocation)
    dq_thresholds: DQThresholds = field(default_factory=DQThresholds)

    def __post_init__(self) -> None:
        normalized_market = (self.market or "US").strip().upper()
        object.__setattr__(self, "market", normalized_market)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.parallel_workers < 1:
            raise ValueError("parallel_workers must be >= 1")
        if self.static_chunk_size is not None and self.static_chunk_size < 1:
            raise ValueError("static_chunk_size must be >= 1 when provided")


# ── Result (output) ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class BuildDailySnapshotResult:
    """What the use case returns to the caller."""

    run_id: int
    status: str  # published | quarantined | failed
    total_symbols: int
    processed_symbols: int
    failed_symbols: int
    skipped_symbols: int
    dq_passed: bool
    warnings: tuple[str, ...]
    row_count: int
    duration_seconds: float
    failure_diagnostics: dict[str, object] = field(default_factory=dict)
    # Enrichment stats when rows were written with their group fields;
    # None leaves the run to post-publish enrichment.
    group_metadata: dict[str, object] | None = None


@dataclass
class FailureDiagnosticsCollector:
    """Bounded collection of per-symbol scan failure diagnostics."""

    reason_counts: Counter[str] = field(default_factory=Counter)
    samples: list[dict[str, object]] = field(default_factory=list)
    sample_limit: int = MAX_FAILURE_DIAGNOSTIC_SAMPLES

    def record(
        self,
        *,
        symbol: str,
        reason: str,
        error: str | None = None,
        data_errors: dict[str, str] | None = None,
    ) -> None:
        self.reason_counts[reason] += 1
        if len(self.samples) >= self.sample_limit:
            return
        self.samples.append(
            {
                "symbol": symbol,
                "reason": reason,
                "error": error,
                "data_errors": data_errors or {},
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "reason_counts": dict(self.reason_counts),
            "samples": list(self.samples),
            "sample_limit": self.sample_limit,
        }


class BootstrapCacheCoverageInsufficient(RuntimeError):
    """Raised when bootstrap scan must wait for cache coverage before scanning."""

    def __init__(self, market: str, coverage_report: dict) -> None:
        self.market = market
        self.coverage_report = dict(coverage_report)
        price_ratio = float(self.coverage_report.get("price_coverage_ratio") or 0.0)
        fundamentals_ratio = float(
            self.coverage_report.get("fundamentals_coverage_ratio") or 0.0
        )
        super().__init__(
            "bootstrap cache coverage insufficient for "
            f"{market}: price={price_ratio:.3f}, fundamentals={fundamentals_ratio:.3f}"
        )


@dataclass
class _SnapshotRunProgress:
    """Mutable counters shared with best-effort failure handling."""

    attempted_symbols: int = 0
    failed_symbols: int = 0
    passed_symbols: int = 0


class MarketCalendarPort(Protocol):
    def is_trading_day(self, market: str, day: date | None = None) -> bool:
        ...


BootstrapCoverageEvaluator = Callable[..., Mapping[str, object]]


class SnapshotGroupMetadata(Protocol):
    def apply(
        self,
        symbol: str,
        details: Mapping[str, object] | None,
    ) -> dict | None:
        """``details`` with the row's group fields, or None when unchanged."""
        ...

    def stats(self) -> dict[str, object]:
        ...


class SnapshotGroupMetadataLoader(Protocol):
    def load_for_snapshot(
        self,
        *,
        feature_run_id: int,
        ranking_date: date,
    ) -> SnapshotGroupMetadata | None:
        """None while the run's group ranks cannot be read yet."""
        ...


# ── Use Case ─────────────────────────────────────────────────────────────


class BuildDailyFeatureSnapshotUseCase:
    """Build a complete feature snapshot for a trading day.

    The constructor accepts infrastructure collaborators through ports.
    ``execute()`` receives a fresh UoW per invocation.
    """

    def __init__(
        self,
        scanner: StockScanner,
        data_provider: StockDataProvider | None = None,
        market_calendar: MarketCalendarPort | None = None,
        market_rs_reader: MarketRsReader | None = None,
        bootstrap_coverage_evaluator: BootstrapCoverageEvaluator | None = None,
        scan_batch_runner_factory: StockScanBatchRunnerFactory = (
            serial_stock_scan_batch_runner
        ),
        group_metadata_loader: SnapshotGroupMetadataLoader | None = None,
    ) -> None:
        self._scanner = scanner
        self._data_provider = data_provider
        self._market_calendar = market_calendar
        self._market_rs_reader = market_rs_reader
        self._bootstrap_coverage_evaluator = bootstrap_coverage_evaluator
        self._scan_batch_runner_factory = scan_batch_runner_factory
        self._group_metadata_loader = group_metadata_loader

    def execute(
        self,
        uow: UnitOfWork,
        cmd: BuildDailySnapshotCommand,
        progress: ProgressSink,
        cancel: CancellationToken,
    ) -> BuildDailySnapshotResult:
        """Run the full snapshot build lifecycle inside a single UoW."""
        # ── Validate trading day ────────────────────────────────
        if self._market_calendar is not None:
            is_trading_day = self._market_calendar.is_trading_day(cmd.market, cmd.as_of_date)
        elif cmd.market == "US":
            is_trading_day = _is_us_trading_day(cmd.as_of_date)
        else:
            raise ValidationError(f"No market calendar configured for {cmd.market}")
        if not is_trading_day:
            raise ValidationError(
                f"as_of_date {cmd.as_of_date} is not a {cmd.market} trading day"
            )

        with uow:
            symbols = uow.universe.resolve_symbols(cmd.universe_def)
            if not symbols:
                raise ValidationError("Universe resolved to zero symbols")
            run_warnings: list[str] = []
            skipped_symbols: list[str] = []
            bootstrap_gate_report: dict | None = None
            if cmd.bootstrap_cache_only_if_covered:
                supported_symbols, unsupported_symbols = split_supported_price_symbols(symbols)
                bootstrap_gate_report = dict(cmd.bootstrap_coverage_report or {})
                if not bootstrap_gate_report and supported_symbols:
                    if self._bootstrap_coverage_evaluator is None:
                        raise RuntimeError(
                            "Bootstrap cache-only coverage gate requires an evaluator "
                            "or bootstrap_coverage_report"
                        )
                    session = getattr(uow, "session", None)
                    if session is None:
                        raise RuntimeError(
                            "Bootstrap cache-only coverage gate requires a persistence session "
                            "or bootstrap_coverage_report"
                        )
                    bootstrap_gate_report = dict(
                        self._bootstrap_coverage_evaluator(
                            session,
                            market=cmd.market,
                            symbols=supported_symbols,
                            as_of_date=cmd.as_of_date,
                        )
                    )
                elif not bootstrap_gate_report:
                    bootstrap_gate_report = {"eligible": False}
                bootstrap_gate_report = normalize_bootstrap_gate_report(
                    market=cmd.market,
                    report=bootstrap_gate_report,
                    unsupported_symbols=unsupported_symbols,
                )
                eligible = bool(bootstrap_gate_report.get("eligible"))
                if eligible:
                    if not supported_symbols:
                        raise ValidationError(
                            "Universe resolved to zero symbols after excluding unsupported Yahoo price symbols"
                        )
                    cmd = replace(
                        cmd,
                        exclude_unsupported_price_symbols=True,
                        batch_only_prices=True,
                        batch_only_fundamentals=True,
                        require_bulk_prefetch=True,
                    )
                    symbols = supported_symbols
                    skipped_symbols = unsupported_symbols
                    if skipped_symbols:
                        run_warnings.append(
                            "Skipped unsupported Yahoo price symbols in bootstrap cache-only snapshot: "
                            f"{len(skipped_symbols)}"
                        )
                else:
                    raise BootstrapCacheCoverageInsufficient(
                        cmd.market,
                        bootstrap_gate_report,
                    )
            elif cmd.exclude_unsupported_price_symbols:
                symbols, skipped_symbols = split_supported_price_symbols(symbols)
                if skipped_symbols:
                    run_warnings.append(
                        "Skipped unsupported Yahoo price symbols in static daily snapshot: "
                        f"{len(skipped_symbols)}"
                    )
                    logger.info(
                        "Run will skip %d unsupported Yahoo price symbols before hashing: %s",
                        len(skipped_symbols),
                        ", ".join(skipped_symbols[:10]),
                    )
                if not symbols:
                    raise ValidationError(
                        "Universe resolved to zero symbols after excluding unsupported Yahoo price symbols"
                    )
            total = len(symbols)

            rs_resolution: MarketRsResolution | None = None
            if self._market_rs_reader is not None:
                rs_resolution = self._market_rs_reader.get(
                    market=cmd.market,
                    symbols=tuple(symbols),
                    as_of_date=cmd.as_of_date,
                )

            signature_payload = build_scan_signature_payload(
                universe_type=getattr(cmd.universe_def, "type", "all"),
                screeners=cmd.screener_names,
                composite_method=cmd.composite_method,
                criteria=cmd.criteria,
            )
            run_config = with_opportunity_state_materialization({
                **signature_payload,
                "signature": signature_payload,
                "universe": _serialize_universe_definition(cmd.universe_def),
                "market": cmd.market,
                "publish_pointer_key": cmd.publish_pointer_key,
            })
            if bootstrap_gate_report is not None:
                run_config["bootstrap_cache_only_gate"] = bootstrap_gate_report
            if rs_resolution is not None:
                run_config.update(
                    {
                        "rs_formula_version": rs_resolution.formula_version,
                        "market_rs_run_id": rs_resolution.run_id,
                        "rs_as_of_date": (
                            rs_resolution.as_of_date.isoformat()
                            if rs_resolution.as_of_date is not None
                            else None
                        ),
                        "rs_universe_size": rs_resolution.universe_size,
                    }
                )

            # Start run BEFORE the try-except so run_id is available
            # for best-effort error handling.
            run = uow.feature_runs.start_run(
                as_of_date=cmd.as_of_date,
                run_type=RunType.DAILY_SNAPSHOT,
                code_version=cmd.code_version,
                universe_hash=hash_universe_symbols(symbols),
                input_hash=hash_scan_signature(signature_payload),
                config_json=run_config,
                correlation_id=cmd.correlation_id,
            )
            run_id = run.id
            uow.commit()
            logger.info(
                "Started feature run %d for %s", run_id, cmd.as_of_date
            )
            run_started_at = time.monotonic()
            progress_state = _SnapshotRunProgress()

            try:
                with self._scan_batch_runner_factory(
                    self._scanner,
                    cmd.parallel_workers if len(symbols) > 1 else 1,
                ) as compute_runner:
                    return self._run(
                        uow,
                        run_id,
                        cmd,
                        progress,
                        cancel,
                        symbols,
                        tuple(run_warnings),
                        len(skipped_symbols),
                        progress_state,
                        rs_resolution,
                        compute_runner,
                    )
            except Exception as exc:
                logger.exception("Feature run %d failed", run_id)
                try:
                    uow.rollback()
                    current_run = uow.feature_runs.get_run(run_id)
                    if current_run.status == RunStatus.RUNNING:
                        attempted_symbols = min(
                            progress_state.attempted_symbols,
                            total,
                        )
                        failed_symbols = min(
                            progress_state.failed_symbols,
                            attempted_symbols,
                        )
                        stats = RunStats(
                            total_symbols=total,
                            processed_symbols=max(
                                attempted_symbols - failed_symbols,
                                0,
                            ),
                            failed_symbols=failed_symbols,
                            duration_seconds=round(
                                time.monotonic() - run_started_at,
                                2,
                            ),
                            passed_symbols=None,
                        )
                        uow.feature_runs.mark_failed(
                            run_id,
                            stats,
                            warnings=(
                                f"Snapshot build failed: {exc.__class__.__name__}: {exc}",
                            ),
                        )
                        uow.commit()
                except Exception:
                    logger.exception(
                        "Best-effort failure transition failed for feature run %d",
                        run_id,
                    )
                raise

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(
        self,
        uow: UnitOfWork,
        run_id: int,
        cmd: BuildDailySnapshotCommand,
        progress: ProgressSink,
        cancel: CancellationToken,
        symbols: list[str],
        run_warnings: tuple[str, ...],
        skipped_symbols: int,
        progress_state: _SnapshotRunProgress,
        rs_resolution: MarketRsResolution | None,
        compute_runner: StockScanBatchRunner,
    ) -> BuildDailySnapshotResult:
        start_time = time.monotonic()
        in_process_runner = SerialStockScanBatchRunner(self._scanner)
        failure_diagnostics = FailureDiagnosticsCollector()
        opportunity_summary_accumulator = OpportunityStateSummaryAccumulator()
        effective_chunk_size = (
            cmd.static_chunk_size
            if cmd.require_bulk_prefetch and cmd.static_chunk_size is not None
            else cmd.chunk_size
        )

        # ── 1. Resolve universe ─────────────────────────────────
        total = len(symbols)
        logger.info("Resolved %d symbols for run %d", total, run_id)

        # ── 2. Save universe snapshot ───────────────────────────
        uow.feature_store.save_run_universe_symbols(run_id, symbols)
        uow.commit()

        # Group ranks for the date are stored before the snapshot runs, so
        # rows are inserted with their group fields instead of rewritten
        # after publication.
        group_metadata = (
            self._group_metadata_loader.load_for_snapshot(
                feature_run_id=run_id,
                ranking_date=cmd.as_of_date,
            )
            if self._group_metadata_loader is not None
            and not cmd.skip_group_metadata_enrichment
            else None
        )

        # ── 3. Scan symbols in chunks ───────────────────────────
        merged_requirements = None
        bulk_prefetch_enabled = self._data_provider is not None

        if cmd.require_bulk_prefetch and not bulk_prefetch_enabled:
            raise RuntimeError(
                "Static daily snapshot requires a bulk-capable data provider"
            )

        if bulk_prefetch_enabled:
            get_requirements = getattr(self._scanner, "get_merged_requirements", None)
            if callable(get_requirements):
                try:
                    merged_requirements = get_requirements(
                        cmd.screener_names,
                        cmd.criteria,
                    )
                    logger.info(
                        "Run %d: pre-merged data requirements for batch processing",
                        run_id,
                    )
                except Exception as exc:
                    if cmd.require_bulk_prefetch:
                        raise RuntimeError(
                            "Static daily snapshot failed to prepare merged bulk requirements"
                        ) from exc
                    logger.warning(
                        "Run %d: failed to pre-merge data requirements; "
                        "falling back to per-symbol fetch",
                        run_id,
                        exc_info=True,
                    )
                    bulk_prefetch_enabled = False
            else:
                if cmd.require_bulk_prefetch:
                    raise RuntimeError(
                        "Static daily snapshot requires scanner bulk requirements support"
                    )
                bulk_prefetch_enabled = False

        def _scan_exception(
            sym: str,
            exc: BaseException,
        ) -> tuple[None, bool, dict[str, object]]:
            logger.debug(
                "Error scanning %s in run %d",
                sym,
                run_id,
                exc_info=exc,
            )
            return (
                None,
                False,
                {
                    "symbol": sym,
                    "reason": "scan_exception",
                    "error": _format_exception(exc),
                    "data_errors": {},
                },
            )

        def _interpret(
            sym: str,
            outcome: StockScanOutcome,
        ) -> tuple[FeatureRowWrite | None, bool, dict[str, object] | None]:
            if outcome.error is not None:
                return _scan_exception(sym, outcome.error)
            result = outcome.result
            try:
                result_status = _resolve_result_status(result)
                if isinstance(result, dict) and result and result_status != "error":
                    row = _map_orchestrator_to_feature_row(
                        sym, cmd.as_of_date, result
                    )
                    return row, bool(result.get("passes_template")), None
            except Exception as exc:
                return _scan_exception(sym, exc)
            error = None
            if isinstance(result, dict) and result.get("error") is not None:
                error = str(result.get("error"))
            return (
                None,
                False,
                {
                    "symbol": sym,
                    "reason": "scanner_error_result",
                    "error": error,
                    "data_errors": _extract_data_errors(result),
                },
            )

        def _finish(
            chunk: list[str],
            calls: list[StockScanCall | None],
            batch: PendingScanBatch,
        ) -> None:
            """Collect a submitted chunk, upsert it (the checkpoint), report progress."""
            chunk_rows: list[FeatureRowWrite] = []
            scan_outcomes = iter(batch())
            outcomes_by_symbol: dict[
                str,
                tuple[FeatureRowWrite | None, bool, dict[str, object] | None],
            ] = {}
            for symbol, call in zip(chunk, calls):
                sym = symbol.upper()
                if call is None:
                    outcomes_by_symbol[sym] = (
                        None,
                        False,
                        {
                            "symbol": sym,
                            "reason": "bulk_prefetch_missing",
                            "error": None,
                            "data_errors": {},
                        },
                    )
                else:
                    outcomes_by_symbol[sym] = _interpret(sym, next(scan_outcomes))

            for symbol in chunk:
                row, passed, diagnostic = outcomes_by_symbol.get(
                    symbol.upper(),
                    (None, False, None),
                )
                if row is not None:
                    if group_metadata is not None:
                        details = group_metadata.apply(row.symbol, row.details)
                        if details is not None:
                            row = replace(row, details=details)
                    chunk_rows.append(row)
                    if passed:
                        progress_state.passed_symbols += 1
                else:
                    if diagnostic is not None:
                        failure_diagnostics.record(**diagnostic)
                    progress_state.failed_symbols += 1
                progress_state.attempted_symbols += 1

            if chunk_rows:
                _assert_chunk_opportunity_projections(chunk_rows)
                uow.feature_store.upsert_snapshot_rows(run_id, chunk_rows)
            uow.commit()
            for row in chunk_rows:
                opportunity_summary_accumulator.record(row.symbol, row.details)

            elapsed = time.monotonic() - start_time
            throughput = (
                progress_state.attempted_symbols / elapsed if elapsed > 0 else 0.0
            )
            remaining = total - progress_state.attempted_symbols
            eta = remaining / throughput if throughput > 0 else None

            progress.emit(
                ProgressEvent(
                    current=progress_state.attempted_symbols,
                    total=total,
                    passed=progress_state.passed_symbols,
                    failed=progress_state.failed_symbols,
                    throughput=(
                        round(throughput, 2) if throughput > 0 else None
                    ),
                    eta_seconds=round(eta) if eta is not None else None,
                )
            )

        def _cancelled() -> BuildDailySnapshotResult:
            duration = time.monotonic() - start_time
            stats = RunStats(
                total_symbols=total,
                processed_symbols=(
                    progress_state.attempted_symbols
                    - progress_state.failed_symbols
                ),
                failed_symbols=progress_state.failed_symbols,
                duration_seconds=round(duration, 2),
                passed_symbols=progress_state.passed_symbols,
                opportunity_state_summary=opportunity_summary_accumulator.build(),
            )
            uow.feature_runs.mark_completed(
                run_id, stats, warnings=("Cancelled by user",)
            )
            uow.commit()
            logger.info(
                "Run %d cancelled at %d/%d",
                run_id,
                progress_state.attempted_symbols,
                total,
            )
            return BuildDailySnapshotResult(
                run_id=run_id,
                status=RunStatus.COMPLETED.value,
                total_symbols=total,
                processed_symbols=progress_state.attempted_symbols,
                failed_symbols=progress_state.failed_symbols,
                skipped_symbols=skipped_symbols,
                dq_passed=False,
                warnings=(*run_warnings, "Cancelled by user"),
                row_count=uow.feature_store.count_by_run_id(run_id),
                duration_seconds=round(duration, 2),
                failure_diagnostics=failure_diagnostics.to_dict(),
            )

        # 3a — Cancellation gate
        if cancel.is_cancelled():
            return _cancelled()

        # The chunk submitted last computes while the parent finishes the one
        # before it. Upserts stay in chunk order. A cancel drops the batch
        # submitted just before it: the runner's exit cancels its queued work
        # and waits for the part already dispatched to the workers.
        pending: tuple[list[str], list[StockScanCall | None], PendingScanBatch] | None = None
        for chunk in _chunked(symbols, effective_chunk_size):
            # 3b — Prefetch the chunk and submit it
            pre_fetched_data: dict[str, object] = {}
            cache_only_symbol_data = (
                cmd.batch_only_prices
                or cmd.batch_only_fundamentals
                or cmd.require_bulk_prefetch
            )
            if bulk_prefetch_enabled and merged_requirements is not None:
                try:
                    pre_fetched_data = self._data_provider.prepare_data_bulk(
                        [symbol.upper() for symbol in chunk],
                        merged_requirements,
                        allow_partial=True,
                        batch_only_prices=cmd.batch_only_prices,
                        batch_only_fundamentals=cmd.batch_only_fundamentals,
                    )
                except Exception as exc:
                    if cmd.require_bulk_prefetch:
                        raise RuntimeError(
                            "Cache-only snapshot bulk prefetch failed; refusing per-symbol fallback"
                        ) from exc
                    logger.warning(
                        "Run %d: bulk data fetch failed for chunk; "
                        "falling back to per-symbol fetch",
                        run_id,
                        exc_info=True,
                    )
                    bulk_prefetch_enabled = False
                    pre_fetched_data = {}

            if rs_resolution is not None:
                self._data_provider.apply_market_rs_resolution(
                    pre_fetched_data,
                    rs_resolution,
                )

            def _call_for(symbol: str) -> StockScanCall | None:
                sym = symbol.upper()
                if cache_only_symbol_data and sym not in pre_fetched_data:
                    return None
                scan_kwargs: dict[str, object] = {
                    "screener_names": cmd.screener_names,
                    "criteria": cmd.criteria,
                    "composite_method": cmd.composite_method,
                }
                if merged_requirements is not None:
                    scan_kwargs["pre_merged_requirements"] = merged_requirements
                # Prefetched data already carries the resolution; don't pickle
                # the universe-wide mapping into every worker batch.
                if rs_resolution is not None and sym not in pre_fetched_data:
                    scan_kwargs["market_rs_resolution"] = rs_resolution
                if sym in pre_fetched_data:
                    scan_kwargs["pre_fetched_data"] = pre_fetched_data[sym]
                return StockScanCall(symbol=sym, kwargs=scan_kwargs)

            calls = [_call_for(symbol) for symbol in chunk]
            prefetch_covers_chunk = bool(pre_fetched_data) and all(
                symbol.upper() in pre_fetched_data for symbol in chunk
            )
            # Symbols outside the prefetch fetch their own data (live
            # providers); keep those serial so they respect rate limits.
            runner = (
                compute_runner
                if cache_only_symbol_data or prefetch_covers_chunk
                else in_process_runner
            )
            submitted = (
                chunk,
                calls,
                runner.submit_batch([call for call in calls if call is not None]),
            )
            if pending is not None:
                _finish(*pending)
                if cancel.is_cancelled():
                    return _cancelled()
            pending = submitted

        if pending is not None:
            _finish(*pending)

        # ── 4. Mark completed ───────────────────────────────────
        duration = time.monotonic() - start_time
        stats = RunStats(
            total_symbols=total,
            processed_symbols=(
                progress_state.attempted_symbols - progress_state.failed_symbols
            ),
            failed_symbols=progress_state.failed_symbols,
            duration_seconds=round(duration, 2),
            passed_symbols=progress_state.passed_symbols,
            opportunity_state_summary=opportunity_summary_accumulator.build(),
        )
        uow.feature_runs.mark_completed(run_id, stats)
        uow.commit()
        logger.info(
            "Run %d completed: %d processed, %d failed, %.1fs",
            run_id,
            progress_state.attempted_symbols,
            progress_state.failed_symbols,
            duration,
        )

        # ── 5. Delegate DQ + publish to PublishFeatureRunUseCase ──
        actual_count = uow.feature_store.count_by_run_id(run_id)
        publish_cmd = PublishRunCommand(
            run_id=run_id,
            pointer_key=cmd.publish_pointer_key,
            dq_thresholds=cmd.dq_thresholds,
        )
        pub_result = PublishFeatureRunUseCase().execute(uow, publish_cmd)

        # ── 6. Completion progress ─────────────────────────────
        progress.emit(
            ProgressEvent(
                current=total,
                total=total,
                passed=progress_state.passed_symbols,
                failed=progress_state.failed_symbols,
            )
        )

        return BuildDailySnapshotResult(
            run_id=run_id,
            status=pub_result.status,
            total_symbols=total,
            processed_symbols=progress_state.attempted_symbols,
            failed_symbols=progress_state.failed_symbols,
            skipped_symbols=skipped_symbols,
            dq_passed=pub_result.dq_passed,
            warnings=(*run_warnings, *pub_result.warnings),
            row_count=actual_count,
            duration_seconds=round(duration, 2),
            failure_diagnostics=failure_diagnostics.to_dict(),
            group_metadata=(
                group_metadata.stats() if group_metadata is not None else None
            ),
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

__all__ = [
    "BootstrapCacheCoverageInsufficient",
    "BuildDailyFeatureSnapshotUseCase",
    "BuildDailySnapshotCommand",
    "BuildDailySnapshotResult",
]

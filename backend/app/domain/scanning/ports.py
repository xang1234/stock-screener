"""Ports (abstract interfaces) for the scanning domain.

These define WHAT the domain needs from the outside world without
specifying HOW it's provided.  Concrete implementations live in infra/.

Note: No infrastructure types (Session, Engine, Redis) appear here.
Repositories receive their session/connection through the UnitOfWork,
not through method parameters.
"""

from __future__ import annotations

import abc
import functools
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Callable, ContextManager, Mapping, Protocol, Sequence

from app.domain.relative_strength import (
    BALANCED_RS_FORMULA_VERSION,
    SCAN_ROW_RS_FIELDS,
)

from app.domain.common.query import PageSpec, SortSpec

from .filter_expression_model import FilterExpression, QuerySpec
from .models import (
    FilterOptions,
    ProgressEvent,
    ResolvedUniverse,
    ResultPage,
    ScanResultItemDomain,
)


# ---------------------------------------------------------------------------
# Repositories
# ---------------------------------------------------------------------------


def _parse_market_rs_run_id(raw_run_id: object) -> int | None:
    if raw_run_id is None:
        return None
    if isinstance(raw_run_id, bool):
        raise ValueError(f"Invalid market_rs_run_id: {raw_run_id!r}")
    if isinstance(raw_run_id, int):
        return raw_run_id
    if isinstance(raw_run_id, float):
        if raw_run_id.is_integer():
            return int(raw_run_id)
        raise ValueError(f"Non-integer market_rs_run_id: {raw_run_id!r}")
    text = str(raw_run_id).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            dec = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid market_rs_run_id: {raw_run_id!r}") from exc
        if not dec.is_finite() or dec != dec.to_integral_value():
            raise ValueError(f"Non-integer market_rs_run_id: {raw_run_id!r}")
        return int(dec)


@dataclass(frozen=True)
class ScanResultRsAudit:
    """Market RS publication identity persisted with one scan-result row."""

    symbol: str
    formula_version: str | None
    run_id: int | None

    @classmethod
    def from_payload(
        cls,
        symbol: str,
        payload: Mapping[str, object] | None,
    ) -> "ScanResultRsAudit":
        details = payload or {}
        formula_version = str(details.get("rs_formula_version") or "").strip()
        run_id = _parse_market_rs_run_id(details.get("market_rs_run_id"))
        return cls(
            symbol=str(symbol).strip().upper(),
            formula_version=formula_version or None,
            run_id=run_id,
        )


class ScanRepository(abc.ABC):
    """Persist and retrieve scan metadata."""

    @abc.abstractmethod
    def create(self, *, scan_id: str, **fields) -> object:
        ...

    @abc.abstractmethod
    def get_by_scan_id(self, scan_id: str) -> object | None:
        ...

    @abc.abstractmethod
    def get_by_idempotency_key(self, key: str) -> object | None:
        """Return an existing scan matching the idempotency key, or None."""
        ...

    @abc.abstractmethod
    def get_active_scan(self) -> object | None:
        """Return the most recent queued/running scan, or None when idle."""
        ...

    @abc.abstractmethod
    def update_status(self, scan_id: str, status: str, **fields) -> None:
        """Update scan status and optional fields (total_stocks, passed_stocks, etc.)."""
        ...

    @abc.abstractmethod
    def list_recent(self, limit: int = 20, market: str | None = None) -> list[object]:
        """Return the most recent scans, ordered by started_at descending.

        Up to ``limit`` market scans, up to ``limit`` manual custom and test
        scans, and up to ``limit`` daily watchlist scans, so no kind crowds
        out another. ``market`` restricts market scans to that universe
        market, and the other kinds to that market or none.
        """
        ...

    @abc.abstractmethod
    def delete(self, scan_id: str) -> bool:
        """Delete a scan with its results and published UI snapshot.

        Returns True if deleted, False if not found.
        """
        ...


class ScanResultRepository(abc.ABC):
    """Persist and retrieve individual scan results."""

    @abc.abstractmethod
    def bulk_insert(self, rows: list[dict]) -> int:
        """Write rows, replacing any stored row with the same (scan_id, symbol)."""
        ...

    @abc.abstractmethod
    def persist_orchestrator_results(
        self, scan_id: str, results: list[tuple[str, dict]]
    ) -> int:
        """Persist raw orchestrator output, handling field mapping internally.

        A symbol already stored for *scan_id*, or repeated in *results*, keeps
        one row holding its last result.

        Args:
            scan_id: Scan identifier.
            results: ``[(symbol, result_dict), ...]`` pairs from orchestrator.

        Returns:
            Number of rows written.
        """
        ...

    @abc.abstractmethod
    def count_by_scan_id(self, scan_id: str) -> int:
        """Return the number of results already stored for *scan_id*."""
        ...

    @abc.abstractmethod
    def list_symbols_by_scan_id(self, scan_id: str) -> frozenset[str]:
        """Return the upper-case symbols already stored for *scan_id*."""
        ...

    @abc.abstractmethod
    def count_passed_by_scan_id(self, scan_id: str) -> int:
        """Return how many stored results for *scan_id* pass the template."""
        ...

    @abc.abstractmethod
    def list_rs_audits_by_scan_id(
        self,
        scan_id: str,
    ) -> tuple[ScanResultRsAudit, ...]:
        """Return persisted Market RS audit identities for a resumable scan."""
        ...

    @abc.abstractmethod
    def query(
        self,
        scan_id: str,
        spec: QuerySpec,
        *,
        include_sparklines: bool = True,
        include_setup_payload: bool = True,
        include_counts: bool = True,
    ) -> ResultPage:
        """Return a paginated, filtered, sorted page of scan results.

        Args:
            scan_id: Scan identifier (must exist — caller validates).
            spec: Domain-level query specification (expression, sort, pagination).
            include_sparklines: Whether to populate sparkline arrays in results.
            include_setup_payload: Whether to include heavy setup-engine explain
                payload fields (se_explain, se_candidates).
            include_counts: When false, skip the filtered count; ``total`` is
                then the page's item count.

        Returns:
            A :class:`ResultPage` with the matching items and total count.
        """
        ...

    @abc.abstractmethod
    def query_symbols(
        self,
        scan_id: str,
        expression: FilterExpression,
        sort: SortSpec,
        *,
        page: PageSpec | None = None,
    ) -> tuple[tuple[str, ...], int]:
        """Return filtered, sorted symbols and total count.

        Args:
            scan_id: Scan identifier (must exist — caller validates).
            expression: Canonical filter expression.
            sort: Sort specification.
            page: Optional pagination for symbol lists.
        """
        ...

    @abc.abstractmethod
    def query_all(
        self,
        scan_id: str,
        expression: FilterExpression,
        sort: SortSpec,
        *,
        include_sparklines: bool = False,
    ) -> tuple[ScanResultItemDomain, ...]:
        """Return ALL filtered, sorted results (no pagination) for export."""
        ...

    @abc.abstractmethod
    def get_filter_options(self, scan_id: str) -> FilterOptions:
        """Return distinct categorical values for filtering a scan's results.

        Args:
            scan_id: Scan identifier (must exist — caller validates).

        Returns:
            A :class:`FilterOptions` with sorted, de-duplicated values
            for each categorical column.
        """
        ...

    @abc.abstractmethod
    def get_by_symbol(
        self,
        scan_id: str,
        symbol: str,
        *,
        include_setup_payload: bool = True,
    ) -> ScanResultItemDomain | None:
        """Return a single result by scan_id + symbol, or None.

        Args:
            scan_id: Scan identifier (caller validates existence).
            symbol: Stock symbol (expected to be already normalised to
                uppercase).
            include_setup_payload: Whether to include heavy setup-engine explain
                payload fields (se_explain, se_candidates).
        """
        ...

    @abc.abstractmethod
    def get_setup_payload(
        self, scan_id: str, symbol: str
    ) -> dict | None:
        """Return setup-engine explain payload for a symbol, or None if missing."""
        ...

    @abc.abstractmethod
    def get_peers_by_industry(
        self, scan_id: str, ibd_industry_group: str
    ) -> tuple[ScanResultItemDomain, ...]:
        """Return all results in the same IBD industry group, core-scored rows first, then by composite_score DESC."""
        ...

    @abc.abstractmethod
    def get_peers_by_sector(
        self, scan_id: str, gics_sector: str
    ) -> tuple[ScanResultItemDomain, ...]:
        """Return all results in the same GICS sector, core-scored rows first, then by composite_score DESC."""
        ...

    @abc.abstractmethod
    def get_details_by_symbol(
        self, scan_id: str, symbol: str
    ) -> dict | None:
        """Return the raw details JSON blob for a single result, or None.

        Used by the explain-stock fallback path to reconstruct screener
        outputs from the legacy ``scan_results`` table.
        """
        ...


class UniverseRepository(abc.ABC):
    """Resolve which symbols belong to a universe."""

    @abc.abstractmethod
    def resolve(self, universe_def: object) -> ResolvedUniverse:
        ...

    def resolve_symbols(self, universe_def: object) -> list[str]:
        return self.resolve(universe_def).symbols

    @abc.abstractmethod
    def resolve_markets(self, symbols: list[str]) -> dict[str, str]:
        """Map each known symbol to its authoritative Market code.

        Symbols without a universe row are absent from the result.
        """
        ...


# ---------------------------------------------------------------------------
# Infrastructure services
# ---------------------------------------------------------------------------


class TaskDispatcher(abc.ABC):
    """Dispatch background tasks (e.g. Celery) for scan execution."""

    @abc.abstractmethod
    def dispatch_scan(
        self,
        scan_id: str,
        symbols: list[str],
        criteria: dict,
        *,
        market: str | None = None,
    ) -> str:
        """Queue a bulk-scan task. Returns the task ID."""
        ...


@dataclass(frozen=True)
class CanonicalStockRsSource:
    formula_version: str
    run_id: int
    universe_size: int
    # Eligible stock: every scan-row field with a whole-number "rs_rating".
    ratings: Mapping[str, int] | None
    # Young listing: horizon scanner fields only, never "rs_rating"; {} when
    # only 1d/1w are rated. Exclusive with `ratings`. None for an unrated stock.
    placed_ratings: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        if self.formula_version != BALANCED_RS_FORMULA_VERSION:
            raise ValueError("canonical stock RS source requires the balanced formula")
        if self.run_id <= 0:
            raise ValueError("canonical stock RS run_id must be positive")
        if self.universe_size <= 0:
            raise ValueError("canonical stock RS universe_size must be positive")
        if self.ratings is not None and self.placed_ratings is not None:
            raise ValueError("canonical stock RS source cannot be both eligible and placed")
        if self.ratings is not None:
            if self.ratings.get("rs_rating") is None:
                raise ValueError("canonical ratings require an overall rating")
            object.__setattr__(self, "ratings", dict(self.ratings))
        if self.placed_ratings is not None:
            if "rs_rating" in self.placed_ratings:
                raise ValueError("placed ratings never carry an overall rating")
            object.__setattr__(self, "placed_ratings", dict(self.placed_ratings))

    def scan_row_fields(self) -> dict[str, int | None]:
        """Every scan-row RS field, None where this run holds no rating."""
        present = self.ratings if self.ratings is not None else (self.placed_ratings or {})
        return {name: present.get(name) for name in SCAN_ROW_RS_FIELDS}

    def audit_fields(self) -> dict[str, object]:
        return {
            "rs_formula_version": self.formula_version,
            "market_rs_run_id": self.run_id,
            "rs_universe_size": self.universe_size,
        }


@dataclass(frozen=True)
class CanonicalMarketRsSource:
    formula_version: str
    run_id: int
    universe_size: int
    ratings_by_symbol: Mapping[str, Mapping[str, int]]
    placed_ratings_by_symbol: Mapping[str, Mapping[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.formula_version != BALANCED_RS_FORMULA_VERSION:
            raise ValueError("canonical Market RS source requires the balanced formula")
        if self.run_id <= 0:
            raise ValueError("canonical Market RS run_id must be positive")
        if self.universe_size <= 0:
            raise ValueError("canonical Market RS universe_size must be positive")
        object.__setattr__(
            self,
            "ratings_by_symbol",
            {
                str(symbol).strip().upper(): dict(ratings)
                for symbol, ratings in self.ratings_by_symbol.items()
            },
        )
        object.__setattr__(
            self,
            "placed_ratings_by_symbol",
            {
                str(symbol).strip().upper(): dict(ratings)
                for symbol, ratings in self.placed_ratings_by_symbol.items()
            },
        )
        overlap = sorted(set(self.ratings_by_symbol) & set(self.placed_ratings_by_symbol))
        if overlap:
            raise ValueError(f"symbols are both eligible and placed: {', '.join(overlap)}")


@dataclass(frozen=True)
class MarketRsResolution:
    market: str
    as_of_date: date | None
    source: CanonicalMarketRsSource

    def __post_init__(self) -> None:
        normalized_market = self.market.strip().upper()
        if not normalized_market:
            raise ValueError("Market RS market is required")
        object.__setattr__(self, "market", normalized_market)

    @classmethod
    def canonical(
        cls,
        *,
        market: str,
        as_of_date: date,
        formula_version: str,
        run_id: int,
        universe_size: int,
        ratings_by_symbol: Mapping[str, Mapping[str, int]],
        placed_ratings_by_symbol: Mapping[str, Mapping[str, int]] | None = None,
    ) -> "MarketRsResolution":
        return cls(
            market=market,
            as_of_date=as_of_date,
            source=CanonicalMarketRsSource(
                formula_version=formula_version,
                run_id=run_id,
                universe_size=universe_size,
                ratings_by_symbol=ratings_by_symbol,
                placed_ratings_by_symbol=placed_ratings_by_symbol or {},
            ),
        )

    @property
    def formula_version(self) -> str:
        return self.source.formula_version

    @property
    def run_id(self) -> int:
        return self.source.run_id

    @property
    def universe_size(self) -> int:
        return self.source.universe_size

    @property
    def ratings_by_symbol(self) -> Mapping[str, Mapping[str, int]]:
        return self.source.ratings_by_symbol

    def stock_source(self, symbol: str) -> CanonicalStockRsSource:
        normalized = symbol.strip().upper()
        return CanonicalStockRsSource(
            formula_version=self.source.formula_version,
            run_id=self.source.run_id,
            universe_size=self.source.universe_size,
            ratings=self.source.ratings_by_symbol.get(normalized),
            placed_ratings=self.source.placed_ratings_by_symbol.get(normalized),
        )


class StockDataProvider(abc.ABC):
    """Fetch market/fundamental data for scoring."""

    @abc.abstractmethod
    def prepare_data(
        self, symbol: str, requirements: object, *, allow_partial: bool = True
    ) -> object:
        ...

    @abc.abstractmethod
    def prepare_data_bulk(
        self,
        symbols: list[str],
        requirements: object,
        *,
        allow_partial: bool = True,
        batch_only_prices: bool = False,
        batch_only_fundamentals: bool = False,
        cache_only: bool = False,
    ) -> dict[str, object]:
        """``batch_only_*`` disable the per-symbol fallback fetches;
        ``cache_only`` also stops the bulk per-stock price read from calling a
        provider. The market benchmark lookup is not covered; the scan gate
        checks the benchmark instead (#455)."""
        ...

    @abc.abstractmethod
    def apply_market_rs_resolution(
        self,
        results: dict[str, object],
        resolution: MarketRsResolution,
    ) -> None:
        raise NotImplementedError


class MarketRsReader(Protocol):
    def get(
        self,
        *,
        market: str,
        symbols: Sequence[str],
        as_of_date: date | None,
        formula_version: str | None = None,
        run_id: int | None = None,
    ) -> MarketRsResolution:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Workflow collaborators
# ---------------------------------------------------------------------------


class ProgressSink(abc.ABC):
    """Report scan progress to the outside world (Celery, WebSocket, log, …)."""

    @abc.abstractmethod
    def emit(self, event: ProgressEvent) -> None:
        ...


class CancellationToken(abc.ABC):
    """Check whether the current operation has been requested to stop."""

    @abc.abstractmethod
    def is_cancelled(self) -> bool:
        ...


class NullProgressSink(ProgressSink):
    """No-op sink for testing and non-Celery contexts."""

    def emit(self, event: ProgressEvent) -> None:
        pass


class NeverCancelledToken(CancellationToken):
    """Token that never cancels — for CLI scripts and tests."""

    def is_cancelled(self) -> bool:
        return False


class StockScanner(Protocol):
    """Structural type satisfied by :class:`ScanOrchestrator`.

    Using a Protocol lets the use case depend on the *shape* of the
    orchestrator without importing its concrete class.
    """

    def scan_stock_multi(
        self,
        symbol: str,
        screener_names: list[str],
        criteria: dict | None = ...,
        composite_method: str = ...,
        pre_merged_requirements: object | None = ...,
        pre_fetched_data: object | None = ...,
        market_rs_resolution: MarketRsResolution | None = ...,
    ) -> dict:
        ...


@dataclass(frozen=True)
class StockScanCall:
    """One ``StockScanner.scan_stock_multi`` invocation.

    ``kwargs`` are passed through verbatim, so a call means the same thing
    whether it runs in-process or in a compute worker process.
    """

    symbol: str
    kwargs: Mapping[str, object]


@dataclass(frozen=True)
class StockScanOutcome:
    """What one :class:`StockScanCall` produced: a result or the exception it raised."""

    result: object | None = None
    error: BaseException | None = None


PendingScanBatch = Callable[[], list[StockScanOutcome]]
"""Handle on a submitted batch; calling it blocks until the outcomes are available."""


class StockScanBatchRunner(Protocol):
    """Submits a batch of scan calls; the outcomes come back in input order.

    Submission returns at once when the runner computes elsewhere, so the
    caller can finish one batch while the next one computes.
    """

    def submit_batch(self, calls: Sequence[StockScanCall]) -> PendingScanBatch:
        ...


StockScanBatchRunnerFactory = Callable[
    [StockScanner, int],
    ContextManager[StockScanBatchRunner],
]
"""Opens a runner for ``(scanner, processes)``; closing it releases any workers."""


class SerialStockScanBatchRunner:
    """Runs every call in the current process when the batch is collected."""

    def __init__(self, scanner: StockScanner) -> None:
        self._scanner = scanner

    def __enter__(self) -> "SerialStockScanBatchRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def submit_batch(self, calls: Sequence[StockScanCall]) -> PendingScanBatch:
        return functools.partial(self.run_calls, calls)

    def run_calls(self, calls: Sequence[StockScanCall]) -> list[StockScanOutcome]:
        return [run_stock_scan_call(self._scanner, call) for call in calls]


def run_stock_scan_call(scanner: StockScanner, call: StockScanCall) -> StockScanOutcome:
    """Invoke the scanner for one call, capturing any exception as the outcome."""
    try:
        return StockScanOutcome(
            result=scanner.scan_stock_multi(symbol=call.symbol, **call.kwargs)
        )
    except Exception as exc:
        return StockScanOutcome(error=exc)


def serial_stock_scan_batch_runner(
    scanner: StockScanner,
    processes: int,
) -> SerialStockScanBatchRunner:
    """Default :data:`StockScanBatchRunnerFactory`: ignores ``processes``."""
    del processes
    return SerialStockScanBatchRunner(scanner)

"""Live fetch execution helpers for planned price refresh jobs."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from celery.exceptions import SoftTimeLimitExceeded

from .price_fetch_failures import (
    classify_price_fetch_error,
    normalize_price_fetch_failure_kind,
)
from .price_refresh_planning import PriceRefreshJob
from .price_row_normalization import has_storable_rows

logger = logging.getLogger(__name__)

MappingResult = Mapping[str, Mapping[str, Any]]

_REFRESH_SUMMARY_ATTR = "price_refresh_summary"


def attach_refresh_summary(exc: BaseException, summary: PriceRefreshExecutionSummary) -> None:
    """Carry the batch counts on the exception that leaves the executor.

    A transient database error is re-raised unwrapped, ahead of the
    ``PriceRefreshBatchExecutionError`` that would hold the summary, so the
    caller would otherwise lose the batches that had already committed.
    """
    try:
        setattr(exc, _REFRESH_SUMMARY_ATTR, summary)
    except (AttributeError, TypeError):  # pragma: no cover - exotic exception types
        logger.debug("Could not attach refresh summary to %r", exc)


def refresh_summary_from_exception(exc: BaseException) -> PriceRefreshExecutionSummary | None:
    """Return the counts attached by the executor, if this run attached any."""
    summary = getattr(exc, _REFRESH_SUMMARY_ATTR, None)
    return summary if isinstance(summary, PriceRefreshExecutionSummary) else None


class PriceBatchCache(Protocol):
    def store_refreshed_batch(
        self,
        price_data: Mapping[str, Any],
        *,
        period: str,
        market_by_symbol: dict[str, str],
    ) -> int: ...


class PriceBatchFetcher(Protocol):
    def __call__(
        self,
        bulk_fetcher: Any,
        symbols: list[str],
        *,
        period: str,
        market: str | None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> MappingResult: ...


class SymbolFailureTracker(Protocol):
    def __call__(
        self,
        price_cache: PriceBatchCache,
        successes: list[str],
        failures: list[str],
        db: Any | None = None,
        *,
        failure_details: dict[str, str] | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class PriceRefreshBatchOutcome:
    batch_number: int
    total_batches: int
    job: PriceRefreshJob
    symbols: tuple[str, ...]
    price_data_by_symbol: Mapping[str, Any]
    successes: tuple[str, ...]
    failures: tuple[str, ...]
    failure_details: Mapping[str, str]
    failure_kinds: Mapping[str, str] = field(default_factory=dict)
    refreshed_by_market: Counter[str] = field(default_factory=Counter)
    failed_by_market: Counter[str] = field(default_factory=Counter)

    @property
    def refreshed(self) -> int:
        return len(self.successes)

    @property
    def failed(self) -> int:
        return len(self.failures)


@dataclass(frozen=True)
class PriceRefreshExecutionSummary:
    refreshed: int
    failed: int
    failed_symbols: list[str]
    failure_kinds: Mapping[str, str] = field(default_factory=dict)
    refreshed_by_market: Counter[str] = field(default_factory=Counter)
    failed_by_market: Counter[str] = field(default_factory=Counter)
    processed: int = 0
    total: int = 0

    @classmethod
    def empty(cls, *, total: int = 0) -> "PriceRefreshExecutionSummary":
        return cls(
            refreshed=0,
            failed=0,
            failed_symbols=[],
            failure_kinds={},
            processed=0,
            total=total,
        )


@dataclass
class PriceRefreshExecutionAccumulator:
    total: int = 0
    refreshed: int = 0
    failed: int = 0
    processed: int = 0
    failed_symbols: list[str] = field(default_factory=list)
    failure_kinds: dict[str, str] = field(default_factory=dict)
    refreshed_by_market: Counter[str] = field(default_factory=Counter)
    failed_by_market: Counter[str] = field(default_factory=Counter)

    def add(self, batch: PriceRefreshBatchOutcome) -> None:
        self.processed += len(batch.symbols)
        self.refreshed += batch.refreshed
        self.failed += batch.failed
        self.failed_symbols.extend(batch.failures)
        self.failure_kinds.update(batch.failure_kinds)
        self.refreshed_by_market.update(batch.refreshed_by_market)
        self.failed_by_market.update(batch.failed_by_market)

    def summary(self) -> PriceRefreshExecutionSummary:
        return PriceRefreshExecutionSummary(
            refreshed=self.refreshed,
            failed=self.failed,
            failed_symbols=list(self.failed_symbols),
            failure_kinds=dict(self.failure_kinds),
            refreshed_by_market=Counter(self.refreshed_by_market),
            failed_by_market=Counter(self.failed_by_market),
            processed=self.processed,
            total=self.total,
        )


def _total_batches(jobs: Sequence[PriceRefreshJob], batch_size: int | None) -> int:
    if batch_size is None:
        return sum(1 for job in jobs if job.symbols)
    return sum((len(job.symbols) + batch_size - 1) // batch_size for job in jobs)


def _iter_job_symbol_batches(
    symbols: tuple[str, ...],
    batch_size: int | None,
) -> Iterator[tuple[str, ...]]:
    if not symbols:
        return
    if batch_size is None:
        yield symbols
        return
    for batch_start in range(0, len(symbols), batch_size):
        yield symbols[batch_start:batch_start + batch_size]


def _result_for_symbol(
    batch_results: MappingResult,
    symbol: str,
) -> Mapping[str, Any] | None:
    if symbol in batch_results:
        return batch_results[symbol]
    normalized_symbol = str(symbol).upper()
    for result_symbol, result in batch_results.items():
        if str(result_symbol).upper() == normalized_symbol:
            return result
    return None


def _record_failure(
    *,
    symbol: str,
    reason: str,
    failures: list[str],
    failed_by_market: Counter[str],
    failure_details: dict[str, str],
    failure_kinds: dict[str, str],
    market_for_symbol: Callable[[str], str],
    kind: str | None = None,
) -> None:
    failures.append(symbol)
    failed_by_market[market_for_symbol(symbol)] += 1
    failure_details[symbol] = reason
    resolved_kind = normalize_price_fetch_failure_kind(kind)
    if resolved_kind is None:
        resolved_kind = classify_price_fetch_error(reason)
    if resolved_kind is not None:
        failure_kinds[symbol] = resolved_kind.value


def _classify_batch_results(
    *,
    symbols: Sequence[str],
    batch_results: MappingResult,
    market_for_symbol: Callable[[str], str],
) -> tuple[
    dict[str, Any],
    tuple[str, ...],
    tuple[str, ...],
    dict[str, str],
    dict[str, str],
    Counter[str],
    Counter[str],
]:
    price_data_by_symbol: dict[str, Any] = {}
    successes: list[str] = []
    failures: list[str] = []
    failure_details: dict[str, str] = {}
    failure_kinds: dict[str, str] = {}
    refreshed_by_market: Counter[str] = Counter()
    failed_by_market: Counter[str] = Counter()

    for symbol in symbols:
        data = _result_for_symbol(batch_results, symbol)
        if data is None:
            _record_failure(
                symbol=symbol,
                reason="No data returned",
                failures=failures,
                failed_by_market=failed_by_market,
                failure_details=failure_details,
                failure_kinds=failure_kinds,
                market_for_symbol=market_for_symbol,
            )
            continue
        if not data.get("has_error") and data.get("price_data") is not None:
            price_df = data["price_data"]
            # The store persists nothing for a frame without a complete finite
            # OHLC row (a suspended stock's NaN bars), so such a symbol is not
            # refreshed; counting it would mark a market fresh without prices.
            if has_storable_rows(price_df):
                price_data_by_symbol[symbol] = price_df
                successes.append(symbol)
                refreshed_by_market[market_for_symbol(symbol)] += 1
                continue
            _record_failure(
                symbol=symbol,
                reason=(
                    "Empty data returned"
                    if price_df.empty
                    else "No storable rows returned"
                ),
                failures=failures,
                failed_by_market=failed_by_market,
                failure_details=failure_details,
                failure_kinds=failure_kinds,
                market_for_symbol=market_for_symbol,
            )
            continue
        _record_failure(
            symbol=symbol,
            reason=str(data.get("error", "Unknown error")),
            failures=failures,
            failed_by_market=failed_by_market,
            failure_details=failure_details,
            failure_kinds=failure_kinds,
            market_for_symbol=market_for_symbol,
            kind=data.get("error_kind"),
        )

    return (
        price_data_by_symbol,
        tuple(successes),
        tuple(failures),
        failure_details,
        failure_kinds,
        refreshed_by_market,
        failed_by_market,
    )


def classify_price_refresh_batch(
    *,
    batch_number: int,
    total_batches: int,
    job: PriceRefreshJob,
    symbols: Sequence[str],
    batch_results: MappingResult,
    market_for_symbol: Callable[[str], str],
) -> PriceRefreshBatchOutcome:
    (
        price_data_by_symbol,
        successes,
        failures,
        failure_details,
        failure_kinds,
        refreshed_by_market,
        failed_by_market,
    ) = _classify_batch_results(
        symbols=symbols,
        batch_results=batch_results,
        market_for_symbol=market_for_symbol,
    )
    return PriceRefreshBatchOutcome(
        batch_number=batch_number,
        total_batches=total_batches,
        job=job,
        symbols=tuple(symbols),
        price_data_by_symbol=price_data_by_symbol,
        successes=successes,
        failures=failures,
        failure_details=failure_details,
        failure_kinds=failure_kinds,
        refreshed_by_market=refreshed_by_market,
        failed_by_market=failed_by_market,
    )


def iter_price_refresh_batches(
    *,
    jobs: Sequence[PriceRefreshJob],
    batch_size: int | None,
    market: str | None,
    fetch_batch: Callable[..., MappingResult],
    market_for_symbol: Callable[[str], str],
    raise_if_transient_database_error: Callable[[Exception], None],
    progress_callback: Callable[[int], None] | None = None,
) -> Iterator[PriceRefreshBatchOutcome]:
    total_batches = _total_batches(jobs, batch_size)
    batch_number = 0
    for job in jobs:
        job_symbols = tuple(job.symbols)
        for batch_symbols in _iter_job_symbol_batches(job_symbols, batch_size):
            batch_number += 1
            logger.info(
                "Batch %d/%d: Fetching %d symbols (%s, period=%s)",
                batch_number,
                total_batches,
                len(batch_symbols),
                job.kind.value,
                job.period,
            )

            try:
                batch_results = fetch_batch(
                    batch_symbols,
                    period=job.period,
                    market=market,
                    progress_callback=progress_callback,
                )
                yield classify_price_refresh_batch(
                    batch_number=batch_number,
                    total_batches=total_batches,
                    job=job,
                    symbols=batch_symbols,
                    batch_results=batch_results,
                    market_for_symbol=market_for_symbol,
                )
                continue
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:
                raise_if_transient_database_error(exc)
                logger.error("Batch %d error: %s", batch_number, exc)
                price_data_by_symbol = {}
                successes = ()
                failures = batch_symbols
                failure_details = {symbol: str(exc) for symbol in batch_symbols}
                resolved_kind = classify_price_fetch_error(str(exc))
                failure_kinds = (
                    {symbol: resolved_kind.value for symbol in batch_symbols}
                    if resolved_kind is not None
                    else {}
                )
                refreshed_by_market = Counter()
                failed_by_market = Counter(
                    market_for_symbol(symbol) for symbol in batch_symbols
                )

            yield PriceRefreshBatchOutcome(
                batch_number=batch_number,
                total_batches=total_batches,
                job=job,
                symbols=batch_symbols,
                price_data_by_symbol=price_data_by_symbol,
                successes=successes,
                failures=failures,
                failure_details=failure_details,
                failure_kinds=failure_kinds,
                refreshed_by_market=refreshed_by_market,
                failed_by_market=failed_by_market,
            )


class PriceRefreshBatchExecutionError(Exception):
    def __init__(
        self,
        *,
        summary: PriceRefreshExecutionSummary,
        unresolved_symbols: Iterable[str],
        cause: Exception,
    ) -> None:
        super().__init__(str(cause))
        self.summary = summary
        self.unresolved_symbols = tuple(unresolved_symbols)
        self.cause = cause


class PriceRefreshBatchExecutor:
    """Canonical fetch, persistence, tracking, and accumulation lifecycle."""

    def __init__(
        self,
        *,
        fetch_with_backoff: PriceBatchFetcher,
        track_symbol_failures: SymbolFailureTracker,
        raise_if_transient_database_error: Callable[[Exception], None],
    ) -> None:
        self._fetch_with_backoff = fetch_with_backoff
        self._track_symbol_failures = track_symbol_failures
        self._raise_if_transient_database_error = raise_if_transient_database_error

    def run(
        self,
        *,
        bulk_fetcher: Any,
        price_cache: PriceBatchCache,
        db: Any | None,
        jobs: Sequence[PriceRefreshJob],
        total: int,
        batch_size: int | None,
        market: str | None,
        market_for_symbol: Callable[[str], str],
        progress_callback: Callable[[int], None] | None = None,
        after_batch: Callable[
            [PriceRefreshBatchOutcome, PriceRefreshExecutionSummary],
            None,
        ] | None = None,
    ) -> PriceRefreshExecutionSummary:
        accumulator = PriceRefreshExecutionAccumulator(total=total)
        all_symbols = tuple(symbol for job in jobs for symbol in job.symbols)
        completed_symbols: set[str] = set()

        def fetch_batch(
            symbols: Sequence[str],
            *,
            period: str,
            market: str | None,
            progress_callback: Callable[[int], None] | None = None,
        ) -> MappingResult:
            return self._fetch_with_backoff(
                bulk_fetcher,
                list(symbols),
                period=period,
                market=market,
                progress_callback=progress_callback,
            )

        try:
            for batch in iter_price_refresh_batches(
                jobs=jobs,
                batch_size=batch_size,
                market=market,
                fetch_batch=fetch_batch,
                market_for_symbol=market_for_symbol,
                raise_if_transient_database_error=self._raise_if_transient_database_error,
                progress_callback=progress_callback,
            ):
                if batch.price_data_by_symbol:
                    price_cache.store_refreshed_batch(
                        dict(batch.price_data_by_symbol),
                        period=batch.job.period,
                        market_by_symbol={
                            symbol: market_for_symbol(symbol)
                            for symbol in batch.price_data_by_symbol
                        },
                    )
                self._track_symbol_failures(
                    price_cache,
                    list(batch.successes),
                    list(batch.failures),
                    db,
                    failure_details=dict(batch.failure_details),
                )
                accumulator.add(batch)
                completed_symbols.update(batch.symbols)
                if after_batch is not None:
                    after_batch(batch, accumulator.summary())
        except Exception as exc:
            summary = accumulator.summary()
            # A transient database error is re-raised below without the wrapper
            # that carries the counts, so they ride on the exception itself.
            attach_refresh_summary(exc, summary)
            if not isinstance(exc, SoftTimeLimitExceeded):
                self._raise_if_transient_database_error(exc)
            raise PriceRefreshBatchExecutionError(
                summary=summary,
                unresolved_symbols=(
                    symbol
                    for symbol in all_symbols
                    if symbol not in completed_symbols
                ),
                cause=exc,
            ) from exc

        return accumulator.summary()


def summarize_price_refresh_batches(
    batches: Sequence[PriceRefreshBatchOutcome],
) -> PriceRefreshExecutionSummary:
    accumulator = PriceRefreshExecutionAccumulator(
        total=sum(len(batch.symbols) for batch in batches),
    )
    for batch in batches:
        accumulator.add(batch)
    return accumulator.summary()

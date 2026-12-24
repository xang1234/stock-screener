from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.services.price_refresh_execution import PriceRefreshExecutionSummary


def test_full_refresh_header_detection_requires_mapping():
    from app.services.price_refresh_planning import PriceRefreshMode
    from app.services.price_refresh_workflow import PriceRefreshWorkflow

    workflow = object.__new__(PriceRefreshWorkflow)
    workflow._deps = SimpleNamespace(
        market_gateway=SimpleNamespace(
            get_eastern_now=lambda: SimpleNamespace(
                weekday=lambda: 0,
                hour=10,
            )
        )
    )

    malformed = SimpleNamespace(request=SimpleNamespace(headers=object()))
    manual = SimpleNamespace(request=SimpleNamespace(headers={"origin": "manual"}))

    assert (
        workflow._should_reject_full_refresh(
            PriceRefreshMode.FULL,
            malformed,
            None,
        )
        is True
    )
    assert (
        workflow._should_reject_full_refresh(
            PriceRefreshMode.FULL,
            manual,
            None,
        )
        is False
    )


def test_price_refresh_outcome_serializes_typed_github_metadata():
    from app.services.price_refresh_planning import (
        GitHubSeedOutcome,
        PriceRefreshMode,
        PriceRefreshSource,
    )
    from app.services.price_refresh_workflow import PriceRefreshOutcome

    outcome = PriceRefreshOutcome(
        status="completed",
        mode=PriceRefreshMode.BOOTSTRAP,
        source=PriceRefreshSource.GITHUB,
        message="GitHub daily price bundle is current - no live fetch needed",
        refreshed=0,
        failed=0,
        total=0,
        completed_at=datetime(2026, 6, 8, 12, 0, 0),
        github_seed=GitHubSeedOutcome.from_mapping(
            {
                "status": "success",
                "as_of_date": "2026-06-08",
                "source_revision": "daily_prices_jp:20260608120000",
            }
        ),
    )

    assert outcome.to_task_result() == {
        "status": "completed",
        "source": "github",
        "github_sync_status": "success",
        "source_revision": "daily_prices_jp:20260608120000",
        "refreshed": 0,
        "failed": 0,
        "total": 0,
        "message": "GitHub daily price bundle is current - no live fetch needed",
        "mode": "bootstrap",
        "completed_at": "2026-06-08T12:00:00",
    }


def _run_terminal_refresh(plan):
    from app.services.price_refresh_activity import PriceRefreshActivityReporter
    from app.services.price_refresh_live_runner import PriceRefreshRetryScheduler
    from app.services.price_refresh_workflow import (
        PriceRefreshMarketGateway,
        PriceRefreshWorkflow,
        PriceRefreshWorkflowDependencies,
    )

    db = MagicMock()
    deps = SimpleNamespace(
        db=db,
        activity_reporter=MagicMock(spec=PriceRefreshActivityReporter),
        live_runner=MagicMock(),
        warm_benchmarks=MagicMock(return_value={"status": "ok"}),
    )
    gateway = PriceRefreshMarketGateway(
        normalize_market=lambda market: str(market).upper(),
        market_tag=lambda market: f"[{market}]",
        log_extra=lambda market: {"market": market},
        get_eastern_now=lambda: SimpleNamespace(
            weekday=lambda: 1,
            hour=12,
            date=lambda: date(2026, 6, 9),
        ),
        market_today=lambda _market: date(2026, 6, 9),
        is_trading_day=lambda _market, _day: True,
        format_market_status=lambda: "open",
        is_market_enabled_now=lambda _market: True,
    )
    workflow = PriceRefreshWorkflow(
        PriceRefreshWorkflowDependencies(
            session_factory=lambda: db,
            price_cache_factory=MagicMock,
            bulk_fetcher_factory=MagicMock(),
            warm_benchmarks=deps.warm_benchmarks,
            build_refresh_plan=MagicMock(return_value=plan),
            last_completed_trading_day=lambda _market: date(2026, 6, 8),
            activity_reporter=deps.activity_reporter,
            live_runner=deps.live_runner,
            retry_scheduler=MagicMock(spec=PriceRefreshRetryScheduler),
            market_gateway=gateway,
            raise_if_transient_database_error=MagicMock(),
            safe_rollback=MagicMock(),
        )
    )
    task = SimpleNamespace(
        name="app.tasks.cache_tasks.smart_refresh_cache",
        request=SimpleNamespace(id="task-jp"),
        update_state=MagicMock(),
    )
    result = workflow.run(
        task=task, mode="bootstrap", market="JP", activity_lifecycle="bootstrap"
    )
    return result, deps


def test_github_only_terminal_completion_warms_benchmarks():
    from app.services.price_refresh_planning import GitHubSeedOutcome, PriceRefreshPlan

    github_seed = GitHubSeedOutcome.from_mapping(
        {
            "status": "success",
            "as_of_date": "2026-06-08",
            "source_revision": "daily_prices_jp:20260608090000",
        }
    )
    result, deps = _run_terminal_refresh(
        PriceRefreshPlan(
            symbols=(),
            jobs=(),
            all_symbols=("7203.T", "6758.T"),
            github_seed=github_seed,
            github_seed_used=True,
            completion_message="GitHub daily price bundle is current - no live fetch needed",
        )
    )

    assert result["status"] == "completed"
    assert result["source"] == "github"
    assert result["refreshed"] == 2
    assert result["failed"] == 0
    assert result["total"] == 2
    assert result["coverage_refreshed"] == 2
    assert result["coverage_failed"] == 0
    assert result["coverage_total"] == 2
    assert result["live_top_up_refreshed"] == 0
    assert result["live_top_up_failed"] == 0
    assert result["live_top_up_total"] == 0
    # The bundle carries no benchmark bars; without this warm the scan gate
    # refuses the market as benchmark_stale (#455).
    deps.warm_benchmarks.assert_called_once_with(market="JP")
    deps.live_runner.run.assert_not_called()
    deps.activity_reporter.finalize_success.assert_called_once()
    deps.db.close.assert_called_once()


def test_already_fresh_live_terminal_completion_skips_benchmark_warm():
    from app.services.price_refresh_planning import PriceRefreshPlan

    result, deps = _run_terminal_refresh(
        PriceRefreshPlan(symbols=(), jobs=(), all_symbols=("7203.T",))
    )

    assert result["status"] == "completed"
    deps.warm_benchmarks.assert_not_called()
    deps.live_runner.run.assert_not_called()


def _execute_live_refresh_with_configured_batch_size(batch_size: int) -> MagicMock:
    from app.config import settings
    from app.services.price_refresh_activity import PriceRefreshActivityReporter
    from app.services.price_refresh_execution import PriceRefreshExecutionSummary
    from app.services.price_refresh_live_runner import PriceRefreshRetryScheduler
    from app.services.price_refresh_planning import (
        PriceRefreshJob,
        PriceRefreshJobKind,
        PriceRefreshMode,
        PriceRefreshPlan,
    )
    from app.services.price_refresh_workflow import (
        PriceRefreshMarketGateway,
        PriceRefreshWorkflow,
        PriceRefreshWorkflowDependencies,
    )

    settings.price_refresh_live_batch_size = batch_size
    db = MagicMock()
    price_cache = MagicMock()
    activity_reporter = MagicMock(spec=PriceRefreshActivityReporter)
    live_runner = MagicMock()
    live_runner.run.return_value = PriceRefreshExecutionSummary(
        refreshed=3,
        failed=0,
        failed_symbols=[],
        processed=3,
        total=3,
    )
    retry_scheduler = MagicMock(spec=PriceRefreshRetryScheduler)
    gateway = PriceRefreshMarketGateway(
        normalize_market=lambda market: str(market).upper(),
        market_tag=lambda market: f"[{market}]",
        log_extra=lambda market: {"market": market},
        get_eastern_now=lambda: SimpleNamespace(
            weekday=lambda: 1,
            hour=12,
            date=lambda: date(2026, 6, 9),
        ),
        market_today=lambda _market: date(2026, 6, 9),
        is_trading_day=lambda _market, _day: True,
        format_market_status=lambda: "open",
        is_market_enabled_now=lambda _market: True,
    )
    workflow = PriceRefreshWorkflow(
        PriceRefreshWorkflowDependencies(
            session_factory=lambda: db,
            price_cache_factory=lambda: price_cache,
            bulk_fetcher_factory=MagicMock(return_value=object()),
            warm_benchmarks=MagicMock(),
            build_refresh_plan=MagicMock(),
            last_completed_trading_day=lambda _market: date(2026, 6, 8),
            activity_reporter=activity_reporter,
            live_runner=live_runner,
            retry_scheduler=retry_scheduler,
            market_gateway=gateway,
            raise_if_transient_database_error=MagicMock(),
            safe_rollback=MagicMock(),
        )
    )
    task = SimpleNamespace(
        name="app.tasks.cache_tasks.smart_refresh_cache",
        request=SimpleNamespace(id="task-jp"),
        update_state=MagicMock(),
    )
    plan = PriceRefreshPlan(
        symbols=("6758.T", "7203.T", "9984.T"),
        jobs=(
            PriceRefreshJob(
                kind=PriceRefreshJobKind.NO_HISTORY,
                symbols=("6758.T", "7203.T", "9984.T"),
                period="2y",
            ),
        ),
        all_symbols=("6758.T", "7203.T", "9984.T"),
        symbol_markets={"6758.T": "JP", "7203.T": "JP", "9984.T": "JP"},
    )

    workflow._execute_live_refresh(
        db,
        price_cache,
        task=task,
        mode=PriceRefreshMode.BOOTSTRAP,
        market="JP",
        effective_market="JP",
        activity_lifecycle="bootstrap",
        refresh_plan=plan,
    )

    return live_runner


def test_live_refresh_passes_configured_batch_size_to_runner(monkeypatch) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "price_refresh_live_batch_size", 137)

    live_runner = _execute_live_refresh_with_configured_batch_size(137)

    assert live_runner.run.call_args.kwargs["batch_size"] == 137


def test_live_refresh_clamps_nonpositive_batch_size_to_one(monkeypatch) -> None:
    from app.config import settings

    monkeypatch.setattr(settings, "price_refresh_live_batch_size", 0)

    live_runner = _execute_live_refresh_with_configured_batch_size(0)

    assert live_runner.run.call_args.kwargs["batch_size"] == 1


def test_live_writes_are_recorded_before_finalization_fails(monkeypatch) -> None:
    """A failure while finalizing must not lose the writes that committed.

    The prices are already stored when ``finalize_success`` runs; the generic
    handler in ``run`` then returns ``refreshed=0`` with an empty summary. The
    freshness call has to happen before that point.
    """
    from app.services.price_refresh_activity import PriceRefreshActivityReporter
    from app.services.price_refresh_live_runner import PriceRefreshRetryScheduler
    from app.services.price_refresh_planning import (
        PriceRefreshJob,
        PriceRefreshJobKind,
        PriceRefreshMode,
        PriceRefreshPlan,
    )
    from app.services.price_refresh_workflow import (
        PriceRefreshMarketGateway,
        PriceRefreshWorkflow,
        PriceRefreshWorkflowDependencies,
    )

    db = MagicMock()
    price_cache = MagicMock()
    activity_reporter = MagicMock(spec=PriceRefreshActivityReporter)
    activity_reporter.finalize_success.side_effect = RuntimeError("activity write failed")
    live_runner = MagicMock()
    live_runner.run.return_value = PriceRefreshExecutionSummary(
        refreshed=5, failed=0, failed_symbols=[], processed=5, total=5
    )
    record_live_writes = MagicMock()
    gateway = PriceRefreshMarketGateway(
        normalize_market=lambda market: str(market).upper(),
        market_tag=lambda market: f"[{market}]",
        log_extra=lambda market: {"market": market},
        get_eastern_now=lambda: SimpleNamespace(
            weekday=lambda: 1, hour=12, date=lambda: date(2026, 6, 9)
        ),
        market_today=lambda _market: date(2026, 6, 9),
        is_trading_day=lambda _market, _day: True,
        format_market_status=lambda: "open",
        is_market_enabled_now=lambda _market: True,
    )
    workflow = PriceRefreshWorkflow(
        PriceRefreshWorkflowDependencies(
            session_factory=lambda: db,
            price_cache_factory=lambda: price_cache,
            bulk_fetcher_factory=MagicMock(return_value=object()),
            warm_benchmarks=MagicMock(),
            build_refresh_plan=MagicMock(),
            last_completed_trading_day=lambda _market: date(2026, 6, 8),
            activity_reporter=activity_reporter,
            live_runner=live_runner,
            retry_scheduler=MagicMock(spec=PriceRefreshRetryScheduler),
            market_gateway=gateway,
            raise_if_transient_database_error=MagicMock(),
            safe_rollback=MagicMock(),
            record_live_writes=record_live_writes,
        )
    )
    plan = PriceRefreshPlan(
        symbols=("6758.T", "7203.T", "9984.T", "8306.T", "9432.T"),
        jobs=(
            PriceRefreshJob(
                kind=PriceRefreshJobKind.NO_HISTORY,
                symbols=("6758.T", "7203.T", "9984.T", "8306.T", "9432.T"),
                period="2y",
            ),
        ),
        all_symbols=("6758.T", "7203.T", "9984.T", "8306.T", "9432.T"),
        symbol_markets={
            "6758.T": "JP",
            "7203.T": "JP",
            "9984.T": "JP",
            "8306.T": "JP",
            "9432.T": "JP",
        },
    )

    with pytest.raises(RuntimeError):
        workflow._execute_live_refresh(
            db,
            price_cache,
            task=SimpleNamespace(
                name="app.tasks.cache_tasks.smart_refresh_cache",
                request=SimpleNamespace(id="task-jp"),
                update_state=MagicMock(),
            ),
            mode=PriceRefreshMode.DELTA,
            market="JP",
            effective_market="JP",
            activity_lifecycle="daily_refresh",
            refresh_plan=plan,
        )

    record_live_writes.assert_called_once_with("JP", 5)


def _live_workflow(*, market, effective_market, execution, record_live_writes, retry_scheduler=None):
    from app.services.price_refresh_activity import PriceRefreshActivityReporter
    from app.services.price_refresh_live_runner import PriceRefreshRetryScheduler
    from app.services.price_refresh_workflow import (
        PriceRefreshMarketGateway,
        PriceRefreshWorkflow,
        PriceRefreshWorkflowDependencies,
    )

    db = MagicMock()
    price_cache = MagicMock()
    activity_reporter = MagicMock(spec=PriceRefreshActivityReporter)
    live_runner = MagicMock()
    if isinstance(execution, Exception):
        live_runner.run.side_effect = execution
    else:
        live_runner.run.return_value = execution
    plan = _five_symbol_plan()
    gateway = PriceRefreshMarketGateway(
        normalize_market=lambda m: str(m).upper(),
        market_tag=lambda m: f"[{m}]",
        log_extra=lambda m: {"market": m},
        get_eastern_now=lambda: SimpleNamespace(
            weekday=lambda: 1, hour=12, date=lambda: date(2026, 6, 9)
        ),
        market_today=lambda _m: date(2026, 6, 9),
        is_trading_day=lambda _m, _d: True,
        format_market_status=lambda: "open",
        is_market_enabled_now=lambda _m: True,
    )
    deps = PriceRefreshWorkflowDependencies(
        session_factory=lambda: db,
        price_cache_factory=lambda: price_cache,
        bulk_fetcher_factory=MagicMock(return_value=object()),
        warm_benchmarks=MagicMock(),
        build_refresh_plan=MagicMock(return_value=plan),
        last_completed_trading_day=lambda _m: date(2026, 6, 8),
        activity_reporter=activity_reporter,
        live_runner=live_runner,
        retry_scheduler=retry_scheduler or MagicMock(spec=PriceRefreshRetryScheduler),
        market_gateway=gateway,
        raise_if_transient_database_error=MagicMock(),
        safe_rollback=MagicMock(),
        record_live_writes=record_live_writes,
    )
    return PriceRefreshWorkflow(deps), db, price_cache, deps


def _five_symbol_plan():
    from app.services.price_refresh_planning import (
        PriceRefreshJob,
        PriceRefreshJobKind,
        PriceRefreshPlan,
    )

    symbols = ("6758.T", "7203.T", "9984.T", "8306.T", "9432.T")
    return PriceRefreshPlan(
        symbols=symbols,
        jobs=(PriceRefreshJob(kind=PriceRefreshJobKind.NO_HISTORY, symbols=symbols, period="2y"),),
        all_symbols=symbols,
        symbol_markets={symbol: "JP" for symbol in symbols},
    )


def test_unscoped_refresh_records_each_market_it_wrote():
    """An unscoped run writes for several markets; US is only the fallback."""
    from collections import Counter

    from app.services.price_refresh_planning import PriceRefreshMode

    record_live_writes = MagicMock()
    workflow, db, price_cache, _ = _live_workflow(
        market=None,
        effective_market="US",
        execution=PriceRefreshExecutionSummary(
            refreshed=2,
            failed=0,
            failed_symbols=[],
            processed=2,
            total=2,
            refreshed_by_market=Counter({"HK": 1, "JP": 1}),
        ),
        record_live_writes=record_live_writes,
    )

    workflow._execute_live_refresh(
        db,
        price_cache,
        task=SimpleNamespace(
            name="app.tasks.cache_tasks.smart_refresh_cache",
            request=SimpleNamespace(id="task-all"),
            update_state=MagicMock(),
        ),
        mode=PriceRefreshMode.DELTA,
        market=None,
        effective_market="US",
        activity_lifecycle="daily_refresh",
        refresh_plan=_five_symbol_plan(),
    )

    recorded = sorted(call.args for call in record_live_writes.call_args_list)
    assert recorded == [("HK", 1), ("JP", 1)]


def test_writes_are_recorded_before_retry_scheduling_fails():
    from app.services.price_refresh_planning import PriceRefreshMode

    record_live_writes = MagicMock()
    retry_scheduler = MagicMock()
    retry_scheduler.schedule.side_effect = RuntimeError("retry enqueue failed")
    workflow, db, price_cache, _ = _live_workflow(
        market="JP",
        effective_market="JP",
        execution=PriceRefreshExecutionSummary(
            refreshed=5, failed=0, failed_symbols=[], processed=5, total=5
        ),
        record_live_writes=record_live_writes,
        retry_scheduler=retry_scheduler,
    )

    with pytest.raises(RuntimeError):
        workflow._execute_live_refresh(
            db,
            price_cache,
            task=SimpleNamespace(
                name="app.tasks.cache_tasks.smart_refresh_cache",
                request=SimpleNamespace(id="task-jp"),
                update_state=MagicMock(),
            ),
            mode=PriceRefreshMode.DELTA,
            market="JP",
            effective_market="JP",
            activity_lifecycle="daily_refresh",
            refresh_plan=_five_symbol_plan(),
        )

    record_live_writes.assert_called_once_with("JP", 5)


def test_interrupted_refresh_records_the_batches_it_stored():
    from celery.exceptions import SoftTimeLimitExceeded

    from app.services.price_refresh_live_runner import PriceRefreshExecutionError
    from app.services.price_refresh_planning import PriceRefreshMode
    record_live_writes = MagicMock()
    workflow, db, price_cache, _ = _live_workflow(
        market="JP",
        effective_market="JP",
        execution=PriceRefreshExecutionError(
            summary=PriceRefreshExecutionSummary(
                refreshed=3, failed=1, failed_symbols=["9432.T"], processed=4, total=5
            ),
            unresolved_symbols=("9432.T",),
            cause=SoftTimeLimitExceeded(),
        ),
        record_live_writes=record_live_writes,
    )

    with pytest.raises(SoftTimeLimitExceeded):
        workflow.run(
            task=SimpleNamespace(
                name="app.tasks.cache_tasks.smart_refresh_cache",
                request=SimpleNamespace(id="task-jp"),
                update_state=MagicMock(),
            ),
            mode="delta",
            market="JP",
            activity_lifecycle="daily_refresh",
        )

    record_live_writes.assert_called_once_with("JP", 3)


def test_transient_database_failure_records_the_batches_it_stored():
    """A transient error skips the wrapper, so the counts ride on the exception."""
    from app.services.price_refresh_execution import attach_refresh_summary

    transient = RuntimeError("connection reset by peer")
    attach_refresh_summary(
        transient,
        PriceRefreshExecutionSummary(
            refreshed=4, failed=1, failed_symbols=["9432.T"], processed=5, total=5
        ),
    )
    record_live_writes = MagicMock()
    workflow, _db, _pc, deps = _live_workflow(
        market="JP",
        effective_market="JP",
        execution=transient,
        record_live_writes=record_live_writes,
    )
    deps.raise_if_transient_database_error.side_effect = transient

    with pytest.raises(RuntimeError):
        workflow.run(
            task=SimpleNamespace(
                name="app.tasks.cache_tasks.smart_refresh_cache",
                request=SimpleNamespace(id="task-jp"),
                update_state=MagicMock(),
            ),
            mode="delta",
            market="JP",
            activity_lifecycle="daily_refresh",
        )

    record_live_writes.assert_called_once_with("JP", 4)


def test_accounting_failure_does_not_lose_the_written_symbols(monkeypatch):
    """``last_completed_trading_day`` can raise inside accounting, after the writes."""
    from app.services import price_refresh_workflow as workflow_module

    monkeypatch.setattr(
        workflow_module,
        "account_live_refresh",
        MagicMock(side_effect=RuntimeError("calendar coverage expired")),
    )
    record_live_writes = MagicMock()
    workflow, _db, _pc, deps = _live_workflow(
        market="JP",
        effective_market="JP",
        execution=PriceRefreshExecutionSummary(
            refreshed=5, failed=1, failed_symbols=["9432.T"], processed=5, total=5
        ),
        record_live_writes=record_live_writes,
    )

    result = workflow.run(
        task=SimpleNamespace(
            name="app.tasks.cache_tasks.smart_refresh_cache",
            request=SimpleNamespace(id="task-jp"),
            update_state=MagicMock(),
        ),
        mode="delta",
        market="JP",
        activity_lifecycle="daily_refresh",
    )

    assert result["status"] == "failed"
    record_live_writes.assert_called_once_with("JP", 5)
    # Accounting runs after the retry scheduling, so a failure there must not
    # swallow the retry for the symbol that failed.
    deps.retry_scheduler.schedule.assert_called_once()
    assert deps.retry_scheduler.schedule.call_args.args[0] == ["9432.T"]

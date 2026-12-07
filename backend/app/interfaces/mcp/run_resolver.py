"""Pick the published feature run that answers a question about one market.

Publication writes one pointer per market (``latest_published_market:US``);
the global ``latest_published`` pointer is no longer maintained, and a
multi-market install publishes runs for several markets on the same day. The
newest published run is therefore often another market's. Every copilot tool
resolves its run here, so the guards below apply to all of them:

* a run whose declared market differs from the requested one never answers;
* a custom-universe run (a watchlist or ad-hoc scan) never answers a market;
* a staged RS rollout run answers only after a public pointer releases it;
* a damaged row of another market cannot fail this market's lookup, because
  candidates are filtered on their raw config before a row is parsed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Literal

from app.domain.feature_store.models import FeatureRunDomain, RunStatus
from app.domain.feature_store.run_metadata import (
    feature_run_market,
    feature_run_publish_pointer_key,
    feature_run_universe_type,
)
from app.infra.db.models.feature_store import FeatureRun, FeatureRunPointer
from app.infra.db.uow import SqlUnitOfWork
from app.models.stock_universe import StockUniverse

GLOBAL_POINTER_KEY = "latest_published"
MARKET_POINTER_PREFIX = "latest_published_market:"
ROLLOUT_POINTER_PREFIX = "rollout_rs:"
# Enough rows to cover 12 markets across a two-week holiday window when an
# install has no pointer for the requested market.
PUBLISHED_RUN_SCAN_LIMIT = 200

RunSource = Literal["market_pointer", "global_pointer", "published_run"]


class StoredFeatureRunInvalid(RuntimeError):
    """A stored run row cannot be read: broken enum values, not a bad request."""


@dataclass(frozen=True)
class ResolvedFeatureRun:
    run: FeatureRunDomain
    source: RunSource


def run_applies_to_market(run_or_config: Any, market: str) -> bool:
    """True when the run may answer for *market* (empty: any market)."""
    universe_type = feature_run_universe_type(run_or_config)
    if universe_type is not None and universe_type != "market":
        return False
    normalized = (market or "").strip().upper()
    declared = feature_run_market(run_or_config)
    # A run without a declared market predates per-market publication.
    return not normalized or declared is None or declared == normalized


def resolve_published_run_for_market(
    uow: SqlUnitOfWork,
    market: str,
    *,
    allow_published_scan: bool = True,
    as_of_date: date | None = None,
) -> ResolvedFeatureRun | None:
    """Return the run that answers for *market*.

    With ``as_of_date`` only runs of that day qualify. Otherwise the market
    pointer wins, then the global pointer, then (when allowed) the newest
    released published run.
    """
    normalized = (market or "").strip().upper()

    def applies(run_or_config: Any) -> bool:
        return run_applies_to_market(run_or_config, normalized)

    if as_of_date is not None:
        run = _scan_published(uow, applies, FeatureRun.as_of_date == as_of_date)
        return ResolvedFeatureRun(run, "published_run") if run is not None else None

    pointers: list[tuple[str, RunSource]] = [(GLOBAL_POINTER_KEY, "global_pointer")]
    if normalized:
        pointers.insert(0, (f"{MARKET_POINTER_PREFIX}{normalized}", "market_pointer"))
    for key, source in pointers:
        run = _read(key, lambda: uow.feature_runs.get_latest_published(pointer_key=key))
        if run is not None and run.status == RunStatus.PUBLISHED and applies(run):
            return ResolvedFeatureRun(run, source)

    if allow_published_scan:
        run = _scan_published(uow, applies)
        if run is not None:
            return ResolvedFeatureRun(run, "published_run")
    return None


def resolve_published_run_for_symbol(
    uow: SqlUnitOfWork,
    symbol: str,
    *,
    market: str | None = None,
    allow_published_scan: bool = True,
) -> ResolvedFeatureRun | None:
    """Resolve the run for *symbol*'s market; pass ``market`` when it is known."""
    if market is None:
        market = (
            uow.session.query(StockUniverse.market)
            .filter(StockUniverse.active_filter(), StockUniverse.symbol == symbol.upper())
            .scalar()
        )
    return resolve_published_run_for_market(
        uow, market or "", allow_published_scan=allow_published_scan
    )


def previous_published_run_for_market(
    uow: SqlUnitOfWork, selected_run: Any
) -> FeatureRunDomain | None:
    """The newest released run of *selected_run*'s universe before it.

    Same market and same universe kind, so a run without a declared market is
    compared only with other such runs. A custom universe has no predecessor.
    """
    market = feature_run_market(selected_run)
    universe_type = feature_run_universe_type(selected_run)

    def same_universe(config: Any) -> bool:
        kind = feature_run_universe_type(config)
        return kind != "custom" and kind == universe_type and feature_run_market(config) == market

    return _scan_published(
        uow,
        same_universe,
        FeatureRun.id != selected_run.id,
        FeatureRun.as_of_date <= selected_run.as_of_date,
    )


def _scan_published(
    uow: SqlUnitOfWork, accepts: Callable[[Any], bool], *criteria: Any
) -> FeatureRunDomain | None:
    """Parse the newest published, released run whose raw config *accepts*."""
    released: set[int] = set()
    rollout: set[int] = set()
    for key, run_id in uow.session.query(FeatureRunPointer.key, FeatureRunPointer.run_id):
        if key == GLOBAL_POINTER_KEY or key.startswith(MARKET_POINTER_PREFIX):
            released.add(run_id)
        elif key.startswith(ROLLOUT_POINTER_PREFIX):
            rollout.add(run_id)

    rows = (
        uow.session.query(FeatureRun.id, FeatureRun.config_json)
        .filter(FeatureRun.status == RunStatus.PUBLISHED.value, *criteria)
        .order_by(FeatureRun.as_of_date.desc(), FeatureRun.id.desc())
        .limit(PUBLISHED_RUN_SCAN_LIMIT)
    )
    for run_id, config in rows:
        # A rollout staged before its config recorded the pointer key is still
        # known by the live rollout_rs pointer that targets it.
        staged = (feature_run_publish_pointer_key(config) or "").startswith(
            ROLLOUT_POINTER_PREFIX
        ) or run_id in rollout
        if accepts(config) and not (staged and run_id not in released):
            return _read(run_id, lambda: uow.feature_runs.get_run(run_id))
    return None


def _read(ref: Any, load: Callable[[], Any]) -> Any:
    try:
        return load()
    except ValueError as exc:
        # RunStatus/RunType reject stored values outside the enum: the request
        # was valid, the stored row is not.
        raise StoredFeatureRunInvalid(
            f"Stored feature run {ref} has an unknown status or run type"
        ) from exc

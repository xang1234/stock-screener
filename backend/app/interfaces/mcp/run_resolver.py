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

from sqlalchemy import and_, or_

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
_MARKET_WIDE_UNIVERSE_TYPES = frozenset({"market", "all"})
_VALID_STATUS_VALUES = frozenset(status.value for status in RunStatus)

RunSource = Literal["market_pointer", "global_pointer", "published_run"]


class StoredFeatureRunInvalid(RuntimeError):
    """A stored run row cannot be read: broken enum values, not a bad request."""


class MarketRunUnavailable(RuntimeError):
    """An explicitly requested market has no trustworthy publication."""


@dataclass(frozen=True)
class ResolvedFeatureRun:
    run: FeatureRunDomain
    source: RunSource


def run_applies_to_market(run_or_config: Any, market: str) -> bool:
    """True when the run may answer for *market* (empty: any market)."""
    universe_type = feature_run_universe_type(run_or_config)
    if universe_type is not None and universe_type not in _MARKET_WIDE_UNIVERSE_TYPES:
        return False
    normalized = (market or "").strip().upper()
    if not normalized:
        return True
    declared = feature_run_market(run_or_config)
    # Runs without a declared market predate per-market publication (US-only).
    if declared is None:
        return normalized == "US"
    return declared == normalized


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
        row = (
            uow.session.query(FeatureRun.id, FeatureRun.status, FeatureRun.config_json)
            .join(FeatureRunPointer, FeatureRunPointer.run_id == FeatureRun.id)
            .filter(FeatureRunPointer.key == key)
            .first()
        )
        if row is None:
            continue
        run_id, status, config = row
        if not applies(config):
            continue
        if status != RunStatus.PUBLISHED.value and status in _VALID_STATUS_VALUES:
            continue
        run = _read(key, lambda: uow.feature_runs.get_run(run_id))
        if run is not None and run.status == RunStatus.PUBLISHED:
            return ResolvedFeatureRun(run, source)

    if allow_published_scan:
        run = _scan_published(uow, applies)
        if run is not None:
            return ResolvedFeatureRun(run, "published_run")
    return None


def resolve_latest_published_run(
    uow: SqlUnitOfWork,
    *,
    as_of_date: date | None = None,
) -> FeatureRunDomain | None:
    """Return the newest published, released market-wide run of any market."""
    criteria = (FeatureRun.as_of_date == as_of_date,) if as_of_date is not None else ()
    return _scan_published(uow, lambda config: run_applies_to_market(config, ""), *criteria)


def resolve_default_published_run(
    uow: SqlUnitOfWork,
    *,
    as_of_date: date | None = None,
) -> FeatureRunDomain | None:
    """Return the run that answers when the caller names no market.

    The US run comes first (a market-less legacy run counts as US), so another
    market finishing later never displaces it. Only an install that has never
    published a US run falls back to the newest run of any market.
    """
    resolved = resolve_published_run_for_market(uow, "US", as_of_date=as_of_date)
    if resolved is not None:
        return resolved.run
    if as_of_date is not None and resolve_published_run_for_market(uow, "US") is not None:
        # A US install with no US run that day: another market's run is no answer.
        return None
    return resolve_latest_published_run(uow, as_of_date=as_of_date)


def resolve_strict_market_run(uow: SqlUnitOfWork, market: str) -> FeatureRunDomain:
    """Return the run *market*'s canonical pointer names, verified; never a substitute.

    Raises MarketRunUnavailable when the pointer is missing or its run is not a
    published market-universe run of *market*.
    """
    key = f"{MARKET_POINTER_PREFIX}{market}"
    run = _read(key, lambda: uow.feature_runs.get_latest_published(pointer_key=key))
    if run is None or run.status != RunStatus.PUBLISHED:
        raise MarketRunUnavailable("Requested market has no valid published pointer")
    config = run.config
    if not isinstance(config, dict) or config.get("universe_type") != "market":
        raise MarketRunUnavailable("Market publication lacks a verified market universe")
    universe = config.get("universe")
    if universe is not None and not isinstance(universe, dict):
        raise MarketRunUnavailable("Market publication has invalid universe metadata")
    # ``universe.market`` is the evidence that identifies the run's market. A
    # flat ``market`` key alone does not, so it can only contradict, never
    # substitute.
    flat_market = config.get("market")
    normalized_flat = flat_market.strip().upper() if isinstance(flat_market, str) else flat_market
    if feature_run_market(run) != market or (
        normalized_flat is not None and normalized_flat != market
    ):
        raise MarketRunUnavailable("Stored publication market is missing or inconsistent")
    return run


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


def _same_universe_predicate(reference_run: Any) -> Callable[[Any], bool]:
    market = feature_run_market(reference_run)
    universe_type = feature_run_universe_type(reference_run)

    def same_universe(config: Any) -> bool:
        kind = feature_run_universe_type(config)
        if kind is not None and kind not in _MARKET_WIDE_UNIVERSE_TYPES:
            return False
        return kind == universe_type and feature_run_market(config) == market

    return same_universe


def latest_published_run_for_same_universe(
    uow: SqlUnitOfWork, reference_run: Any
) -> FeatureRunDomain | None:
    """The newest released run of *reference_run*'s market and universe kind."""
    market = feature_run_market(reference_run)
    if market is not None:
        resolved = resolve_published_run_for_market(uow, market)
        return resolved.run if resolved is not None else None
    return _scan_published(uow, _same_universe_predicate(reference_run))


def previous_published_run_for_market(
    uow: SqlUnitOfWork, selected_run: Any
) -> FeatureRunDomain | None:
    """The newest released run of *selected_run*'s universe before it.

    Same market and same universe kind, so a run without a declared market is
    compared only with other such runs. A custom universe has no predecessor.
    """
    return _scan_published(
        uow,
        _same_universe_predicate(selected_run),
        or_(
            FeatureRun.as_of_date < selected_run.as_of_date,
            and_(
                FeatureRun.as_of_date == selected_run.as_of_date,
                FeatureRun.id < selected_run.id,
            ),
        ),
    )


def _scan_published(
    uow: SqlUnitOfWork, accepts: Callable[[Any], bool], *criteria: Any
) -> FeatureRunDomain | None:
    """Parse the newest published, released run whose raw config *accepts*."""
    released_global: set[int] = set()
    released_by_market: dict[str, set[int]] = {}
    rollout: set[int] = set()
    for key, run_id in uow.session.query(FeatureRunPointer.key, FeatureRunPointer.run_id):
        if key == GLOBAL_POINTER_KEY:
            released_global.add(run_id)
        elif key.startswith(MARKET_POINTER_PREFIX):
            pointer_market = key[len(MARKET_POINTER_PREFIX) :].strip().upper()
            if pointer_market:
                released_by_market.setdefault(pointer_market, set()).add(run_id)
        elif key.startswith(ROLLOUT_POINTER_PREFIX):
            rollout.add(run_id)

    last_cursor: tuple[date, int] | None = None
    while True:
        query = uow.session.query(
            FeatureRun.id, FeatureRun.as_of_date, FeatureRun.config_json
        ).filter(FeatureRun.status == RunStatus.PUBLISHED.value, *criteria)
        if last_cursor is not None:
            last_date, last_id = last_cursor
            query = query.filter(
                or_(
                    FeatureRun.as_of_date < last_date,
                    and_(FeatureRun.as_of_date == last_date, FeatureRun.id < last_id),
                )
            )
        batch = (
            query.order_by(FeatureRun.as_of_date.desc(), FeatureRun.id.desc())
            .limit(PUBLISHED_RUN_SCAN_LIMIT)
            .all()
        )
        if not batch:
            return None
        for run_id, _as_of_date, config in batch:
            if not accepts(config):
                continue
            # A rollout staged before its config recorded the pointer key is still
            # known by the live rollout_rs pointer that targets it.
            staged = (feature_run_publish_pointer_key(config) or "").startswith(
                ROLLOUT_POINTER_PREFIX
            ) or run_id in rollout
            if staged:
                run_market = feature_run_market(config)
                is_released = run_id in released_global or (
                    run_market is not None and run_id in released_by_market.get(run_market, ())
                )
                if not is_released:
                    continue
            return _read(run_id, lambda: uow.feature_runs.get_run(run_id))
        if len(batch) < PUBLISHED_RUN_SCAN_LIMIT:
            return None
        last_cursor = (batch[-1][1], batch[-1][0])


def _read(ref: Any, load: Callable[[], Any]) -> Any:
    try:
        return load()
    except ValueError as exc:
        # RunStatus/RunType reject stored values outside the enum: the request
        # was valid, the stored row is not.
        raise StoredFeatureRunInvalid(
            f"Stored feature run {ref} has an unknown status or run type"
        ) from exc

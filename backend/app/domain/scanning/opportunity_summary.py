"""Typed aggregate contract shared by opportunity-state consumers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

from .opportunity_state import ActionState

OPPORTUNITY_STATE_SUMMARY_SCHEMA_VERSION = 1


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _unwrap_zero_dim_scalar(value: Any) -> Any:
    """Unwrap 0-d numpy-style scalars via ``.item()`` without importing numpy.

    Matches ``json_safe`` / ``convert_numpy_types``: 1-d arrays like
    ``np.array([True])`` serialize as JSON arrays rather than scalars, so only
    0-d scalars (``shape == ()``) are unwrapped.
    """
    if (
        not isinstance(value, (bool, int, float, str, bytes))
        and getattr(value, "shape", None) == ()
        and callable(getattr(value, "item", None))
    ):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def is_correction_survivor_value(value: Any) -> bool:
    """Match SQL ``lower(details ->> 'correction_survivor') IN ('true', '1')``."""
    value = _unwrap_zero_dim_scalar(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    if isinstance(value, str):
        return value.lower() in ("true", "1")
    return False


def _parse_action_state(value: Any) -> ActionState | None:
    value = _unwrap_zero_dim_scalar(value)
    if not isinstance(value, str):
        return None
    try:
        return ActionState(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class OpportunityStateSummary:
    rows_total: int
    survivor_count: int
    action_state_counts: Mapping[ActionState, int]
    survivor_action_state_counts: Mapping[ActionState, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "action_state_counts",
            MappingProxyType(
                {
                    state: int(self.action_state_counts.get(state, 0))
                    for state in ActionState
                }
            ),
        )
        object.__setattr__(
            self,
            "survivor_action_state_counts",
            MappingProxyType(
                {
                    state: int(self.survivor_action_state_counts.get(state, 0))
                    for state in ActionState
                }
            ),
        )

    def __reduce__(self) -> tuple[Any, ...]:
        """Support ``pickle`` and ``copy.deepcopy`` despite ``MappingProxyType`` fields."""
        return (
            type(self),
            (
                self.rows_total,
                self.survivor_count,
                dict(self.action_state_counts),
                dict(self.survivor_action_state_counts),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a versioned JSON-compatible payload for run stats."""
        return {
            "schema_version": OPPORTUNITY_STATE_SUMMARY_SCHEMA_VERSION,
            "rows_total": int(self.rows_total),
            "survivor_count": int(self.survivor_count),
            "action_state_counts": {
                state.value: int(self.action_state_counts[state])
                for state in ActionState
            },
            "survivor_action_state_counts": {
                state.value: int(self.survivor_action_state_counts[state])
                for state in ActionState
            },
        }

    @classmethod
    def from_dict(cls, payload: Any) -> OpportunityStateSummary | None:
        """Parse and validate a persisted payload, or return ``None`` on mismatch.

        Returning ``None`` lets readers fall back to SQL aggregation for legacy
        runs, schema version bumps, new ``ActionState`` members, or corrupted
        JSON without failing the request.
        """
        if not isinstance(payload, Mapping):
            return None
        schema_version = payload.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or schema_version != OPPORTUNITY_STATE_SUMMARY_SCHEMA_VERSION
        ):
            return None

        rows_total = payload.get("rows_total")
        survivor_count = payload.get("survivor_count")
        raw_state_counts = payload.get("action_state_counts")
        raw_survivor_counts = payload.get("survivor_action_state_counts")

        if (
            not _is_non_negative_int(rows_total)
            or not _is_non_negative_int(survivor_count)
            or survivor_count > rows_total
            or not isinstance(raw_state_counts, Mapping)
            or not isinstance(raw_survivor_counts, Mapping)
        ):
            return None

        action_state_counts: dict[ActionState, int] = {}
        survivor_action_state_counts: dict[ActionState, int] = {}
        for state in ActionState:
            if state.value not in raw_state_counts or state.value not in raw_survivor_counts:
                return None
            state_count = raw_state_counts[state.value]
            survivor_state_count = raw_survivor_counts[state.value]
            if (
                not _is_non_negative_int(state_count)
                or not _is_non_negative_int(survivor_state_count)
                or survivor_state_count > state_count
            ):
                return None
            action_state_counts[state] = state_count
            survivor_action_state_counts[state] = survivor_state_count

        known_state_total = sum(action_state_counts.values())
        known_survivor_total = sum(survivor_action_state_counts.values())
        if (
            known_state_total > rows_total
            or known_survivor_total > survivor_count
            or (known_state_total - known_survivor_total)
            > (rows_total - survivor_count)
        ):
            return None

        return cls(
            rows_total=rows_total,
            survivor_count=survivor_count,
            action_state_counts=action_state_counts,
            survivor_action_state_counts=survivor_action_state_counts,
        )


class OpportunityStateSummaryAccumulator:
    """Track per-symbol opportunity state across chunked upserts for one run.

    Keyed by symbol so duplicate upserts within a run overwrite prior state,
    matching ``stock_feature_daily`` primary-key semantics ``(run_id, symbol)``.
    """

    def __init__(self) -> None:
        self._by_symbol: dict[str, tuple[ActionState | None, bool]] = {}

    def record(self, symbol: str, details: Mapping[str, Any] | None) -> None:
        source = details if isinstance(details, Mapping) else {}
        state = _parse_action_state(source.get("action_state"))
        is_survivor = is_correction_survivor_value(source.get("correction_survivor"))
        self._by_symbol[symbol] = (state, is_survivor)

    def build(self) -> OpportunityStateSummary:
        rows_total = len(self._by_symbol)
        survivor_count = 0
        action_state_counts: dict[ActionState, int] = {state: 0 for state in ActionState}
        survivor_action_state_counts: dict[ActionState, int] = {
            state: 0 for state in ActionState
        }

        for state, is_survivor in self._by_symbol.values():
            if is_survivor:
                survivor_count += 1
            if state is not None:
                action_state_counts[state] += 1
                if is_survivor:
                    survivor_action_state_counts[state] += 1

        return OpportunityStateSummary(
            rows_total=rows_total,
            survivor_count=survivor_count,
            action_state_counts=action_state_counts,
            survivor_action_state_counts=survivor_action_state_counts,
        )


class OpportunityStateSummaryReader(Protocol):
    def for_scan(self, scan_id: str) -> OpportunityStateSummary: ...

    def for_feature_run(self, run_id: int) -> OpportunityStateSummary: ...

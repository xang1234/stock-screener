"""Shared serialization helpers for the infrastructure layer.

These utilities handle type conversions between external libraries (numpy,
pandas) and Python-native types suitable for JSON/SQLAlchemy persistence.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from numbers import Integral, Real
from typing import Any, Optional

from app.domain.common.normalization import normalize_string_list


def finite_float_or_none(value: Any) -> float | None:
    """Return a finite float, or ``None`` for missing/non-finite values."""
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _numpy_native(value: Any) -> Any:
    try:
        import numpy as np
    except ImportError:
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


try:
    import numpy as _np

    _NUMPY_FLOAT_TYPES = frozenset({_np.float64, _np.float32})
    _NUMPY_INT_TYPES = frozenset({_np.int64, _np.int32})
    _NUMPY_BOOL_TYPE = _np.bool_
except ImportError:  # pragma: no cover - numpy is a runtime dependency
    _NUMPY_FLOAT_TYPES = _NUMPY_INT_TYPES = frozenset()
    _NUMPY_BOOL_TYPE = None


def json_safe(value: Any, *, stringify_keys: bool = True) -> Any:
    """Convert a value tree into strict JSON-compatible primitives."""
    # Exact-type fast paths for the values scan results are made of (#465):
    # they skip the per-call numpy import, the numbers-ABC checks and pd.isna.
    # Anything else (subclasses, other numpy/pandas types, dates) takes the
    # generic path below, with identical results.
    kind = type(value)
    if kind is str or kind is bool or value is None:
        return value
    if kind is float:
        return value if math.isfinite(value) else None
    if kind is int:
        return value
    if kind is dict:
        return {
            str(key) if stringify_keys else key: json_safe(item, stringify_keys=stringify_keys)
            for key, item in value.items()
        }
    if kind is list or kind is tuple:
        return [json_safe(item, stringify_keys=stringify_keys) for item in value]
    if kind in _NUMPY_FLOAT_TYPES:
        number = float(value)
        return number if math.isfinite(number) else None
    if kind in _NUMPY_INT_TYPES:
        return int(value)
    if kind is _NUMPY_BOOL_TYPE:
        return bool(value)

    value = _numpy_native(value)
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {
            str(key) if stringify_keys else key: json_safe(item, stringify_keys=stringify_keys)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item, stringify_keys=stringify_keys) for item in value]
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def sanitize_sparkline(value: Any) -> Optional[list[float]]:
    """Return a finite-float list, or ``None`` if any element is null/non-finite.

    Sparkline payloads serialised through ``convert_numpy_types`` get NaN/Inf
    rewritten to ``None``, which then fails ``List[float]`` validation in the
    response schemas.  Collapsing the whole sparkline to ``None`` keeps the
    surrounding row exportable.
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        return None
    sanitized: list[float] = []
    for element in value:
        if element is None:
            return None
        try:
            as_float = float(element)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(as_float):
            return None
        sanitized.append(as_float)
    return sanitized


def coerce_bool_or_false(value: object) -> bool:
    """Normalize optional persisted/filter booleans to a strict bool."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def convert_numpy_types(obj: object) -> object:
    """Recursively convert numpy/pandas types to native Python types.

    Handles: numpy scalars (bool, int, float), ndarrays, NaN/Inf → None,
    datetime/date → ISO string.  Safe to call even when numpy is not
    installed — falls through to the identity return.
    """
    return json_safe(obj, stringify_keys=False)


def vcp_num_bases_from_details(d: dict[str, Any]) -> int | None:
    """Read the persisted Minervini VCP base count, or ``None`` when absent.

    The scan result assembler stores the detector output under
    ``details.screeners.minervini.details.full_analysis.vcp.num_bases``;
    ``table_details()`` drops ``details`` and keeps the count as a top-level
    ``vcp_num_bases``, read first. This helper only reads those stored
    values — it never infers a count from
    ``vcp_detected`` nor from the length of any candidate list, and it never
    recomputes the pattern. A missing intermediate object, a non-mapping node,
    or a non-integral ``num_bases`` yields ``None``. A base count is a count, so
    a negative value is rejected as well; zero stays valid.
    """
    count = _base_count(d.get("vcp_num_bases"))
    if count is not None:
        return count
    node: Any = d
    for key in (
        "details",
        "screeners",
        "minervini",
        "details",
        "full_analysis",
        "vcp",
        "num_bases",
    ):
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return _base_count(node)


def _base_count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        count = value
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    else:
        return None
    return count if count >= 0 else None

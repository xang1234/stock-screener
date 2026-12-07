"""FeatureRun metadata helpers.

Each helper accepts an ORM ``FeatureRun`` (``config_json``), a
``FeatureRunDomain`` (``config``) or the raw config dict itself.
"""

from __future__ import annotations

from typing import Any


def _config(run: Any) -> dict[str, Any]:
    if isinstance(run, dict):
        return run
    config = getattr(run, "config_json", None)
    if config is None:
        config = getattr(run, "config", None)
    return config if isinstance(config, dict) else {}


def _text(value: Any) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def feature_run_market(run: Any) -> str | None:
    universe = _config(run).get("universe")
    if isinstance(universe, dict):
        market = universe.get("market")
        if market is not None:
            normalized = str(market).strip().upper()
            return normalized or None
    return None


def feature_run_publish_pointer_key(run: Any) -> str | None:
    return _text(_config(run).get("publish_pointer_key"))


def feature_run_universe_type(run: Any) -> str | None:
    universe_type = _text(_config(run).get("universe_type"))
    return universe_type.lower() if universe_type else None

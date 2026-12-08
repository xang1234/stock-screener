"""Stored rows found by the name or id a caller typed."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func
from sqlalchemy.orm import Session


def resolve_named(db: Session, model: type[Any], name_or_id: str) -> Any:
    """Find a watchlist or preset row by id, exact name (any case), then literal substring."""
    needle = name_or_id.strip()
    query = db.query(model)
    if needle.isdigit():
        row = query.filter(model.id == int(needle)).first()
        if row is not None:
            return row
    exact = query.filter(func.lower(model.name) == needle.lower()).first()
    if exact is not None:
        return exact
    escaped = escape_like_pattern(needle)
    return (
        query.filter(model.name.ilike(f"%{escaped}%", escape="\\"))
        .order_by(model.position.asc())
        .first()
    )


def escape_like_pattern(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

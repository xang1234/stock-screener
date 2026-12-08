"""Literal SQL LIKE patterns shared by query adapters."""


def escape_like(value: str) -> str:
    """Escape LIKE metacharacters so ``value`` matches literally with ``ESCAPE '\\'``."""

    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def literal_contains_pattern(value: str) -> str:
    """Wrap text for a contains search while escaping LIKE metacharacters."""

    return f"%{escape_like(value)}%"


__all__ = ["escape_like", "literal_contains_pattern"]

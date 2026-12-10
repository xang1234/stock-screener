"""Return freed heap pages from a worker process to the OS."""

from __future__ import annotations

import ctypes
import gc
import logging
import sys


logger = logging.getLogger(__name__)


def _load_malloc_trim():
    """glibc's malloc_trim, or None off Linux or on a libc without it (musl)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None
    malloc_trim.argtypes = [ctypes.c_size_t]
    malloc_trim.restype = ctypes.c_int
    return malloc_trim


_malloc_trim = _load_malloc_trim()


def release_process_memory() -> None:
    """Collect cycles, then let glibc give freed pandas/SQLAlchemy arenas back."""
    collected = gc.collect()
    if _malloc_trim is not None:
        _malloc_trim(0)
    logger.debug("Collected %d objects", collected)

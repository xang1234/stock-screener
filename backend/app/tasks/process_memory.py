"""Return freed heap pages from a worker process to the OS."""

from __future__ import annotations

import gc
import logging
import sys


logger = logging.getLogger(__name__)


def release_process_memory() -> None:
    """Collect cycles, then let glibc give freed pandas/SQLAlchemy arenas back."""
    collected = gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            malloc_trim = getattr(ctypes.CDLL("libc.so.6"), "malloc_trim", None)
            if malloc_trim is not None:
                malloc_trim(0)
        except Exception:
            logger.debug("malloc_trim unavailable", exc_info=True)
    logger.debug("Collected %d objects", collected)

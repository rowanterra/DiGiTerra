"""Keep the memory of a long session low on Linux.

The C library of Linux gives each thread a memory area of its own and keeps the area after the thread has
ended. Each run has a thread, so 30 runs on a small table held 1.8 GB, and the same runs with two areas
held 0.56 GB (2026-12-29).
"""

import ctypes
import os
import sys

_M_ARENA_MAX = -8  # malloc.h
MEMORY_AREAS = 2


def keep_few_memory_areas() -> bool:
    """Limit the memory areas of this process. True when the C library took the limit.

    A number that the person set in MALLOC_ARENA_MAX stays.
    """
    if not sys.platform.startswith("linux") or os.environ.get("MALLOC_ARENA_MAX"):
        return False
    try:
        return bool(ctypes.CDLL(None).mallopt(_M_ARENA_MAX, MEMORY_AREAS))
    except (AttributeError, OSError):
        return False  # a C library without this setting, such as musl

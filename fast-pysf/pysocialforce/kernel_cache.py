"""Opt-in switch for reusing compiled simulation kernels across processes.

Compiled rounding depends on which kernels a process compiled first, and workflows compile
them in different orders. A cache shared by different workflows would let the first writer
decide the bytes of later runs, so disk caching stays off unless a job selects it.
"""

import os

DISK_CACHE_ENV = "ROBOT_SF_NUMBA_DISK_CACHE"
# Read once at import: Numba binds ``cache=`` when the decorators run.
DISK_CACHE: bool = os.environ.get(DISK_CACHE_ENV, "") == "1"

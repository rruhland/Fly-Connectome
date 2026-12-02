"""Optional exact acceleration for TT243's new far paddle flight ranking only."""

import ctypes
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt243_full_table_opponent as wide

ORIGINAL = wide._rank


@lru_cache(maxsize=1)
def kernel():
    work = TemporaryDirectory(prefix="tt253-bounce-screen-")
    lib = Path(work.name) / "screen.so"
    try:
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)],
                       check=True, capture_output=True)
        f = ctypes.CDLL(str(lib)).bounce_screen
        p, d = ctypes.c_void_p, ctypes.c_double
        f.argtypes = [p, p, p, p, ctypes.c_int, d, d, d, d, d, d, d, p]
        f.restype = None
        return work, f
    except (OSError, subprocess.SubprocessError):
        work.cleanup()
        return None


def rank(out, target, *, half_width, half_length):
    n = len(out[0])
    if (not 0 < n <= 10_000 or np.shape(target) != (4,) or len(out) != 3
            or any(np.shape(v) != (n, 3) or np.asarray(v).dtype != np.float64 for v in out)
            or not all(np.isfinite(v).all() for v in (*out, target)) or kernel() is None):
        return ORIGINAL(out, target, half_width=half_width, half_length=half_length)
    inputs = [np.ascontiguousarray(a, dtype=np.float64) for a in (*out, target)]
    scores = np.empty(n, dtype=np.float64)
    kernel()[1](*(v.ctypes.data for v in inputs), n, wide.DRAG, wide.LIFT, wide.SPIN_DECAY,
                wide.NET_TOP, wide.TABLE_TOP, half_width, half_length, scores.ctypes.data)
    return scores


@contextmanager
def enabled():
    """Keep modified caller ranking functions and unsupported environments intact."""
    if wide._rank is not ORIGINAL or kernel() is None:
        yield
    else:
        with patch.object(wide, "_rank", rank):
            yield

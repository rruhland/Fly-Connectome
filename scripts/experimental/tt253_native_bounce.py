"""Execute TT243's isolated MuJoCo collision-verification loop inside a single native call."""

import ctypes
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from . import tt243_full_table_opponent as wide
from .tt4_arena import BALL_MASS, BALL_INERTIA, SPIN_DECAY

ORIGINAL = wide.native_bounce


@lru_cache(maxsize=1)
def kernel():
    work = TemporaryDirectory(prefix="tt253-native-far-")
    root = Path(wide.mujoco.__file__).parent
    output = Path(work.name) / "flight.so"
    try:
        library = next(root.glob("libmujoco.so.*"))
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        "-I", str(root / "include"), str(Path(__file__).with_suffix(".cpp")), str(library),
                        f"-Wl,-rpath,{root}", "-o", str(output)], check=True, capture_output=True)
        f = ctypes.CDLL(str(output)).first_bounce
        p, i, d = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        f.argtypes = [p, p, p, i, i, i, d, d, d, d, d, d, d, p]
        f.restype = ctypes.c_bool
        return work, f
    except (OSError, subprocess.SubprocessError, StopIteration):
        work.cleanup()
        return None


def bounce(flight, departure, *, half_width, half_length):
    m, d = flight.model, flight.data
    if (kernel() is None or (m.nq, m.nv, m.nbody) != (7, 6, 2) or d.qpos.dtype != np.float64
            or not hasattr(d, "_address") or not hasattr(m, "_address")):
        return ORIGINAL(flight, departure, half_width=half_width, half_length=half_length)
    wide.mujoco.mj_resetData(m, d)
    d.qpos[:3], d.qvel[:3], d.qvel[3:] = departure
    wide.mujoco.mj_forward(m, d)
    ids = np.array(sorted(flight.surface), dtype=np.intc)
    result = np.empty(3)
    accepted = kernel()[1](
        m._address, d._address, ids.ctypes.data, len(ids), flight.net, round(1.05/flight.dt),
        half_width, half_length, wide.TABLE_HEIGHT, wide.BALL_RADIUS, -BALL_MASS*wide.DRAG,
        BALL_MASS*wide.LIFT, -BALL_INERTIA*SPIN_DECAY, result.ctypes.data,
    )
    return result if accepted else None


@contextmanager
def enabled():
    if wide.native_bounce is not ORIGINAL or kernel() is None:
        yield
    else:
        with patch.object(wide, "native_bounce", bounce):
            yield

"""Standalone CL2079 pitch simulation. No device, policy, practice or geometry."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
from weakref import finalize

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "artifacts/cl2079_wrist_clock"
AXES = ("shoulder", "elbow", "wrist")
SCALE = 360. / 4096.
FIELDS = ("delay_ms", "omega", "damping", "slack", "bias", "gain", "acceleration", "reaction")
COLUMNS = [f"{a}_{k}" for a in AXES for k in FIELDS] + ["first_order", "positive_ms", "coalesce_ms"]


@lru_cache(maxsize=1)
def _native():
    with tempfile.TemporaryDirectory(prefix="wrist79-") as d:
        binary = str(Path(d) / "simulation.so")
        subprocess.run(["c++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
                        str(Path(__file__).with_suffix(".cpp")), "-o", binary], check=True)
        lib = ct.CDLL(binary)
    array = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.w79_new.restype = ct.c_void_p
    lib.w79_new.argtypes = []
    lib.w79_free.restype = None
    lib.w79_free.argtypes = [ct.c_void_p]
    lib.w79_step.argtypes = [ct.c_void_p, array, array, ct.c_double, array]
    lib.w79_run.argtypes = [array, array, ct.c_int, array]
    return lib


def bodies(path=ROOT / "bodies.json"):
    data = json.loads(Path(path).read_text())
    if data["columns"] != COLUMNS:
        raise ValueError("Body schema mismatch")
    return {k: np.array(v, dtype=np.float64) for k, v in data["bodies"].items()}


def _law(body):
    values = np.require(body, dtype=np.float64, requirements="CA")
    if values.shape != (len(COLUMNS),):
        raise ValueError("Expected a packed pitch response")
    return values


class Clock:
    """Pitch counts relative to Ready. Keep one clock for the entire movement."""

    def __init__(self, body):
        self._params = _law(body).copy()
        self._params.flags.writeable = False
        self._lib = _native()
        self._state = self._lib.w79_new()
        finalize(self, self._lib.w79_free, self._state)
        self._out = np.zeros(6)

    def step(self, target, dt=.010):
        """Advance by dt seconds with the absolute reference offsets held."""
        u = np.require(target, dtype=np.float64, requirements="CA")
        if u.shape != (3,):
            raise ValueError("Expected shoulder, elbow and wrist offsets")
        if self._lib.w79_step(self._state, self._params, u, dt, self._out):
            raise ValueError("Invalid simulation body, time or reference")
        return self._out[:3].copy()

    @property
    def velocity(self):
        """Simulator truth in counts/s. Never pass to the learner."""
        return self._out[3:].copy()


def replay(body, rows):
    """Rows are reset flag, pre/post receipt seconds and three total offsets."""
    batch = np.require(rows, dtype=np.float64, requirements="CA")
    if (batch.ndim != 2 or batch.shape[1] != 6 or not len(batch)
            or not np.isfinite(batch).all() or (batch[:, 1:3] < 0).any()
            or not np.isin(batch[:, 0], [0., 1.]).all()):
        raise ValueError("Invalid replay")
    result = np.empty((len(batch), 3))
    if _native().w79_run(_law(body), batch, len(batch), result):
        raise ValueError("Invalid simulation body, time or reference")
    return result

"""CL1989. Optional native loops for two isolated opponent checks on the CL1979 court."""
from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import court_speed

SOURCES = {
    "tt29_partner.py": "eee220b30218edca9dc0b01cd6aab35009b3e37c4ee8c493a5ad4a53c8795588",
    "tt316_native_driver.py": "84e15fd5bdd35bbea425d263a7bf6cc245e1094fe9ca61352ca34e7633b46d87",
    "tt316_exact_far_drive.cpp": "f283337f99ae64c21a30d655bd1444829b2f153b720c6f8e579c2dcf115b69bd",
    "tt1220_clamp_guard.py": "4aabbb956425cc83a034839044e1219f9cfcf24504782361f80b2c3401687ce9",
}


@lru_cache(maxsize=1)
def build():
    import mujoco
    from scripts.experimental import tt29_partner as partner
    for name, digest in SOURCES.items():
        if sha256(Path(partner.__file__).with_name(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Changed binding dependency {name}")
    pkg = Path(mujoco.__file__).parent
    work = TemporaryDirectory(prefix="cl1989-")
    path = Path(work.name)/"loops.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    "-I", str(pkg/"include"), str(Path(__file__).with_suffix(".cpp")),
                    str(pkg/"libmujoco.so.3.17.0"), f"-Wl,-rpath,{pkg}", "-o", str(path)], check=True)
    lib = ct.CDLL(str(path))
    p, d, i = ct.c_void_p, ct.c_double, ct.c_int
    lib.approach.argtypes = [p]*4 + [d]*4 + [p]*4
    lib.approach.restype = i
    lib.stand.argtypes = [p, p, p, i, i]
    lib.stand.restype = i
    return lib, work


def evidence(data, result):
    """Diagnostic byte equality, including signed zeros and terminal state."""
    fields = ("qpos", "qvel", "qacc", "xfrc_applied")
    state = [data.time.hex(), data.ncon, *(getattr(data, k).tobytes() for k in fields)]
    if isinstance(result, tuple):
        return state + [(v.shape, v.dtype, v.tobytes()) for v in result]
    return state + [json.dumps(result, allow_nan=False, sort_keys=True)]


@contextmanager
def enabled(*, audit=False):
    """Wrap the ordinary CL1979 entry point in a dedicated single-worker process."""
    import mujoco
    import numpy as np
    from scripts.experimental import tt29_partner as plant, tt316_native_driver as far
    from scripts.experimental import tt1220_clamp_guard as fixture

    stock = plant.IsolatedImpact.verify_approach
    original = fixture.Guard.collision
    counts = Counter()
    scales = (ct.c_double*3)(-plant.BALL_MASS*plant.DRAG, plant.BALL_MASS*plant.LIFT,
                             -plant.BALL_INERTIA*plant.SPIN_DECAY)

    def compare(result, method, key, obj, *args):
        counts[key] += 1
        if audit:
            actual = evidence(obj.data, result)
            expected = evidence(obj.data, method(obj, *args))
            if actual != expected:
                raise ValueError(f"Changed isolated {key} result or terminal state")
            counts[key+"_checked"] += 1
        return result

    def verify(self, incoming, stroke):
        m, d, drive, dt = self.model, self.data, plant._drive, self.dt
        if (type(drive) is not far.Driver or drive.native is None or type(stroke) is not plant.Stroke
                or (m.nq, m.nv, m.nbody) != (14, 12, 3) or d.qpos.dtype != np.float64
                or not 0 < dt < 1 or not 0 < incoming[0] <= stroke.eta < 10):
            counts["original_approach"] += 1
            return stock(self, incoming, stroke)
        target = (drive.address(stroke.coefficients, (6, 3)), drive.address(stroke.center, (3,)),
                  drive.address(stroke.velocity, (3,)), drive.address(stroke.orientation, (4,)))
        if None in target:
            counts["original_approach"] += 1
            return stock(self, incoming, stroke)
        now = stroke.start + incoming[0]
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qvel[:6] = incoming[1:4], incoming[4:10]
        center = stroke.translation(now)[0]
        back = stroke.translation(now - dt)[0]
        d.qpos[7:10], d.qpos[10:14] = center, stroke.orientation
        d.qvel[6:9] = (center-back)/dt
        mujoco.mj_forward(m, d)
        n = kernel.approach(m._address, d._address, scales, drive.native, now, dt,
                            stroke.start, stroke.eta, *target)
        if not n:
            raise ValueError("TT316 drive refused this forecast")
        if not audit:
            drive.stroke, drive.target = stroke, target
            drive.fast_calls += abs(n)
        result = None if n < 0 else (d.qpos[:3].copy(), d.qvel[:3].copy(),
                                     plant._world_spin(d.qvel[3:6], d.qpos[3:7]))
        return compare(result, stock, "approach", self, incoming, stroke)

    def collision(self, position, velocity, spin, duration):
        m, d = self.model, self.data
        if (len(self.fixed) != 1 or (m.nq, m.nv, m.nbody) != (7, 6, 2)
                or d.qpos.dtype != np.float64 or not 0 < self.dt < 1 or not 0 < duration < 10):
            counts["original_stand"] += 1
            return original(self, position, velocity, spin, duration)
        fixed, = self.fixed
        mujoco.mj_resetData(m, d)
        d.qpos[:3], d.qvel[:3], d.qvel[3:] = position, velocity, spin
        mujoco.mj_forward(m, d)
        i = kernel.stand(m._address, d._address, scales, round(duration/self.dt), fixed)
        result = None
        if i >= 0:
            counts["intersections"] += 1
            result = dict(collider=m.geom(int(fixed)).name, time=float(d.time),
                          location=d.contact[i].pos.tolist())
        return compare(result, original, "stand", self, position, velocity, spin, duration)

    with court_speed.enabled():
        kernel, _ = build()
        with (patch.object(plant.IsolatedImpact, "verify_approach", verify),
              patch.object(fixture.Guard, "collision", collision)):
            yield counts

"""CL2084. Geometry of a moving blade and an attached camera in simulation."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "artifacts/cl2084_blade_clock"
NAMES = ("rigid", "desk_shift", "desk_pitch", "mild", "strong", "blade_only")
CPP = Path(__file__).with_suffix(".cpp")
ARRAY = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))


def compile_source(source):
    with tempfile.TemporaryDirectory(prefix="blade84-") as folder:
        out = str(Path(folder) / "model.so")
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                        "-I", str(CPP.parent), "-x", "c++", "-", "-o", out],
                       check=True, input=source.encode())
        return ct.CDLL(out)


@lru_cache(maxsize=1)
def library():
    lib = compile_source(CPP.read_text())
    lib.b84_motion.argtypes = [ct.c_int, ARRAY, ARRAY, ct.c_int, ARRAY]
    return lib


def motion(name, speed, dt):
    """Resolve the normal, longitudinal, pitch and lens-coupling columns."""
    v = np.require(speed, dtype=float, requirements="CA")
    t = np.require(np.broadcast_to(dt, v.shape), dtype=float, requirements="CA")
    if v.ndim != 1 or not len(v):
        raise ValueError("Missing vertical speeds")
    out = np.empty((len(v), 4))
    if library().b84_motion(NAMES.index(name), v, t, len(v), out):
        raise ValueError("Blade motion outside local model")
    return out


def frame(base, normal, shift):
    """Return face center, face axes, gripper center and gripper axes.

    The gripper transform uses a virtual origin at the nominal blade center.
    A fixed camera offset from that origin stays expressed in gripper axes.
    """
    b, z, s = (np.asarray(v, dtype=float) for v in (base, normal, shift))
    if (b.ndim != 2 or b.shape[1] != 3 or z.shape != b.shape or s.shape != (len(b), 4)
            or not all(np.isfinite(x).all() for x in (b, z, s))
            or not np.isin(s[:, 3], (0., 1.)).all()
            or not np.allclose(np.linalg.norm(z, axis=1), 1., atol=1.e-7, rtol=0)):
        raise ValueError("Expected centers and unit normals")
    x = np.cross([0., 1., 0.], z)
    norm = np.linalg.norm(x, axis=1)
    if (norm < .5).any():
        raise ValueError("Expected approximately horizontal blade")
    x /= norm[:, None]
    y = np.cross(z, x)
    center = b + z * s[:, :1] + y * s[:, 1:2]
    cosine, sine = np.cos(s[:, 2:3]), np.sin(s[:, 2:3])
    rotation = np.stack([x, y*cosine + z*sine, z*cosine - y*sine], axis=2)
    follows = s[:, 3:4].astype(bool)
    return (center, rotation, np.where(follows, center, b),
            np.where(follows[:, :, None], rotation, np.stack([x, y, z], axis=2)))

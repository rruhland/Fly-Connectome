"""CL1868. Public early tilt alternatives. No simulator or outcome inputs."""
from pathlib import Path

import numpy as np

from . import pulse_feedback as encoder, stroke_update as stroke
from .return_effect import bounded

ROOT = Path('artifacts/cl1868_return_opportunity')
PLAN = ROOT / 'PROTOCOL.md'
LOCK = 'dbfff638bc8295e2da228ac7b7f2b9b3885561348870b9995c1086c53e80d769'
OUT = ROOT / 'trials.json.gz'
RESULT = ROOT / 'results.json'
DIRECTIONS = ('up', 'down', 'right', 'left')
KINDS = ('pivot', 'wrist')
ROLES = ('base',) + tuple(f'{k}_{d}' for k in KINDS for d in DIRECTIONS)
HEIGHTS = (0., -1., 1., -.75, -.5, -.25, .25, .5, .75)


def axes(n):
    """Orthonormal upward and rightward directions in the blade plane."""
    up = stroke.tangent(np.array([0., 0., 1.]), n)
    scale = np.linalg.norm(up)
    if scale < 1.e-6:
        raise ValueError('vertical normal')
    up /= scale
    right = np.cross(n, up)
    return np.array([up, -up, right, -right])


def tilt(center, face, normal, gap, bounds, direction, kind):
    """Transport the normal while penalizing lost depth at the predicted ball."""
    lo, hi = (np.array(v, dtype=float) for v in bounds)
    a = [face/.008, np.eye(5)/.12]
    if kind == 'pivot':
        # Signed depth = n @ (ball - center). The normal component of
        # the gap has zero dot product with an infinitesimal normal change.
        a.extend([center/.010, (gap @ face - normal @ center)/.002])
    elif kind == 'wrist':
        lo[:3] = hi[:3] = 0.
    else:
        raise ValueError(kind)
    A = np.vstack(a)
    b = np.zeros(len(A))
    b[:3] = direction * (.060/.008)
    return bounded(A, b, lo, hi)


def alternatives(base, f, ref, limits, arm, shift, long_history):
    """Only the acquired gesture and camera estimate available at the cue."""
    out = dict.fromkeys(ROLES, base)
    if not long_history:
        return out, {}
    context = stroke.context(f, base, ref, limits, arm, shift)
    if context is None:
        return out, {}
    refs, time, pose, normal, gap, _ = context
    bounds = stroke.pulse(time, refs, base, limits)
    if bounds is None or np.linalg.norm(normal[:2]) < 1.e-6:
        return out, {}
    w, lo, hi = bounds
    assert np.max(lo) < 1.e-9 and np.min(hi) > -1.e-9
    lo, hi = np.minimum(0., lo), np.maximum(0., hi)
    jac = arm.tangent(pose)
    center = jac[:3]
    face = jac[3:] * np.sign(arm.pose(pose)[0, 4])
    info = dict(time=float(time), normal=normal.tolist(), gap=gap.tolist(), deltas={})
    for kind in KINDS:
        for label, direction in zip(DIRECTIONS, axes(normal), strict=True):
            key = f'{kind}_{label}'
            change = tilt(center, face, normal, gap, (lo, hi), direction, kind)
            command = base.copy()
            command[:len(w)] += w[:, None]*(change/limits[0, :5])
            assert np.max(abs(command)) <= .8+1.e-9
            out[key] = np.clip(command, -.8, .8)
            info['deltas'][key] = change.tolist()
    return out, info


def unique(choices, ref, limits):
    """Merge only exactly identical 46-write tapes from one physical state."""
    tapes, index = [], {}
    for name in ROLES:
        grid = encoder.quantize(ref, limits, choices[name])
        idx = next((i for i, tape in enumerate(tapes) if np.array_equal(tape, grid)), None)
        if idx is None:
            idx = len(tapes)
            tapes.append(grid)
        index[name] = idx
    return index, np.stack(tapes)

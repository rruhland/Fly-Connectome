"""CL471. Estimate small local wrist registration errors from cross-view residuals."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from . import staggered_preflight as probe


def turn(theta):
    return Rotation.from_rotvec([*theta, 0.]).as_matrix()


def features(row, frames):
    from scripts.experimental.tt1061_wrist_bounce import monocular
    a, b = (probe.old.lens(row[k]) for k in ('outside', 'wrist'))
    outer, wrist = map(probe.vision.sight, frames)
    ray = None if outer is None else probe.vision.ray(a, outer)
    local = None if wrist is None else b.rotation @ probe.vision.ray(b, wrist)[1]
    return (row['outside_ns'], ray, monocular(a, outer), row['wrist_ns'],
            b.eye, b.rotation, local)


def packet(t, eye, rotation, local):
    if local is None:
        return None
    # Rotation and the two derivatives are linear in the bracket weights.
    basis = np.stack([rotation.T @ v for v in
                      (local, [0., -local[2], local[1]], [local[2], 0., -local[0]])])
    return t, np.vstack([eye, basis, np.einsum("ji,k->ijk", rotation, local).reshape(9, 3)])


def residual(bracket, point):
    eye, direction, dx, dy = bracket[:4]
    target = point - eye
    distance = np.linalg.norm(target)
    if distance < 1.e-6:
        return None
    delta = np.linalg.lstsq(np.stack([dx, dy], axis=1),
                           target / distance - direction, rcond=None)[0]
    return delta if np.linalg.norm(delta) < np.deg2rad(8.) else None


class Drift:
    def __init__(self, window=5):
        self.history = deque(maxlen=window)
        self.previous = None

    def start(self):
        self.previous = None

    def estimate(self):
        return np.median(self.history, axis=0) if self.history else np.zeros(2)

    def observe(self, time, outer, single, t, eye, rotation, local):
        current = packet(t, eye, rotation, local)
        bracket = probe.interpolate(self.previous, current, time)
        self.previous = current
        if single is None or bracket is None:
            return single, False, False
        # Reconstruct the rotated ray at both exposures before interpolating.
        # delta is in the optical frame, shared across wrist poses.
        correction = turn(self.estimate())
        direction = bracket[4:].reshape(3, 9) @ correction.ravel()
        stereo = None
        if np.linalg.norm(np.cross(outer[1], direction)) > .03:
            stereo = probe.vision.intersect(outer, np.stack([bracket[0], direction]))
        update = residual(bracket, single)
        if update is not None:
            self.history.append(update)
        return (single if stereo is None else stereo), True, stereo is not None

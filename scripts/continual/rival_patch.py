"""CL2022. Direct joint memory correcting curvature in the learned optical offset."""
from dataclasses import dataclass

import numpy as np

from . import intercept_memory as motor
from . import packet_revision as revision


ROLES = ("stock", "travel", "patch", "both")
SCALE = np.array([.015, .015, .015, .025, .025, .025])
RADIUS = .065  # radians, maximum absolute joint adjustment


def eligible(branch, pending):
    return branch in ("opening", "wait", "rejoin", "high_rejoin") and pending is None


def feature(arm, keys, coordinates, home):
    """Offset and normal. The common unknown translation cancels in the difference."""
    keys, coordinates = np.atleast_2d(keys), np.atleast_2d(coordinates)
    pose = arm.pose(home + coordinates[:, :5])
    dt = coordinates[:, 10:11] / 60
    velocity = keys[:, 3:]
    acceleration = [0., 0., -9.81] - .13 * np.linalg.norm(velocity, axis=1, keepdims=True) * velocity
    ball = np.column_stack((keys[:, 0], np.full(len(keys), -1.53), keys[:, 1]))
    pose[:, :3] -= ball + dt * (velocity + .5 * dt * acceleration)
    return pose / SCALE


@dataclass
class Memory:
    arm: object
    keys: np.ndarray
    codes: np.ndarray
    home: np.ndarray
    features: np.ndarray
    maps: np.ndarray

    @classmethod
    def acquire(cls, arm, keys, codes, home):
        """Store one ridge response matrix per demonstration, using the public optical fit."""
        q = home + codes[:, :5]
        probes = np.eye(5) * .0001
        states = np.vstack([q[:, None] + probes, q[:, None] - probes]).reshape(-1, 5)
        pos, neg = np.split(arm.pose(states).reshape(-1, 5, 6), 2)
        response = (pos - neg) / (.0002 * SCALE)
        maps = np.linalg.solve(response @ response.transpose(0, 2, 1) +
                               np.eye(5) / RADIUS**2, response)
        return cls(arm, keys, codes, home, feature(arm, keys, codes, home), maps)

    def read(self, f):
        ids, weights = motor.address(self.keys, f)
        code = weights @ self.codes[ids]
        error = weights @ self.features[ids] - feature(self.arm, f, code, self.home)[0]
        # Keep the response estimate within the practiced family of maps,
        # including when a local affine fit assigns negative weights.
        positive = np.maximum(weights, 0.)
        matrix = np.average(self.maps[ids], axis=0, weights=positive)
        change = matrix @ error
        change *= RADIUS / max(RADIUS, float(np.max(np.abs(change))))
        return code, change, dict(error=error.tolist(), change=change.tolist(),
                                  mass=float(np.sum(abs(weights))))

    def decode(self, f, ref, limits, role):
        if role not in ROLES:
            raise ValueError(role)
        code, change, info = self.read(f)
        if role in ("patch", "both"):
            code[:5] += change
        if role in ("travel", "both"):
            code[:5] += self.home - ref
        else:
            ref = self.home
        return motor.decode(code, f[2] * 60., ref, limits), info


class Return:
    """One cue and an optional revision from public observations four reads later."""

    def __init__(self, memory, f, ref, limits, branch, role, gain, inward):
        if not eligible(branch, None):
            raise ValueError(branch)
        self.memory, self.f, self.ref, self.limits = memory, np.asarray(f), np.asarray(ref)[:5], limits
        self.role, self.gain, self.inward = role, gain, inward
        self.tape, self.info = memory.decode(self.f, self.ref, limits, role)
        self.gap = (self.ref - memory.home) / limits[0, :5]
        self.span = int(np.clip(60. * f[2] - 9., 8., 23.)) if branch == "high_rejoin" else 1
        self.restore = role in ("stock", "patch") and branch in ("rejoin", "high_rejoin")
        self.k = 0
        self.after = None

    def issue(self, packet):
        k = self.k
        self.k += 1
        if k == 0:
            self.first = packet
        if k == revision.K and self.inward <= 4:
            delta, weight = revision.change(self.first, packet)
            df = self.gain * (weight * delta)
            if np.any(df) and self.f[2] + df[2] > 0.:
                new, self.after = self.memory.decode(self.f + df, self.ref, self.limits, self.role)
                new[k:2*k] += (new[:k] - self.tape[:k]).mean(0)
                new[:k] = self.tape[:k]
                self.tape = np.clip(new, -.8, .8)
        u = self.tape[k] if k < len(self.tape) else np.zeros(5)
        if self.restore and abs(self.gap).max() >= 1.e-10:
            rate = np.clip(u - self.gap / max(1, self.span - k), -.8, .8)
            self.gap += rate - u
            return rate
        return u

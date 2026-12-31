"""CL2055. Shared direct motor feedback. Public references and encoders only."""
from dataclasses import dataclass

import numpy as np

AXES = 5
ROLES = ("open", "catch", "direct", "prior", "rates", "blind", "frozen", "carry", "reset")


def observations(q, ref, stride):
    """Causal transition rows. Each label becomes available at the next read."""
    q, ref = np.asarray(q)/stride, np.asarray(ref)/stride
    if q.shape != ref.shape or q.ndim != 2 or q.shape[1] != AXES:
        raise ValueError("Expected matching five-axis histories")
    velocity, applied = np.diff(q, axis=0), np.diff(ref, axis=0)
    x = np.hstack([ref[1:-1]-q[1:-1], velocity[:-1], applied[1:]])
    return x, velocity[1:]


def difference(x, y):
    """Pair physical transitions by read. The two arms use the same scale."""
    n = min(len(x[0]), len(y[0]))
    return x[0][:n]-y[0][:n], x[1][:n]-y[1][:n]


def plant(weights):
    """State is angle, velocity, reference error, and the last correction."""
    load, speed, drive = np.split(np.asarray(weights), 3, axis=1)
    eye, zero = np.eye(AXES), np.zeros((AXES, AXES))
    a = np.block([[eye-load, speed, load, zero], [-load, speed, load, zero],
                  [zero, zero, eye, zero], [zero, zero, zero, zero]])
    # The target minus actual convention changes the sign of the correction.
    b = np.vstack([-drive, -drive, -eye, eye])
    return a, b


def acquire(weights, horizon=12, effort=.6, change=2.5):
    """Fit a fixed feedback readout by finite-horizon quadratic regulation."""
    a, b = plant(weights)
    q = np.diag(np.repeat([1., 12., .15, change], AXES))
    r = np.eye(AXES)*(effort+change)
    n = np.zeros((4*AXES, AXES))
    n[-AXES:] = -change*np.eye(AXES)
    p = q.copy()
    for _ in range(horizon):
        cross = b.T@p@a+n.T
        gain = -np.linalg.solve(r+b.T@p@b, cross)
        p = q+a.T@p@a+cross.T@gain
        p = (p+p.T)*.5
    return gain


@dataclass(frozen=True)
class Readout:
    weights: np.ndarray
    gain: np.ndarray
    count: int


class Memory:
    """Sufficient statistics for a five-axis velocity response."""
    def __init__(self, prior=None):
        if prior is None:
            self.gram = .1*np.eye(15)
            self.rhs = np.zeros((15, AXES))
            self.count = 0
        else:
            self.gram, self.rhs = prior.gram.copy(), prior.rhs.copy()
            self.count = prior.count

    def update(self, observations):
        x, y = observations
        self.gram += x.T@x
        self.rhs += x.T@y
        self.count += len(x)

    def read(self):
        if not self.count:
            raise ValueError("No public movement pairs")
        weights = np.linalg.solve(self.gram, self.rhs).T
        return Readout(weights, acquire(weights), self.count)


class Feedback:
    """Stream one desired command per read. Never inspect the next target.

    During a switch, passing applied instead of None denotes a rate already
    committed by the caller. Once released, use live public measurements.
    The rates comparator estimates the target discrepancy internally from the
    initial alignment and the changes in applied references.
    """
    def __init__(self, readout, limits, initial, role):
        if role not in ROLES:
            raise ValueError(role)
        self.role, self.readout = role, readout
        self.stride, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.target = np.array(initial[:5], dtype=float)
        self.state = np.zeros(20)
        self.previous = None

    def step(self, q, ref, requested, desired=None, applied=None):
        u = np.asarray(requested, float)
        gap = (self.target-ref)/self.stride
        s = self.state
        if self.role == "rates":
            if self.previous is not None:
                v = self.readout.weights@np.concatenate((s[10:15]-s[:5], s[5:10], gap-s[10:15]))
                s[:5] += v
                s[5:10] = v
        elif self.role not in ("blind", "open", "catch"):
            if desired is None:
                raise ValueError("A desired encoder reading is required for tracking")
            error = (np.asarray(desired)-q)/self.stride
            s[5:10] = error-s[:5]
            s[:5] = error
        s[10:15] = gap
        self.target = np.clip(self.target+self.stride*u, self.lo, self.hi)
        if applied is not None:
            command = np.asarray(applied, float)
        elif self.role == "open":
            command = u
        elif self.role == "catch":
            command = np.clip((self.target-ref)/self.stride, -.8, .8)
        else:
            correction = self.readout.gain@s
            command = np.clip(u+np.clip(correction, -.4, .4), -.8, .8)
        s[15:] = command-u
        self.previous = command
        return command

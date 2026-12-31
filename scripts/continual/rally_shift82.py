"""CL2082. A contact-state readout and a public inverse of measured joint lag."""
from dataclasses import dataclass

import numpy as np

K = 4
PLANE = -1.53
SCALE = np.array([.085, .065, .092, .55, .80, .94])
CAP = np.array([.053, .041, .045, .052, .061])
SPEED = np.array([.038, .029, .032, .040, .037])


def ramp(t, width):
    # Integral of the clipped linear transition.
    r = np.clip(t, 0., width)
    return .5*r*r/width+np.maximum(0., t-width)


def profile(code, f, initial, limits):
    """Join the current reference to an approximately constant terminal speed."""
    step, lo, hi = limits
    q, v = code[:5], code[5:10]
    t = np.clip(f[2]*60.-K+code[10], 7., 40.)
    u = (q-initial-4.*v)/(t-4.5)
    k = np.arange(47-K)
    b = ramp(k-t+6., 4.)
    target = (initial+(ramp(k, 1.)-b)[:, None]*u
              +(b-ramp(k-t-1., 4.))[:, None]*v)
    return np.clip(np.diff(np.clip(target, lo, hi), axis=0)/step, -.8, .8)


def factors(q, v, u):
    """Motion and posture terms for predicting measured minus requested position."""
    h = np.atleast_2d(v)/SPEED
    z = np.atleast_2d(u)/CAP
    a = np.atleast_2d(q)-[0., -1., -1., .9, -.70]
    return np.hstack((h, z, h*abs(h), np.tanh(h*8), a, a*h,
                      a[:, 1:2]*z, np.ones((len(z), 1))))


@dataclass
class Inverse:
    gram: np.ndarray
    rhs: np.ndarray
    n: int

    @classmethod
    def empty(cls):
        n = factors(np.zeros(5), np.zeros(5), np.zeros(5)).size
        return cls(1.5*np.eye(n), np.zeros((n, 5)), 0)

    def update(self, q, ref):
        """Every completed issued movement supplies position and rate errors."""
        if len(q) < 9 or len(ref) != len(q):
            return 0
        actual, goal = np.asarray(q), np.asarray(ref)
        v = (goal[8:]-goal[6:-2])/2.
        u = (goal[4:-4]-goal[:-8])/4.
        x = factors(goal[8:], v, u)
        y = np.clip(actual[8:]-goal[8:], -.12, .12)
        self.gram += x.T@x
        self.rhs += x.T@y
        self.n += len(x)
        return len(x)

    def adjust(self, code, f, initial):
        """A single readout. No rollout or solve over possible future actions."""
        t = np.clip(60.*f[2]+code[10]-K, 7., 40.)
        q, v = code[:5], code[5:10]
        u = (q-initial-4.*v)/(t-4.5)
        lag = factors(q, v, u)@np.linalg.solve(self.gram, self.rhs)
        out = code.copy()
        out[:5] -= np.clip(lag[0], -.075, .075)
        return out


def decode(code, f, initial, limits, model):
    z = model.adjust(code, f, initial) if model is not None else code
    return profile(z, f, initial, limits)

"""CL1940. Shared elbow travel and two front-facing learned movements."""
import numpy as np

from .free_intercept import ramp

SCALE = np.array([.07, .04, .08, .40, .55, .50])


def low(f):
    return .77 < f[1] < .98 and f[5] < -.5 and .10 < abs(f[0]) < .35


def prepare(track, limits):
    """One incoming observation sets lateral direction, with a fixed timeout."""
    step, lo, hi = limits
    offset = np.zeros(5)
    rows, first, side = [], None, 0
    for t, x in enumerate(track):
        if first is None and x is not None and x[4] < -.85:
            first = t
            if t <= 14 and x[2] < 1.12 and x[1] < 1.20:
                side = int(np.sign(x[0]+.6*x[3]))
        active = first is None and t < 14 or side and t-first < 9
        if active:
            goal = np.array([.65*side, .49, .86, 0., .49*side])
            speed = np.array([.78, .44, .74, 0., .56])
        else:
            goal = np.zeros(5)
            speed = np.full(5, .65)
        v = np.clip((goal-offset)/step, -speed, speed)
        rows.append(v)
        offset += v*step
    return np.asarray(rows), offset, first, side


def approach(code, origin, limits, lag=1.):
    step, lo, hi = limits
    goal, v, t = code[:5], code[5:10], code[10]
    u = (goal+lag*v-4.*v-origin)/max(t-4.5, 2.)
    k = np.arange(47)
    b = ramp(k-t+6., 4.)
    ref = origin+(ramp(k, 1.)-b)[:, None]*u+(b-ramp(k-t-1., 4.))[:, None]*v
    return np.clip(np.diff(np.clip(ref, lo, hi), axis=0)/step, -.8, .8)


def rejoin(base, offset, f, limits):
    if abs(offset).max() < 1.e-12:
        return base
    step = limits[0]
    n = int(np.clip(60.*f[2]-8., 10., 24.))
    tape = base.copy()
    # Use only the next original write. A fourth-read revision can still occur.
    gap = offset/step
    for k, u in enumerate(base):
        tape[k] = np.clip(u-gap/max(1, n-k), -.8, .8)
        gap += tape[k]-u
        if abs(gap).max() < 1.e-12:
            break
    return tape


class Front:
    def __init__(self, keys, codes):
        self.sides = {}
        for sign in (-1, 1):
            keep = sign*keys[:, 0] > 0
            self.sides[sign] = keys[keep], codes[keep]

    def code(self, f):
        keys, codes = self.sides[int(np.sign(f[0]))]
        x = (keys-f)/SCALE
        d = np.sum(x**2, axis=1)
        j = np.argsort(d)[:48]
        w = np.exp(-.70*(d[j]-d[j[0]]))
        basis = np.column_stack((np.ones(len(j)), x[j]))
        gram = basis.T@(w[:, None]*basis)+np.diag([0.]+[.08]*6)
        coeff = w*(basis@np.linalg.solve(gram, np.eye(7)[0]))
        y = (coeff/coeff.sum())@codes[j]
        y[10] += f[2]*60
        return y

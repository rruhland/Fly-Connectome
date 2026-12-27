"""CL1732. One local linear motor correction plus causal award memory."""
from math import exp, fsum

import numpy as np

from .free_intercept import target, ramp


def correct(f, q, incoming, old, code, budget, limits, arm, shift):
    """Project a retrieved motor code onto local impact constraints once."""
    step, lo, hi = limits[:, :5]
    cap = np.maximum(abs(incoming), budget)
    clock = 60*f[2]
    base = q+2*incoming
    # The first two reads of travel in the four-read blend use incoming speed.
    def endpoints(z):
        t = clock+11*z[:, 10:11]
        v = cap*z[:, 5:10]
        u = cap*z[:, :5]
        goal = base+(t-6)*u+4*v
        return t, u, v, goal

    def error(z):
        t, u, v, goal = endpoints(z)
        aim = z.copy()
        aim[:, 10] *= 11/6
        ball, vin, vout = target(f, aim)
        reached = goal-.5*v
        pose, ahead = np.split(arm.pose(np.vstack((reached, reached+.01*v))), 2)
        rate = 6000*(ahead-pose)
        n = -pose[:, 3:]
        gap = ball-pose[:, :3]-shift
        depth = (n*gap).sum(1, keepdims=True)
        tangent = gap-depth*n
        drive = (n*rate[:, :3]+gap*rate[:, 3:]).sum(1, keepdims=True)
        departure = .9*vin+n*(1.89*drive-1.79*(vin*n).sum(1, keepdims=True))
        return np.column_stack(((depth-.026)/.003, tangent/.022, (departure-vout)/.4,
                                (goal+v-np.clip(goal+v, lo, hi))/.005,
                                .35*(v-u)/cap, .25*(u-incoming)/cap))

    t0 = max(11., clock+code[10])
    v0 = np.clip(code[5:10], -cap, cap)
    u0 = (old+code[:5]-base-4*v0)/(t0-6)
    z = np.clip(np.r_[u0/cap, v0/cap, (t0-clock)/11, 0.], -1., 1.)
    basis = np.eye(12)
    linear = error(np.vstack((z, z+.0001*basis)))
    slope = (linear[1:]-linear[0])/.0001
    dz = np.linalg.solve(slope@slope.T+2*basis, -slope@linear[0])
    z = np.clip(z+dz, -1., 1.)
    z[10] = max(z[10], (11-clock)/11)
    t, u, v, _ = endpoints(z[None])
    k = np.arange(73)
    blend = ramp(k, 4.)
    drive = ramp(k-t[0, 0]+6, 4.)
    release = ramp(k-t[0, 0]-1, 4.)
    path = (q+(k-blend)[:, None]*incoming+(blend-drive)[:, None]*u
            +(drive-release)[:, None]*v)
    tape = np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)
    radius = float(.022*np.linalg.norm(error(z[None])[0, 1:4]))
    return tape, radius


def success(history, gap, wrong=False):
    weights = [exp(-.5*((x-gap)/.015)**2) for x, _ in history]
    half = len(weights)//2 if wrong else 0
    return (.5+fsum(w*history[i-half][1] for i, w in enumerate(weights)))/(1+fsum(weights))


class Receipt:
    def __init__(self, pairs, mode):
        if mode not in ('online', 'fixed', 'erase', 'restart', 'wrong'):
            raise ValueError(mode)
        self.mode = mode
        self.prior = [] if mode == 'erase' else list(pairs)
        self.reset()

    def reset(self):
        self.memories = [[(x, a) for x, _, a, _ in self.prior],
                         [(y, b) for _, y, _, b in self.prior]]

    def decide(self, gap, radius):
        if gap <= .055:
            return False, None, None
        p, q = [success(m, x, self.mode == 'wrong')
                for m, x in zip(self.memories, (gap, radius), strict=True)]
        return q > p, p, q

    def observe(self, chosen, forecast, award):
        if self.mode != 'fixed':
            self.memories[int(chosen)].append((forecast, bool(award)))

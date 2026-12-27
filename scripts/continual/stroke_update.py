"""CL1859. Learn the signed discrepancy across the moving blade from past strokes."""
from copy import deepcopy

import numpy as np

from . import after_bounce as blade

ROLES = ('base', 'intended', 'carry', 'fixed', 'reset', 'cold', 'wrong')
WIDTH = 20


def tangent(v, normal):
    return v - normal * (v @ normal)


def context(f, tape, ref, limits, arm, shift):
    """First movement only. No observation beyond the cue is required."""
    refs = blade.tracking.references(ref, tape, limits)
    meeting = blade.crossing(arm, shift, refs, f, 0)
    if meeting is None:
        return None
    t, q, normal, gap = meeting
    j = int(t)
    drive = refs[j+1] - refs[j]
    prep = (refs[j] - refs[0]) / j
    feature = np.r_[1., (f-blade.CENTER)/blade.SPREAD, gap/.075, prep/.03, drive/.03]
    return refs, t, q, normal, gap, np.clip(feature, -3., 3.)


def discrepancy(ctx, obs, arm, shift):
    """Used only after this movement. Missing later estimates supply no target."""
    if ctx is None:
        return None
    label = blade.arrival_clock.measurement([o[1] for o in obs])
    if label is None:
        return None
    measured = np.asarray([o[2][:5] for o in obs])
    actual = blade.crossing(arm, shift, measured, label[1], 0)
    if actual is None:
        return None
    _, _, _, normal, gap, _ = ctx
    return tangent(actual[3] - gap, normal)


class Error:
    """Online ridge sufficient statistics in original camera coordinates."""
    def __init__(self):
        self.gram = 8.*np.eye(WIDTH)
        self.cross = np.zeros((WIDTH, 3))
        self.n = 0

    def learn(self, x, error):
        if error is None:
            return
        self.gram += np.outer(x, x)
        self.cross += np.outer(x, np.clip(error, -.10, .10))
        self.n += 1

    def read(self, x, normal):
        y = tangent(x @ np.linalg.solve(self.gram, self.cross), normal)
        return y * min(1., .05/max(1.e-12, np.linalg.norm(y)))


class History:
    def __init__(self, prior):
        self.prior = deepcopy(prior)
        self.models = {k: deepcopy(prior) for k in ('carry', 'fixed', 'reset')}
        self.models['cold'] = Error()

    def start(self):
        self.models['reset'] = deepcopy(self.prior)

    def predict(self, ctx):
        _, _, _, normal, _, x = ctx
        out = {k: m.read(x, normal) for k, m in self.models.items()}
        out.update(intended=np.zeros(3), wrong=-out['carry'])
        return out

    def learn(self, ctx, error):
        if error is not None:
            for k, model in self.models.items():
                if k != 'fixed':
                    model.learn(ctx[-1], error)


def pulse(t, refs, tape, limits):
    """Feasible displacement bounds for a smooth pulse ending before the drive."""
    end = int(t)-5
    if end < 3:
        return None
    w = np.sin(np.pi*(np.arange(end)+.5)/end)**2
    w /= w.sum()
    step, lo, hi = limits[:, :5]
    fraction = np.minimum(np.cumsum(np.pad(w, (0, len(tape)-end))), 1.)[:, None]
    lower = np.maximum(-.20, ((lo-refs[1:])/fraction).max(0))
    upper = np.minimum(.20, ((hi-refs[1:])/fraction).min(0))
    lower = np.maximum(lower, ((-.8-tape[:end])*step/w[:, None]).max(0))
    upper = np.minimum(upper, ((.8-tape[:end])*step/w[:, None]).min(0))
    return w, lower, upper


def issue(ctx, error, tape, limits, arm):
    """Use only the inward component of the residual, allowing sideways motion."""
    refs, t, q, normal, gap, _ = ctx
    offset = gap + error
    radius = np.linalg.norm(offset)
    if radius <= .065:
        return tape
    bounds = pulse(t, refs, tape, limits)
    if bounds is None:
        return tape
    w, lo, hi = bounds
    jac = arm.tangent(q)
    a = np.vstack(((offset/radius)@jac[:3]/.010,
                   normal@jac[:3]/.004, jac[3:]/.033, np.eye(5)/.14))
    b = np.r_[(radius-.050)/.010, np.zeros(9)]
    change = np.zeros(5)
    free = np.ones(5, dtype=bool)
    for _ in range(5):
        change[free] = np.linalg.lstsq(a[:, free], b-a[:, ~free]@change[~free], rcond=None)[0]
        excess = change - np.clip(change, lo, hi)
        if not np.any(excess):
            break
        i = int(np.argmax(abs(excess)))
        change[i] = np.clip(change[i], lo[i], hi[i])
        free[i] = False
    updated = tape.copy()
    updated[:len(w)] += w[:, None]*change/limits[0, :5]
    return np.clip(updated, -.8, .8)

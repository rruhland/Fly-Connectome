"""CL1846. Direct joint feedback allowing the contact to move along the ball path."""
from pathlib import Path
from copy import deepcopy

import numpy as np

from . import after_bounce as prior
from .after_bounce import tracking, arrival_clock
from .after_bounce_travel import filter_rates

ROOT = Path('artifacts/cl1846_return_effect')
LEARNING = ('carry', 'frozen', 'cold', 'reset')
ABLATIONS = ('locked', 'translate', 'reverse', 'wrong', 'tangent')
ROLES = ('ordinary', 'previous', *LEARNING, *ABLATIONS)


def observe(track):
    """Wait for a falling leg, two rising packets, then a credible new observation."""
    fall = False
    a = b = None
    for k, x in enumerate(track):
        if x is None:
            a = b = None
            continue
        if x[1] <= -1.34 or x[4] >= -.85:
            return None
        if (fall and k >= 6 and a is not None and b is not None and
                min(a[5], b[5]) > .2 and a[2] < b[2] < x[2] and x[2] > .78 and x[5] > 0.):
            v = np.asarray(b[3:])
            expected = v*(1.-.13*np.linalg.norm(v)/60.)-np.array([0., 0., 9.81/60.])
            if np.linalg.norm(x[3:]-expected) > .001:
                try:
                    f, _ = arrival_clock.flight(x, True)
                except ValueError:
                    return None
                if f[1] > .78:
                    f[2] += k/60.
                    return k, f
        fall |= x[5] < -.2
        a, b = b, x
    return None


def pulse(length, k, t):
    """Integrated displacement and terminal speed bases, in reads."""
    x = np.arange(length+1)-k
    u = np.clip(x/(t-k-1.), 0., 1.)
    shift = u*u*(3.-2.*u)
    # Zero travel at t, unit speed at t and tapered drive thereafter.
    v = np.clip(x/(t-k), 0., 1.)
    z = np.clip(x-(t-k), 0., 3.)
    drive = (t-k)*v*v*(v-1.) + z-z*z/6.
    return np.column_stack((shift, drive))


def bounded(A, b, low, high):
    """Constrained linear readout, fixing one exhausted joint coordinate at a time."""
    x = np.zeros(len(low))
    free = low != high
    x[~free] = low[~free]
    for _ in range(int(free.sum())):
        x[free] = np.linalg.lstsq(A[:, free], b-A[:, ~free]@x[~free], rcond=None)[0]
        excess = x-np.clip(x, low, high)
        if not np.any(excess):
            break
        j = int(np.argmax(abs(excess)))
        x[j] = np.clip(x[j], low[j], high[j])
        free[j] = False
    return x


def impact(arm, f, meeting, velocity, limits, refs, mode):
    """One affine relation for crossing location, drive and departure.

    Last column uses time in 60 Hz intervals. A change of blade depth
    allows the incoming center to meet it at a different point of its arc.
    """
    t, q, normal, tangent = meeting
    offset = np.zeros((1, 12))
    offset[0, 10] = (t-60.*f[2])/6.
    xyz, incoming, outgoing = (a[0] for a in tracking.flight.target(f, offset))
    J = arm.tangent(q)
    axis = arm.pose(q)[0, 3:]
    R = np.sign(axis[1])*J[3:]
    P = J[:3]
    # Local change of the impact velocity with joint rate at this point.
    gap = tangent+.026*normal
    lever = normal@P - gap@R
    speed = float(60.*(lever@velocity))
    impulse = 1.89*speed-1.79*(incoming@normal)
    predicted = .90*incoming+impulse*normal
    accel = np.array([0., 0., -9.81])-.13*np.linalg.norm(incoming)*incoming
    # Approximate response to dQ, dV and dt. Keep the original surface point
    # only to first order. Neither trial actions nor a court are queried.
    spatial = P+.026*R
    D = np.column_stack((spatial, np.zeros((3, 5)), spatial@velocity-incoming/60.))
    Q = impulse*R - 1.79*np.outer(normal, incoming@R)
    V = 1.89*60.*np.outer(normal, lever)
    T = Q@velocity+(.90*accel-1.79*normal*(normal@accel))/60.
    E = np.column_stack((Q, V, T))
    face = np.column_stack((R, np.zeros((3, 5)), R@velocity))
    radius = np.linalg.norm(tangent)
    # Force the depth residual to stay small while moving toward the face.
    desired = (1.-.037/radius)*tangent
    target = np.clip(outgoing-predicted, -1.5, 1.5)
    i = int(t)
    region = refs[i-1:i+3]
    _, lo, hi = limits[:, :5]
    lower = np.r_[np.maximum(-.24, lo-region.min(0)), [-.018]*5, -3.]
    upper = np.r_[np.minimum(.24, hi-region.max(0)), [.018]*5, 3.]
    if mode == 'locked':
        lower[10] = upper[10] = 0.
    if mode == 'translate':
        lower[5:10] = upper[5:10] = 0.
        target[:] = 0.
    ridge = np.diag(1./np.array([.14]*5+[.009]*5+[1.5]))
    A = np.vstack((D/.010, (normal@D)/.004, E/.34, face/.08, ridge))
    b = np.r_[desired/.010, 0., target/.34, np.zeros(14)]
    change = bounded(A, b, lower, upper)
    if mode == 'reverse':
        change = -change
    return change, dict(predicted=predicted.tolist(), desired=outgoing.tolist(),
                        effect=(E@change).tolist(), residual=(tangent-D@change).tolist(),
                        speed=speed, meeting=xyz.tolist(), velocity=incoming.tolist())


def movement(arm, shift, base, limits, refs, measured, sample, mode):
    info = dict(changed=False)
    if sample is None:
        return base, info
    k, f = sample
    meet = prior.crossing(arm, shift, measured, f, k)
    if meet is None:
        return base, info
    t, q, n, tangent = meet
    radius = float(np.linalg.norm(tangent))
    info.update(t=float(t), radius=radius)
    if radius <= .065 or t-k < 5:
        return base, info
    if mode == 'tangent':
        changed, detail = prior.feedback(arm, shift, base, limits, refs, measured, f, k)
        if not detail['changed']:
            return base, info
        updated = filter_rates(changed, k, detail['end'])
    else:
        i = int(t)
        velocity = measured[i+1]-measured[i]
        change, details = impact(arm, f, meet, velocity, limits, refs, mode)
        profile = pulse(len(base), k, t)
        delta = np.diff(profile, axis=0)@change[:10].reshape(2, 5)
        updated = np.clip(base+delta/limits[0, :5], -.8, .8)
        info.update(**details, correction=change.tolist())
    assert np.array_equal(base[:k], updated[:k]) and np.max(abs(updated)) <= .8
    info['changed'] = not np.array_equal(base, updated)
    return updated, info


class BodyHistory:
    """Independent updates after executed nominal strokes, never after height checks."""
    def __init__(self, practice):
        self.prior = deepcopy(practice)
        self.models = {k: tracking.Tracking() if k == 'cold' else deepcopy(practice) for k in LEARNING}

    def start(self):
        self.models['reset'] = deepcopy(self.prior)

    def read(self):
        weights = {r: model.weights() for r, model in self.models.items()}
        weights.update({role: weights['carry'] for role in ABLATIONS})
        weights['wrong'] = np.roll(weights['carry'], 2, axis=0)
        return weights

    def observe(self, role, actual, refs):
        if role not in LEARNING:
            raise ValueError(role)
        if role != 'frozen':
            self.models[role].observe(actual, refs)


def plan(arm, shift, limits, ref, base, sample, history, deadline):
    refs = tracking.references(ref, base, limits)
    actions, details = {}, {}
    for role, weights in history.read().items():
        measured = tracking.prediction(refs, weights)
        tape, detail = movement(arm, shift, base, limits, refs, measured, sample, role)
        detail['forecast'] = measured[deadline].tolist()
        actions[role], details[role] = tape, detail
    return actions, details

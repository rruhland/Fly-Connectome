"""CL1837. Single feedback pulse from an estimated miss along the blade."""
from copy import deepcopy

import numpy as np

from . import arrival_clock, table_horizon as tracking

# Order is lateral, height, clock from cue, lateral speed, inward speed, vertical speed.
CENTER = np.array([0., 1., .4, 0., -3.5, 0.])
SPREAD = np.array([.25, .15, .10, .8, .8, 1.])
SCALE = np.array([.03, .03, .01, .15, .15, .25])
LEARNERS = ('carry', 'fixed', 'reset', 'cold')
ROLES = ('base', 'raw', 'early', 'reverse', *LEARNERS)


def sight(track):
    """Stop consuming packets at the first qualifying read. Times start at the cue."""
    descending = False
    prev = None
    for k, x in enumerate(track):
        if x is None:
            prev = None
            continue
        if x[4] >= -.85 or x[1] <= -1.34:
            return None
        if (descending and k > 4 and prev is not None and prev[5] > .2 and
                x[5] > .2 and x[2] > prev[2]):
            try:
                f, _ = arrival_clock.flight(x, True)
            except ValueError:
                return None
            duration = f[2]
            f[2] += k/60.
            key = np.clip(np.r_[1., (f-CENTER)/SPREAD, duration/.2, (x[2]-.8)/.10], -3., 3.)
            return k, f, key
        descending |= x[5] < -.2
        prev = x
    return None


class Residual:
    """Forecast the later visible label in the coordinates of the original motor."""
    def __init__(self):
        self.gram = 8.*np.eye(9)
        self.cross = np.zeros((9, 6))
        self.n = 0

    def read(self, sample):
        _, f, key = sample
        return f+SCALE*np.clip(key@np.linalg.solve(self.gram, self.cross), -2., 2.)

    def observe(self, sample, label):
        if sample is None or label is None:
            return
        _, f, key = sample
        self.gram += np.outer(key, key)
        self.cross += np.outer(key, np.clip((np.asarray(label)-f)/SCALE, -4., 4.))
        self.n += 1


def practice(games):
    model = Residual()
    for g in games:
        point, = g['points']
        obs = point['obs']
        for r in g['requests'][1:]:
            t = r['tick']
            sample = sight(o[1] for o in obs[t:t+46])
            model.observe(sample, r['revision'].get('later'))
    return model


def memories(prior):
    return {role: deepcopy(prior) if role != 'cold' else Residual() for role in LEARNERS}


def early(f, revision):
    """Reconstruct the active query, never consuming a later label."""
    if revision.get('advance'):
        return np.array(revision['advance'][-1]['forecast'])
    if revision['changed']:
        return np.array(f)+revision['gain']*(revision['weight']*np.array(revision['delta']))
    return np.array(f)


def crossing(arm, shift, measured, f, k):
    """Interpolate at the first approach to the face in the inherited movement."""
    ticks = np.arange(max(k, tracking.TAPS), len(measured))
    offsets = ticks-60.*f[2]
    use = (offsets >= -12.) & (offsets <= 9.)
    times = ticks[use]
    if len(times) < 2:
        return None
    aim = np.zeros((len(times), 12))
    aim[:, 10] = offsets[use]/6.
    ball = tracking.flight.target(f, aim)[0]
    pose = arm.pose(measured[times])
    gap = ball-pose[:, :3]-shift
    norm = pose[:, 3:]*np.sign(pose[:, 4:5])
    depth = (norm*gap).sum(1)
    candidates = np.flatnonzero((depth[:-1] >= .026) & (depth[1:] < .026))
    if len(candidates) == 0:
        return None
    a = int(candidates[0])
    u = (depth[a]-.026)/(depth[a]-depth[a+1])
    t = times[a]+u
    q = (1.-u)*measured[times[a]]+u*measured[times[a+1]]
    face = arm.pose(q)[0]
    n = face[3:]*np.sign(face[4])
    delta = (1.-u)*ball[a]+u*ball[a+1]-face[:3]-shift
    return t, q, n, delta-n*(n@delta)


def offset(jac, normal, tangent, low, high):
    """Project a tangential displacement while penalizing face and depth changes."""
    radius = np.linalg.norm(tangent)
    if radius <= .065:
        return np.zeros(5)
    delta = tangent*(1.-.050/radius)
    # Translation in m, depth in m and normal direction in radians. Constrain
    # joints with inadequate travel before distributing the remaining error.
    A = np.vstack((jac[:3]/.010, normal@jac[:3]/.004, jac[3:]/.033, np.eye(5)/.14))
    b = np.r_[delta/.010, np.zeros(9)]
    change = np.zeros(5)
    free = np.ones(5, dtype=bool)
    for _ in range(5):
        change[free] = np.linalg.lstsq(A[:, free], b-A[:, ~free]@change[~free], rcond=None)[0]
        excess = change-np.clip(change, low, high)
        if not np.any(excess):
            break
        i = int(np.argmax(abs(excess)))
        change[i] = np.clip(change[i], low[i], high[i])
        free[i] = False
    return change


def feedback(arm, shift, tape, limits, refs, measured, f, k, reverse=False):
    """Add one rate pulse. No selection among simulated or trial movements."""
    meet = crossing(arm, shift, measured, f, k)
    info = dict(f=f.tolist(), changed=False)
    if meet is None:
        return tape, info
    t, q, n, tangent = meet
    info.update(t=float(t), radius=float(np.linalg.norm(tangent)), tangent=tangent.tolist())
    end = int(t)-1
    if t-k < 5 or info['radius'] <= .065:
        return tape, info
    step, lo, hi = limits[:, :5]
    region = refs[end:min(len(refs), end+4)]
    low = np.maximum(lo-region.min(0), -.20)
    high = np.minimum(hi-region.max(0), .20)
    target = offset(arm.tangent(q), n, tangent, low, high)
    if reverse:
        target = -target
    weights = np.sin(np.pi*(np.arange(end-k)+.5)/(end-k))**2
    corrected = tape.copy()
    corrected[k:end] += (weights/weights.sum())[:, None]*(target/step)
    corrected = np.clip(corrected, -.8, .8)
    info.update(changed=not np.array_equal(tape, corrected), target=target.tolist(), end=end)
    return corrected, info


def decide(arm, shift, limits, weights, models, ref, tape, f, sample):
    """All readouts see the same pre-intervention movement and optical prefix."""
    if sample is None:
        return {role: tape for role in ROLES}, {}
    k, raw, _ = sample
    refs = tracking.references(ref, tape, limits)
    measured = tracking.prediction(refs, weights)
    proposals = dict(raw=raw, early=f, reverse=raw)
    proposals.update({role: model.read(sample) for role, model in models.items()})
    actions = {'base': tape}
    details = {}
    for name, forecast in proposals.items():
        actions[name], details[name] = feedback(arm, shift, tape, limits, refs, measured,
                                               forecast, k, name == 'reverse')
    return actions, details

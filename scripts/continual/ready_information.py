"""CL1941. A short calibration and a causal joint-rate correction. No simulator imports."""
import numpy as np


def sampled(curves):
    """CL1939's finite step response, sampled at the actual read times."""
    w = np.asarray(curves, float)
    if w.shape != (3, 3, 3, 9) or not np.isfinite(w).all():
        raise ValueError("Need three finite direction hypotheses on three axes")
    if not np.all(w[:, :2] == w[:1, :2]) or not np.all(w[..., -1] == w[0, 0, :, -1]):
        raise ValueError("Hypotheses must share every non-opening response and plateau")
    return np.concatenate([.04*w[..., :1], .96*w[..., :-1]+.04*w[..., 1:], w[..., -1:]], axis=-1)


def responses(commands, step):
    """Position predictions on issued writes only, axis before hypothesis."""
    u = np.asarray(commands, float)
    if u.ndim < 2 or u.shape[-1] != 3 or not np.isfinite(u).all():
        raise ValueError("Expected a chronological list of three-axis writes")
    positive = np.maximum(0., u)
    opening = positive*(np.cumsum(u < 0., axis=-2) == 0)
    extra = opening[..., None]*0.
    base = np.cumsum(u, axis=-2)*step[0, 0, :, -1]
    n = u.shape[-2]
    extra = np.broadcast_to(extra, (*u.shape, 3)).copy()
    for k in range(min(n, 9)):
        h = step[..., k]-step[..., -1]
        ix = slice(None, n-k)
        base[..., k:, :] += ((u[..., ix, :]-positive[..., ix, :])*h[0, 0]
                             +positive[..., ix, :]*h[0, 1])
        extra[..., k:, :, :] += opening[..., ix, :, None]*(h[:, 2]-h[0, 1]).T
    return base[..., None]+extra


def evidence(prior, pred, reading):
    """Robust per-axis predictive evidence. Columns represent lead, nominal, delay."""
    error = np.asarray(reading)[..., None]-pred
    score = prior-2.5*np.log1p((error/1.1)**2)
    return np.maximum(-6., score-score.max(axis=-1, keepdims=True))


def probability(logp):
    p = np.exp(logp)
    return p/p.sum(axis=-1, keepdims=True)


def calibrate(predictions, readings):
    q = np.asarray(readings)
    p = np.broadcast_to(predictions, (*q.shape, 3))
    if q.shape[-1] != 3 or not np.isfinite(q).all():
        raise ValueError("Missing calibration receipt")
    score = np.zeros_like(p[..., 0, :, :], dtype=float)
    for j in range(q.shape[-2]):
        score = evidence(score, p[..., j, :, :], q[..., j, :])
    return score


def bound(want, raw, pos, previous, allowance):
    """CL1867's brake budget applied independently to each actor and simulation."""
    def cap(room):
        return np.minimum(8., np.minimum(room, np.floor((room+4.)*.5)))

    def charge(v):
        return (v*v+np.maximum(0., abs(v)-4.)**2).sum(-1)

    low = np.maximum(previous-4., -cap(34.+pos))
    high = np.minimum(previous+4., cap(34.-pos))
    brake = np.clip(0., low, high)
    sign = np.sign(raw)
    step = np.clip(np.floor(sign*np.maximum(0., sign*want)+.5), low, high)
    budget = allowance+charge(raw)
    while np.any(over := charge(step) > budget):
        room = np.where(abs(step) > abs(brake), abs(step), 0.)
        if np.any(over & (room.max(axis=-1) == 0.)):
            raise ValueError("Insufficient compulsory braking budget")
        which = room.argmax(axis=-1)[..., None]
        step -= np.sign(step)*((which == np.arange(3)) & over[..., None])
    return step, allowance+(raw*raw-step*step).sum(axis=-1)


class Rate:
    """Same parameters for every axis and offer. Input shapes are batch, joints."""

    def __init__(self, weights):
        self.w = np.array(weights, float)
        if self.w.ndim != 2 or self.w.shape[1] != 9 or not np.isfinite(self.w).all():
            raise ValueError("Expected nine coefficients per policy")
        self.reset()

    def reset(self):
        n = len(self.w)
        self.budget = np.zeros(n)
        self.prev, self.pos, self.ref = np.zeros((3, n, 3))
        self.negative = np.zeros((n, 3), bool)
        self.rates = np.zeros((n, 3, 4))

    def act(self, request, mass, holding=False):
        raw = np.asarray(request, float)
        self.negative |= raw < 0.
        self.rates[..., 1:] = self.rates[..., :-1].copy()
        self.rates[..., 0] = np.maximum(0., raw)*(~self.negative)
        if holding:
            step = np.sign(self.prev)*np.maximum(0., abs(self.prev)-4.)
            self.budget += (raw*raw-step*step).sum(-1)
        else:
            fast = np.einsum("njk,nk->nj", self.rates, self.w[:, 1:5])
            slow = np.einsum("njk,nk->nj", self.rates, self.w[:, 5:9])
            want = (raw+self.w[:, :1]*(self.ref-self.pos)
                    +mass[..., 0]*fast+mass[..., 2]*slow)
            step, self.budget = bound(want, raw, self.pos, self.prev, self.budget)
        self.prev = step.copy()
        self.pos += step
        self.ref += raw
        return step

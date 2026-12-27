"""CL1928. Recursive response memory with per-axis alternatives for loading."""
import numpy as np

from .body_surprise import HISTORY, Model, receipt, weights
from .body_surprise_action import Compensator

VAR = 16.
MODES = ("full", "persistent", "redraw", "reset", "latest")


def marginal(logp):
    """Integrate independent load alternatives within one body before comparing bodies."""
    peak = logp.max(axis=1, keepdims=True)
    a = np.exp(logp-peak)
    total = a.sum(axis=1, keepdims=True)
    return a/total, (peak+np.log(total))[:, 0].sum(axis=1)


class JointMemory:
    """The public input is an issued increment followed by a measured increment."""

    def __init__(self, prior, mode="full"):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        w = prior.mean[:, :HISTORY+1].copy()
        p = prior.covariance[:, :HISTORY+1, :HISTORY+1].copy()
        w[:, -1], p[:, -1, -1] = 0., VAR
        self.initial = Model(w, p)
        self.bank = []
        self.active = self.pending = False

    def begin(self):
        if self.active:
            raise RuntimeError("Incomplete earlier movement")
        self.active = True
        self.age = 0
        self.q = np.zeros(3)
        self.x = np.zeros_like(self.initial.mean)
        old = self.bank[-1:] if self.mode == "latest" else self.bank
        self.old = [] if self.mode == "reset" else old
        states = [*self.old, self.initial]
        self.w = np.repeat(np.stack([m.mean for m in states])[:, None], 4, axis=1)
        self.p = np.repeat(np.stack([m.covariance for m in states])[:, None], 4, axis=1)
        # Load alone can change without erasing all the impulse coefficients.
        self.p[:-1, :, :, -1, -1] += .25
        self.w[:, 1, :, -1] *= -1
        self.p[:, 1, :, :-1, -1] *= -1
        self.p[:, 1, :, -1, :-1] *= -1
        self.w[:, 2:, :, -1] = 0.
        self.p[:, 2:, :, -1, :] = 0.
        self.p[:, 2:, :, :, -1] = 0.
        self.p[:, 3, :, -1, -1] = VAR
        self.base = np.ones(len(states))
        if self.old:
            self.base[:-1] = .30/len(self.old)
            self.base[-2] += .4
            self.base[-1] = .3
        probs = np.tile([.5, .15, .15, .2], (len(states), 1))
        if self.mode == "persistent":
            probs[:-1] = [1., 0., 0., 0.]
        if self.mode == "redraw":
            probs[:-1] = [0., 0., .4, .6]
        probs[-1] = [0., 0., .4, .6]
        with np.errstate(divide="ignore"):
            self.logp = np.log(np.repeat(probs[:, :, None], 3, axis=2))
        self._mix()

    def _mix(self):
        self.load_p, evidence = marginal(self.logp)
        self.body_p = weights(np.log(self.base)+evidence)
        self.mix = self.body_p[:, None, None]*self.load_p

    def estimate(self):
        return np.einsum("blj,blja->ja", self.mix, self.w)

    def predict(self, issued, *, active=True):
        if not self.active or self.pending or (not active and self.age):
            raise RuntimeError("One forecast per interval, preparation first")
        delta = receipt(issued)
        self.x[:, 1:HISTORY] = self.x[:, :HISTORY-1].copy()
        self.x[:, 0] += delta
        self.age += int(active)
        self.x[:, -1] = min(1., self.age*.5)
        self.pred = np.einsum("blja,ja->blj", self.w, self.x)
        self.pending = True
        return np.einsum("blj,blj->j", self.mix, self.pred)-self.q

    def observe(self, change):
        if not self.pending:
            raise RuntimeError("Observation without a preceding prediction")
        self.q += receipt(change)
        err = self.q-self.pred
        px = np.einsum("bljad,jd->blja", self.p, self.x)
        var = 1.+np.einsum("blja,ja->blj", px, self.x)
        self.logp -= .5*(np.log(var)+5.*np.log1p(.25*err**2/var))
        gain = px/var[..., None]
        self.w += gain*err[..., None]
        self.p -= gain[..., :, None]*px[..., None, :]
        self._mix()
        self.pending = False

    def finish(self):
        if not self.active or self.pending or not self.age:
            raise RuntimeError("An active response is required before storage")
        b = int(self.body_p.argmax())
        m = self.load_p[b]
        w = np.einsum("lj,lja->ja", m, self.w[b])
        dev = self.w[b]-w
        p = np.einsum("lj,ljad->jad", m, self.p[b]+dev[..., :, None]*dev[..., None, :])
        bank = [item for j, item in enumerate(self.old) if j != b]
        self.bank = (bank+[Model(w, p)])[-8:]
        self.active = False


def player(prior, role):
    """CL1867 readout sums coefficients from HISTORY onward, here just one amplitude."""
    if role in ("raw", "endpoint", "cl1867"):
        return Compensator(prior, "full" if role == "cl1867" else role)
    if role not in (*MODES, "frozen", "wrong", "skip_bounce"):
        raise ValueError(role)
    a = Compensator(prior, role if role in ("wrong", "frozen") else "full")
    a.model = JointMemory(prior, role if role in MODES else "full")
    return a

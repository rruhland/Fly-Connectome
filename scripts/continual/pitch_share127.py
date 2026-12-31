"""Public pitch feedback for a single attempt with carried acceleration evidence."""
from dataclasses import dataclass
from math import isfinite, tanh
from . import ready_clock92 as earlier

ZERO = (0.,)*3


def sat(x, limit=2.):
    return min(limit, max(-limit, x))


def mean(x):
    return sum(x)/3.


@dataclass(frozen=True)
class Evidence:
    cross: float = 0.
    energy: float = 0.
    n: int = 0

    def update(self, shoulder, elbow):
        if not (isfinite(shoulder) and isfinite(elbow)):
            raise ValueError("Invalid acceleration")
        return Evidence(self.cross-shoulder*elbow, self.energy+elbow*elbow, self.n+1)

    def estimate(self):
        return sat((self.cross-.10*self.energy)*5./(90.+self.energy), 1.)


class Load:
    def __init__(self, weights, evidence, mode="carry"):
        if (mode not in ("carry", "reset", "frozen", "reverse") or len(weights) != 48 or
            not all(map(isfinite, weights))):
            raise ValueError("Invalid movement")
        self.w = tuple(float(v) for v in weights)
        self.evidence = evidence if mode in ("carry", "reverse") else Evidence()
        self.mode = mode
        self.smooth = 0.
        self.prev = None

    def read(self, h, v, ref, rate, q, dq):
        last = self.prev or ZERO
        s, e = dq[0]-last[0], dq[1]-last[1]
        if self.prev is not None and self.mode != "frozen":
            self.evidence = self.evidence.update(s, e)
        self.prev = tuple(dq)
        self.smooth += .46*(dq[0]-self.smooth)
        z, a = sat((h-.065)/.10), sat(v/1.4)
        m = (-1 if self.mode == "reverse" else 1)*self.evidence.estimate()
        x = (1., z, a, abs(a), z*a, mean(ref)/22., mean(rate)/6.,
             sat((mean(ref)-mean(q))/14.), sat(mean(dq)/5.), ref[0]/26., rate[0]/6.,
             dq[0]/4., s/4., e/6., rate[1]/6., dq[1]/6., ref[1]/26.,
             sat((ref[0]-q[0])/16.), self.smooth/4., m, m*a, m*rate[1]/6., m*e/6., m*z)
        def unit(start):
            u = 0.
            for k, value in enumerate(x):
                u += self.w[start+k]*value
            return 21.*tanh(u/6.)
        lift, share = unit(0), unit(24)
        return lift-share, lift+.626*share, lift+.374*share


class Actor(earlier.Actor):
    def __init__(self, model, curve):
        super().__init__(model, curve)
        self.load = Load(*model["coordination"])

    def _infer(self, ref, q, dq, cue):
        delta = self.load.read(cue.height, cue.speed, ref, self.rate, q, dq)
        old = self.weights
        self.weights = list(old)
        for k, change in enumerate(delta):
            self.weights[k*12] += change
        try:
            return super()._infer(ref, q, dq, cue)
        finally:
            self.weights = old

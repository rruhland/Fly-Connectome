"""CL2105. Retain feedback between openings, never a simulator or lesson search."""
from pathlib import Path
import json

import numpy as np

from . import rally_depth105 as motion, rally_depth105_margin as closing


def load(files):
    files.update([motion.MODEL, *(Path(m.__file__) for m in (motion,motion.arrival_clock,closing,closing.close)),
                  Path(__file__)])
    data = json.loads(motion.MODEL.read_bytes())
    weights = np.array(data["warning"]), np.array(data["direction"])
    for x,n in zip(weights,(14,17),strict=True):
        if x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError("invalid opening parameters")
    return weights


def strength(risk):
    return float(np.clip((risk-40.)/10.,0.,1.))


class Memory:
    """Share successful intensities across comparable forecasts. Probe after loss."""
    def __init__(self, weights, writes):
        self.warning, self.direction = weights
        self.writes = writes
        self.lessons = []

    def read(self, f, x):
        risk = float(x@self.warning)
        base = strength(risk)
        key = np.array([risk/8,abs(f[0])/.12,f[4]/.6,x[-2]])
        if risk < 29.:
            return risk, 0., None
        if risk < 44. or f[2] <= .48:
            return risk, 0., (key,0.)
        total, mass = 2.*base, 2.
        for previous, amount, win in self.lessons:
            weight = np.exp(-.5*np.sum((key-previous)**2))
            # Success recalls the actual rate. A prior failure invites more
            # travel near the warning threshold or less after saturation.
            target = amount if win else (amount+.4 if amount < .7 else amount-.25)
            total += weight * target
            mass += weight
        amount = float(np.clip(total/mass, max(0.,base-.045),min(1.,base+.045)))
        return risk, amount, (key,amount)

    def result(self, cue, win):
        if cue is not None and self.writes:
            self.lessons.append((*cue, bool(win)))


class Opening:
    def __init__(self, memory, limits):
        self.memory = memory
        self.limits = limits
        self.f = self.risk = self.cue = self.amount = self.onset = self.tape = None
        self.closed = False
        self.k = 0

    def step(self, u, x, forecast=None, stop=False):
        if self.closed:
            return u
        if stop:
            self.closed = True
            return u
        if forecast is not None:
            if self.f is not None or abs(forecast[0]) > .24:
                self.closed = True
                return u
            self.f = np.array(forecast)
        if self.f is None:
            return u
        k = self.k
        self.k += 1
        if self.risk is None:
            sample = motion.features(self.f,k,x)
            if sample is None:
                return u
            self.risk, self.amount, self.cue = self.memory.read(self.f, sample)
            if not self.amount:
                self.closed = True
                return u
            self.onset = k
            self.tape = self.amount*closing.pulse(self.f,sample,self.memory.direction,k,self.limits[0])
        if k-self.onset >= len(self.tape):
            self.closed = True
            return u
        return np.clip(u+self.tape[k-self.onset],-.8,.8)

    def outcome(self, win):
        self.memory.result(self.cue, win)
        self.cue = None


def extend(base):
    """Call depth.outcome on the opening's public award or terminal fault."""
    class Controller(base):
        def point(self):
            super().point()
            self.depth = Opening(self.ordinary.depth_memory, self.limits)

        def step(self, receipt,x,q,ref,view):
            a = self.ordinary
            n = len(a.requests)
            original = super().step(receipt,x,q,ref,view)
            new = a.player.f if n < len(a.requests) else None
            u = self.depth.step(original,x,new,a.recovering or self.first_offer.onset is not None)
            self.previous = u.copy()
            return u
    return Controller

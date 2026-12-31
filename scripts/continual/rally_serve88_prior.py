"""CL2088. Predict a reversible early joint shift using a rising public packet."""
from dataclasses import dataclass
import numpy as np

from . import rally_serve88 as drive


@dataclass
class Skill(drive.Skill):
    projection: np.ndarray


def rising(x):
    return (x is not None and .62 < x[1] < .95 and
            x[2] > 1. and x[4] > .85 and x[5] > 0.)


def features(x):
    return np.array([x[0],x[3]/4.])


def learn(bank, initial, games):
    design, travel = [], []
    for g in games:
        p, r = g["points"][0], g["requests"][0]
        x = next((o[1] for o in p["obs"][:r["tick"]] if rising(o[1])), None)
        if x is None:
            continue
        h = np.array(p["obs"][0][3])[:5]
        z = drive.prior.motor.code(None,bank,h,np.array(r["choice"]["f"]),h,"rear")
        design.append(features(x))
        travel.append((z[:5]-h)[[0,4]])
    projection = np.linalg.lstsq(design, travel, rcond=None)[0]
    return Skill(**vars(initial), projection=projection)


def shift(packet, limits, skill):
    amount = np.zeros(5)
    amount[[0,4]] = .5*(features(packet) @ skill.projection)
    step = limits[0]
    rate = np.minimum(.8,.95*skill.speed/step)
    # A tapered velocity pulse followed by its reverse unless an inward view
    # replaces the movement in the meantime.
    weights = np.array([.35,.8,1.,1.,1.,1.,.8,.35,0.,0.])
    pulse = weights[:,None]*np.clip(amount/weights.sum()/step,-rate,rate)
    return np.vstack((pulse,-pulse[:8]))


class Opening(drive.Opening):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.inbound = None

    def issue(self,x,q,ref,forecast=None,recovering=False):
        if self.finished:
            return None
        if self.home is None:
            self.home = np.array(ref[:5])
        t = self.k
        self.k += 1
        if recovering or (forecast is not None and self.onset is None):
            self.finished = True
            return None
        if self.onset is None and rising(x):
            self.onset = t
            self.tape = shift(x,self.limits,self.skill)
        if self.inbound is None and self.cue is None and forecast is None:
            self.start = drive.leading(self.bank,self.home,self.skill,x)
            if self.start is not None:
                if self.onset is None:
                    self.onset = t
                self.inbound = t
                self.tape = drive.launch(self.start,self.home,self.limits,self.skill)
        if self.onset is None:
            return None
        if forecast is not None:
            self.cue = t
            self.tape, self.reserve = drive.finish(
                self.bank,self.home,self.limits,self.skill,np.asarray(forecast),
                np.asarray(q[:5]), np.asarray(ref[:5]), self.last)
        j = t-max(i for i in (self.onset,self.inbound,self.cue) if i is not None)
        self.last = self.tape[j] if j < len(self.tape) else np.zeros(5)
        if self.suppress and self.cue is None:
            self.last = np.zeros(5)
        return self.last

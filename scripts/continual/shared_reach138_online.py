"""Public chronological memory and direct preparation, with prior opening and recovery."""
from copy import deepcopy
from dataclasses import dataclass,replace
import numpy as np
from . import shared_reach138_feedback as feedback

base = feedback.base
vision = base.servo.wide.vision


class Learning:
    """Read a later camera estimate upstream of the short front strokes."""
    def __init__(self,forecast):
        self.f = np.array(forecast)
        self.samples = []
        self.key = self.up = self.label = None

    def read(self,packet):
        k = len(self.samples)
        if k>=46 or self.label is not None:
            return None
        self.samples.append(packet)
        if k==base.STEP:
            self.key = vision.glimpse(self.f,self.samples)
        if self.key is None or packet is None or k<=base.STEP:
            return None
        _,y,z,_,vy,vz = packet
        if self.up is None:
            if vz>.20 and z>.81 and vy<-1.2:
                self.up = k
            return None
        if k-self.up<2 or not (-1.245<y<=-1.16 and .79<z<1.6 and -7.<vy<-1.2):
            return None
        later = vision.transit.cam.flight(packet,True)[0]
        later[2] += k/60.
        self.label = (k,later)
        return self.key,later


@dataclass(frozen=True)
class Skill:
    early: object
    prepare: object
    banks: object
    heights: object = None
    lag: int | None = None

    def player(self,prior,ready,f,prev):
        if self.heights is None:
            return base.Stroke(self.banks,prior,ready,f,prev)
        return feedback.Stroke(self.banks,prior,ready,f,prev,heights=self.heights,lag=self.lag)


def seed(memory,prior):
    """Initialize an inherited CL2066 optical store once per independent history."""
    if memory.map.n:
        raise ValueError("expected a fresh optical memory")
    memory.map = deepcopy(prior.eye)
    return memory


def extend(controller,skill):
    """Pair with a CL2095 player whose ordinary.retarget was seeded once."""
    class Controller(controller):
        def point(self):
            super().point()
            self.preparation138 = self.learning138 = self.stroke138 = None

        def forecast(self,t):
            sign = super().forecast(t)
            self.preparation138 = self.learning138 = self.stroke138 = None
            f = skill.early.predict(self.track,self.lens)
            if f is None:
                self.current["public138"] = None
                return sign
            self.preparation138 = base.Ready(skill.prepare,f,self.limits,self.ref,self.previous)
            self.sign = int(base.direction(f))
            self.current.update(side=self.sign,public138=f.tolist(),front138=self.preparation138.front)
            return self.sign

        def prepare(self,t,receipt,x,ref):
            if self.preparation138 is None:
                return super().prepare(t,receipt,x,ref)
            return self.preparation138.issue(ref)

        def cue(self,t,ref,f):
            if self.preparation138 is None:
                return super().cue(t,ref,f)
            self.finish = t
            self.branch = "shared_reach"
            self.current.update(cue=t,branch=self.branch,ref=ref.tolist())
            self.learning138 = Learning(f)
            prior = replace(self.wide_skill,eye=self.ordinary.retarget.map)
            self.stroke138 = skill.player(prior,self.preparation138,f,self.previous_q)

        def command(self,t,u):
            if self.stroke138 is None:
                return super().command(t,u)
            rate = self.stroke138.step(self.packet,self.q,self.ref)
            later = self.learning138.read(self.packet)
            if later is not None:
                memory = self.ordinary.retarget
                changed = memory.writes and memory.map.learn(*later)
                self.current.update(later138=t,written138=bool(changed))
            return rate
    return Controller

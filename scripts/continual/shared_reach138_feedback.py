"""Read one motion and a measured vertical response. No replanning during a turn."""
from pathlib import Path
import numpy as np
from . import shared_reach138 as base, shared_reach138_update as update

PLAN = base.ROOT/"FEEDBACK.md"
SIGMA = .045


def perturb(z,t,k,n):
    """Hermite change in the desired joint reference, zero on the observed prefix."""
    dt = np.clip(t+z[10],7.,39.)
    duration = max(1.,dt-k)
    frame = np.arange(n+1)
    r = np.clip((frame-k)/duration,0.,1.)
    h = r*r*(3.-2.*r)
    v = duration*r*r*(r-1.)+np.maximum(0.,frame-dt)-base.servo.wide.response.ramp(frame-dt-1.,3.)
    return h[:,None]*z[:5]+v[:,None]*z[5:10]


def correct(tape,z,f,code,k,dz,limits):
    plan = np.clip(60.*f[2]-base.STEP+code[10],7.,39.)
    if plan-k<4.:
        return tape
    strength = np.clip(dz/SIGMA,-1.25,1.25)*np.clip((plan-k-4.)/2.,0.,1.)
    off = perturb(z*strength,plan,k,len(tape))
    return np.clip(tape+np.diff(off,axis=0)/limits[0],-.8,.8)


def restore(z,side):
    value = base.restore(z,side)
    if side<0:
        value[11:21] *= np.tile(base.AXES,2)
    return value


class Stroke(base.Stroke):
    def __init__(self,*args,heights,lag=2,**kwargs):
        super().__init__(*args,**kwargs)
        self.lag = lag
        self.heights = heights
        self.revision = None

    def step(self,packet,q,ref):
        k = len(self.packets)
        if k>=46:
            return np.zeros(5)
        if k<base.STEP:
            return super().step(packet,q,ref)
        self.packets.append(packet)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if k==base.STEP:
            self.arrival = base.predict(self.f,self.packets,self.prior)
            f,pose,side = base.target(self.arrival,ref,self.ready.front)
            self.code = restore(self.bank.read(f,pose),side)
            self.tape = base.servo.rates(self.code,self.arrival,ref,self.ready.last,self.ready.limits)
            self.observation = update.Evidence(self.arrival)
        elif self.lag is not None and self.revision is None:
            obs = self.observation.read(k,packet)
            if obs is not None and obs[0]==self.lag:
                dz = self.heights[self.lag].evaluate(obs[1])
                self.revision = (k,dz)
                self.tape = correct(self.tape,self.code[11:],self.arrival,self.code,k-base.STEP,dz,
                                    self.ready.limits)
        v = self.tape[k-base.STEP]
        return self.guard.issue(q,ref,v) if self.guard is not None else v

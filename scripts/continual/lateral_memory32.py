"""CL2032. Between-attempt correction from earlier horizontal optical residuals."""
from dataclasses import dataclass
from math import isfinite
import numpy as np

from . import edge_return_evidence as guard, edge_return as motor, edge_return_session as active

TICK = 2.*np.pi/4096


def velocity(t,x):
    if len(t)<3 or np.ptp(t)<.045:
        return None
    dt = t-np.mean(t)
    v = np.dot(dt,x)/np.dot(dt,dt)
    rms = np.sqrt(np.mean((x-np.mean(x)-v*dt)**2))
    if abs(v)>.60 or rms>.004:
        return None
    return float(v),float(rms),len(t)


def evidence(points,reading):
    """Read a completed guarded public sequence, with no impact labels."""
    if reading is None or reading.arcs[1][2]<=0.:
        return None
    rows = np.array(points,dtype=float)
    if rows.ndim!=2 or rows.shape[1]!=2 or not np.isfinite(rows).all() or (np.diff(rows[:,0])<=0).any():
        return None
    closing,rebound,quality,when,_,_ = reading.arcs[1]
    time,x = rows.T
    t = time-when
    values = []
    for sign in (-1.,1.):
        use = (sign*t>=.012)&(sign*t<=.145)
        fit = velocity(t[use],x[use])
        if fit is None:
            return None
        values.append(fit)
    jump = closing*(1.+rebound)
    if not (isfinite(jump) and .8<jump<5. and 0.<quality<=1.):
        return None
    return dict(before=values[0],after=values[1],jump=jump,quality=quality,when=when)


class Trace(guard.Trace):
    """Match each horizontal observation to a frame in the existing turn estimator."""
    def __init__(self):
        super().__init__()
        self.x = {}

    def observe(self,obs,request,receipt):
        super().observe(obs,request,receipt)
        if not self.valid or obs.blade is None or request.ended:
            return
        stamps = {q[0] for q in self.points}
        for f in obs.frames:
            if (f.stamp not in stamps or f.stamp in self.x or f.stamp>obs.time
                    or (f.processed is not None and f.processed>obs.time)
                    or f.ball is None or f.face is None):
                continue
            x = (f.ball[0]-obs.blade[0])*.076/obs.blade[2]
            if isfinite(x) and abs(x)<=.19:
                self.x[f.stamp] = x

    def horizontal(self):
        return [(t,self.x[t]) for t,_,_ in self.points[:guard.public.speed_curve.READS] if t in self.x]


@dataclass(frozen=True)
class Learning:
    gain: float
    incoming: float
    share: tuple


CANDIDATES = dict(wrist=Learning(.28,0.,(0.,0.,1.)),shared=Learning(.46,0.,(.27,.27,.46)),
                  drift=Learning(.46,.70,(.27,.27,.46)))


class Memory:
    def __init__(self,law):
        self.law = law
        self.count = 0
        self.value = 0.

    def update(self,reading):
        if reading is None:
            return
        dv = reading["after"][0]-(1.-self.law.incoming)*reading["before"][0]
        error = dv/reading["jump"]/TICK
        confidence = min(1.,reading["quality"]/.45)
        if not isfinite(error) or not 0.<confidence<=1.:
            raise ValueError("Invalid optical difference")
        correction = confidence*(self.law.gain*np.clip(error,-32.,32.)+.15*self.value)
        self.value = float(np.clip(self.value-correction,-16.,16.))
        self.count += 1

    def adjustment(self,state):
        level,_,_,trust = state
        weight = trust*np.clip((level-.55)/.09,0.,1.)
        return weight*self.value*np.array(self.law.share)


class Frame(motor.Frame):
    """Reuse CL1992 displacement, receipt handling and direct rate feedback."""
    def __init__(self,offset):
        super().__init__(1,"follow")
        self.offset = np.asarray(offset,dtype=float)
        if self.offset.shape!=(3,) or not np.isfinite(self.offset).all() or abs(self.offset).sum()>16.000001:
            raise ValueError("Invalid prior displacement")

    def rates(self,w,ref,rate,q,dq,gap,speed,goal,active):
        return super().rates(w,ref,rate,q,dq,gap,speed,goal+self.offset,active)


class Session(active.Session):
    def __init__(self,weights,steering,state,offset,*,empty=None):
        super().__init__(weights,steering,state,empty=empty)
        self.frame = Frame(offset)

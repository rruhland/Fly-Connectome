"""CL1958. Offline observation -> proposal -> receipt. No device or supervisor."""
from dataclasses import dataclass
from math import isfinite, tau
import numpy as np

from . import field_rates as rates, field_vision

TICK = tau/4096


@dataclass(frozen=True, slots=True)
class Cue:
    """Latest accepted center gap and secant at exposure, without lookahead."""
    stamp: float
    height: float
    speed: float
    dt: float
    lateral: float
    side_speed: float


@dataclass(frozen=True, slots=True)
class Proposal:
    # Radian increments relative to the supplied current reference.
    change: tuple
    enabled: bool
    ended: bool
    reason: str
    cue: Cue | None
    confirm: bool
    rebound: bool


class Screen:
    def __init__(self):
        self.newest = None
        self.cue = None

    def read(self,frames,blade,accepted,now):
        """Use at most one new exposure per encoder read, in host time."""
        if blade is None:
            self.cue = self.newest = None
            return None,False
        latest = next((f for f in reversed(frames)
                       if f.stamp==accepted and f.ball is not None and f.face is not None),None)
        fresh = False
        if latest is not None:
            scale = .076/blade[2]
            h = (latest.face[1]-latest.ball[1])*scale
            x = (latest.ball[0]-latest.face[0])*scale
            if -.005<h<.31 and abs(x)<.19:
                if self.newest is not None:
                    s,y,right = self.newest
                    dt = latest.stamp-s
                    if .010<=dt<=.100:
                        self.cue = Cue(latest.stamp,h,(h-y)/dt,dt,x,(x-right)/dt)
                        fresh = True
                self.newest = latest.stamp,h,x
        if self.cue is not None and now-self.cue.stamp>.1667:
            self.cue = None
        return self.cue,fresh


class Session:
    """Research proposals with no ability to authorize, schedule or send motion.

    'side' starts earlier for diagnosis. Neither optical test is permission.
    Store only current public observations, past receipts and acquired weights.
    """
    def __init__(self,weights,gate="strict"):
        w = np.asarray(weights,dtype=float)
        if w.shape!=(rates.DIM,) or not np.isfinite(w).all() or gate not in ("strict","side"):
            raise ValueError("Invalid acquired motor or gate")
        self.weights = w.copy()
        self.gate = gate
        self.vision = field_vision.Observer()
        self.screen = Screen()
        self.zero = self.home = self.rate = self.last_q = self.expected = None
        self.when = self.pre_write = None
        self.active = False
        self.ended = False

    def predict(self,obs):
        if self.pre_write is not None:
            raise RuntimeError("Receipt due")
        q,ref = (np.asarray(x,dtype=float) for x in (obs.q,obs.ref))
        if (q.shape!=(5,) or ref.shape!=(5,) or not np.isfinite(q).all()
                or not np.isfinite(ref).all() or not isfinite(obs.time)):
            raise ValueError("Invalid public feedback")
        self.pre_write = ref.copy()
        if self.zero is None:
            self.zero = q.copy()
            self.home = ref.copy()
            self.last_q = np.zeros(3)
            self.rate = np.zeros(3)
        mismatch = self.expected is not None and np.max(abs(self.expected-ref))>TICK*.51
        missed = self.when is not None and not .016-1.e-8<=obs.time-self.when<=.055+1.e-8
        self.when = obs.time
        vision = self.vision.observe(obs)
        cue,fresh = self.screen.read(obs.frames,obs.blade,vision.stamp,obs.time)
        reason = "waiting"
        if not obs.valid or obs.hold or obs.resumed or mismatch or missed:
            self.ended = True
            reason = "feedback interrupted"
        if self.active and (cue is None or obs.blade is None):
            self.ended = True
            reason = "expired"
        if fresh and not self.ended and not self.active:
            side = cue.speed<-.45 and cue.height<.24 and cue.dt<=.070
            self.active = bool(vision.engage if self.gate=="strict" else side)
        counts = np.rint(((ref-self.home)/TICK)[1:4])
        actual = np.rint(((q-self.zero)/TICK)[1:4])
        movement = np.zeros(5)
        if self.active and not self.ended:
            if (abs(counts)>34).any() or (abs(self.rate)>8).any():
                self.ended = True
                reason = "outside simulated practice"
            else:
                movement[1:4] = self.infer(counts,self.rate,actual,actual-self.last_q,cue)
                reason = "new exposure" if fresh else "recent exposure"
        self.last_q = actual.copy()
        return Proposal(tuple(map(float,movement*TICK)),self.active and not self.ended,
                        self.ended,reason,cue,vision.engage,vision.rebound)

    def infer(self,ref,rate,q,dq,cue):
        return rates.rates(self.weights,ref[None],rate[None],q[None],dq[None],
                           np.array([cue.height]),np.array([cue.speed]))[0]

    def accept(self,receipt):
        if self.pre_write is None:
            raise RuntimeError("No prediction for receipt")
        issued = np.asarray(receipt.issued,dtype=float)
        if (issued.shape!=(5,) or not np.isfinite(issued).all() or not receipt.valid or
                receipt.hold or receipt.resumed or receipt.ack is None or not isfinite(receipt.ack)
                or not self.when<=receipt.ack<=self.when+.050):
            self.ended = True
        else:
            self.rate = np.rint(((issued-self.pre_write)/TICK)[1:4])
            self.expected = issued.copy()
        self.pre_write = None

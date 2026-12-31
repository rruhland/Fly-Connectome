"""CL1992. Simulated public estimate -> bounded proposal -> receipt."""
from math import isfinite
import numpy as np

from . import field_session as base
from . import ready_orientation as angle
from . import edge_return as motor, edge_return_shift as law


class Screen(base.Screen):
    """Horizontal velocity of the ball in the stationary side camera."""
    def __init__(self):
        super().__init__()
        self.previous = None
        self.speed = 0.
        self.fresh = False

    def read(self, frames, blade, accepted, now):
        cue, fresh = super().read(frames, blade, accepted, now)
        self.fresh = False
        item = next((f for f in reversed(frames) if f.stamp==accepted and f.ball is not None
                     and f.face is not None),None)
        if blade is None or item is None or self.newest is None or self.newest[0]!=accepted:
            return cue,fresh
        if item.stamp>now or (item.processed is not None and item.processed>now):
            return cue,fresh
        x = (item.ball[0]-blade[0])*.076/blade[2]
        if isfinite(x) and self.previous is not None and fresh:
            stamp,old = self.previous
            dt = accepted-stamp
            if .010<=dt<=.100:
                self.speed = (x-old)/dt
                self.fresh = True
        self.previous = (accepted,x) if isfinite(x) else None
        return cue,fresh


class Session(base.Session):
    """One unoccupied exposure may be supplied before the first read.

    Each correction displaces where the learned rate feedback is evaluated,
    with all limits still measured from the actual reference.
    """
    def __init__(self, weights, parameters, state, *, cues="all", empty=None):
        super().__init__(weights)
        self.state = np.asarray(state, dtype=float).copy()
        self.parameters = np.asarray(parameters,dtype=float).copy()
        if (self.state.shape!=(4,) or not np.isfinite(self.state).all()
                or self.parameters.shape!=(law.DIM,) or not np.isfinite(self.parameters).all()):
            raise ValueError("Invalid correction")
        self.empty = empty
        self.orientation = angle.MISSING
        self.screen = Screen()
        self.frame = motor.Frame(1,"follow",cues)
        self.pending = None
        self.max_shift = 0.

    def initial(self,obs):
        return angle.from_empty(self.empty,obs.blade,obs.time)

    def predict(self,obs):
        if self.when is None:
            self.orientation = self.initial(obs)
            self.empty = None
        return super().predict(obs)

    def infer(self,ref,rate,q,dq,cue):
        tilt = self.orientation.tilt if self.orientation.present else 0.
        evidence = self.frame.read(np.array([tilt]),np.array([cue.lateral]),
                                   np.array([self.screen.speed]),np.array([self.screen.fresh]))
        target = law.target(self.parameters,evidence,self.state[None])
        before = self.frame.center.copy()
        step = self.frame.rates(self.weights,ref[None],rate[None],q[None],dq[None],
                                np.array([cue.height]),np.array([cue.speed]),target,
                                np.array([True]))[0]
        self.pending = before,step
        return step

    def accept(self,receipt):
        super().accept(receipt)
        if self.pending is not None:
            before,step = self.pending
            self.pending = None
            # An altered or rejected issue cannot establish the extra shift.
            changed = (self.rate!=step) | self.ended
            self.frame.center[0,changed] = before[0,changed]
            self.frame.last[0,changed] = 0.
            self.max_shift = max(self.max_shift,float(abs(self.frame.center).max()))

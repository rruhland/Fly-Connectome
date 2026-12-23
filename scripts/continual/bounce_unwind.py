"""Release accumulated pitch travel near the end of a lift."""
import numpy as np

from .bounce_follow import rising
from .bounce_fall import approach
from .bounce_leverage import Allocation
from .bounce_pitch import PITCH


def relax(action,offset,stride,gain):
    """Shorten only the raised side of each proposed displacement from home.

    This can reverse a lift increment. The caller must still apply normal
    step, backswing, workspace and joint limits before issuing a target.
    """
    if not 0.<=gain<=1.:
        raise ValueError("Invalid unloading fraction")
    out = action.copy()
    target = (offset+stride*action)[PITCH]
    out[PITCH] -= gain*np.minimum(target,0.)/stride[PITCH]
    return out


class Unwind(Allocation):
    """Offline comparison gated by the newest actual camera mark."""
    def __init__(self,window,follow,gain=.45,phase="all"):
        super().__init__(window,follow)
        if phase not in ("first","later","all"):
            raise ValueError("Unknown flight selection")
        self.gain = gain
        self.part = phase
        self.last = None
        self.flights = 0
        self.changes = 0

    def visible(self):
        samples = self.follow.samples
        if not self.follow.seen or not samples or samples[-1]["point"] is None:
            return False
        t = samples[-1]["stamp"]
        if t==self.last or not rising(samples):
            return False
        if self.last is None or t-self.last>.15:
            self.flights += 1
        self.last = t
        return self.part=="all" or (self.flights==1)==(self.part=="first")

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        if not self.visible():
            return base
        self.changes += 1
        return relax(base,offset,stride,self.gain)


def first_crossing(samples,center,active):
    """Host time at the original plane with the Desk 29 period correction."""
    estimate = approach(samples,center,active)
    if not estimate or estimate["fall_ms"] is None:
        return None
    ms = estimate["fall_ms"]-1.25*estimate["period_ms"]
    return active+ms*.001 if 0.<ms<200. else None


class Early(Allocation):
    """Start a short recovery when the release supports a future crossing.

    The fixed arm of the comparison uses optical timing only for eligibility.
    Replaying against the host clock preserves skipped and late exchanges.
    """
    def __init__(self,window,follow,center,clock,gain=.85,delay=0.,duration=.10,*,fixed=False):
        super().__init__(window,follow)
        self.center,self.clock = center,clock
        self.gain,self.delay,self.duration = gain,delay,duration
        self.estimated = False
        self.fixed = fixed
        self.start = None
        self.changes = 0

    def __call__(self,action,offset,stride,weight):
        base = super().__call__(action,offset,stride,weight)
        now = self.clock()
        if not self.estimated:
            crossing = first_crossing(self.follow.samples,self.center,now)
            if crossing is not None:
                self.start = now+.085 if self.fixed else crossing
            self.estimated = True
        if self.start is None or not 0.<=now-self.start-self.delay<self.duration:
            return base
        self.changes += 1
        return relax(base,offset,stride,self.gain)

"""CL2133. Read-only timing support for the later skill. The guard remains active."""
from pathlib import Path
import numpy as np
from . import long_rally133_feedback as feedback

PLAN = feedback.ROOT/"TIMING.md"


def support(info):
    k = info["k"]
    time = info["fresh"][2]
    target = 60.*time+info["code"][10]
    return bool(abs(time-info["first"][2])<=.5/60. and 7.<=target-k and target<=44.)


class Player(feedback.Player):
    use = None

    def step(self,x,q,ref,old):
        if self.use is False or self.k>=46:
            return old
        u = super().step(x,q,ref,old)
        if self.info and self.use is None:
            self.use = support(self.info)
        return u if self.use else old


def extend(base,models):
    class Controller(base):
        def point(self):
            super().point()
            self.revision133 = None

        def step(self,receipt,x,q,ref,view):
            a = self.ordinary
            count = len(a.requests)
            follow = self.start is not None
            prev,last = getattr(self,"previous_q",None),self.previous
            old = super().step(receipt,x,q,ref,view)
            if a.recovering:
                self.revision133 = None
                return old
            if len(a.requests)>count:
                self.revision133 = None
                if follow:
                    self.revision133 = Player(models,self.wide_skill,self.limits,a.player.f,prev,last)
            if self.revision133 is None:
                return old
            u = self.revision133.step(x,q,ref,old)
            self.previous = np.asarray(u[:5])
            return u
    return Controller

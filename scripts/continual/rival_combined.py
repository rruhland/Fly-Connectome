"""CL1979. Issue learned high moves from current optical and joint packets."""
from dataclasses import dataclass

import numpy as np

from . import rival_games as base, rival_damping, rally_extension_live as high


@dataclass(frozen=True)
class Library:
    high: tuple
    low: base.Models
    endpoint: object
    variant: str


class Controller(base.Controller):
    def __init__(self,ordinary,models):
        super().__init__(ordinary,models.low)
        self.library=models

    def point(self):
        super().point()
        self.previous=np.zeros(5)
        self.tall=None

    def forecast(self,t):
        super().forecast(t)
        self.tall=None
        hint=self.current["guess"]
        if high.use(hint):
            self.tall=high.High(self.library.high,self.home,self.reference,self.previous,self.limits,
                                np.asarray(hint))
            self.sign=1 if hint[0]>=0. else -1
        elif self.library.variant=="high":
            self.sign=0
        elif self.sign:
            self.ramp=rival_damping.Ramp("filter",self.reference[:5],self.limits,self.previous)
        self.current.update(side=self.sign,high=bool(self.tall))
        return self.sign

    def prepare(self,t,receipt,x,ref):
        if self.tall:
            return self.tall.prepare(receipt,x)
        if self.charge is None and not receipt:
            target=self.home+np.array([.55*self.sign,.68,1.15,-.08,.25*self.sign])
            return self.ramp.issue(target,.48)
        return super().prepare(t,receipt,x,ref)

    def cue(self,t,ref,f):
        if self.tall:
            self.branch=self.tall.cue(f)
            self.current.update(cue=t,branch=self.branch,ref=ref.tolist())
            return
        super().cue(t,ref,f)
        if self.branch=="wide":
            self.drive=self.library.endpoint.issue(f,ref,self.limits,(1.,False,0.,-.05))

    def command(self,t,u):
        if self.tall:
            return self.tall.command(self.packet,u,self.q,self.reference)
        return super().command(t,u)

    def step(self,receipt,x,q,ref,view):
        self.packet,self.q,self.reference=x,q,ref
        u=super().step(receipt,x,q,ref,view)
        self.previous=np.asarray(u[:5]).copy()
        return u

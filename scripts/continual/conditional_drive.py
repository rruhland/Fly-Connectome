"""CL527. Use observed joint response to select a writable body memory."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import relative_drive as response,local_inverse as fast,clock_transfer as prior
from .clock_transfer import scatter
from .scatter import study

ROOT = Path('artifacts/cl527_conditional_drive')
ROLES = ('conditional','always','frozen','online')


class Player(study.snapshot.reciprocal.Player):
    def __init__(self,bus):
        p = bus.player
        super().__init__(p.arm,bus.limits,p.model,p.effect,False)
        self.local = deepcopy(self.model)
        fast.temporary(self.local,'diagonal')
        self.enabled = False
        self.flight = prior.job.Exposure(self.flight)

    def step(self,x,q):
        self.local.observe(q,self.ref if self.tick else q,True)
        u = super().step(x,q)
        self.local.record(u)
        return u

    def read(self,q):
        slow = super().read(q)
        if self.enabled:
            frozen = self.model
            try:
                self.model = self.local
                slow[1:3] = super().read(q)[1:3]
            finally:
                self.model = frozen
        return slow


class Select:
    def __init__(self,bus,always):
        self.gate = response.Detector()
        self.bus = bus
        self.bus.player = Player(bus)
        self.always = always
        self.observations = []

    def step(self,x,q):
        t = self.bus.tick
        if t%2==0:
            state = self.gate.observe(q)
            self.observations.append((t,state))
            self.bus.player.enabled = self.always or bool(state)
        u = self.bus.step(x,q)
        if t%2==0:
            self.gate.issue(u*self.bus.limits[0,:5])
        return u


def transform(role,make,*args):
    if role in ('online','frozen'):
        return prior.transform(role,make,*args)
    assert role in ROLES
    bus = make('frozen',*args).__self__
    return Select(bus,role=='always').step


def condition(slot):
    release,(physics,lag) = prior.condition(slot)
    return release,(dict(physics,delay_steps=3),lag)


if __name__=='__main__':
    slot = int(sys.argv[1])
    roles = ROLES[2*(slot//2):2*(slot//2+1)]
    with patch.object(scatter,'condition',condition):
        scatter.run(slot%2,ROOT,roles,transform,(Path(__file__),Path(prior.__file__),Path(response.__file__),
                Path(response.sensor.__file__),Path(fast.__file__),Path(prior.job.__file__),
                Path(prior.job.visible_returns.__file__)))

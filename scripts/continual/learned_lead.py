"""CL530. Retain actual early samples and adapt the time remaining for a direct motor read."""
from pathlib import Path
import sys
import numpy as np
from . import timing_context as context,wrist_exchange as job
from .timing_context import archive,m,study,UNIT

ROOT = Path('artifacts/cl530_learned_lead')
ROLES = ('adaptive','fixed')


class Lead(study.snapshot.reciprocal.Player):
    def read(self,q):
        target = self.deadline
        try:
            self.deadline -= self.advance
            return super().read(q)
        finally:
            self.deadline = target


class Adapter:
    def __init__(self,bus,role):
        self.bus,self.role = bus,role
        p = bus.player
        bus.player = Lead(p.arm,bus.limits,p.model,p.effect,p.learn)
        bus.player.flight = p.flight
        self.memory = m.Memory(m.fit(archive.training())[0])
        self.trace = []

    def step(self,x,q):
        t = self.bus.tick
        if t%2==0 and t:
            error = np.rint(q[:5]/UNIT)-self.bus.sent/UNIT
            self.memory.observe(error)
        self.bus.player.advance = self.memory.shift if self.role=='adaptive' else 3/16
        u = self.bus.step(x,q)
        if t%2==0:
            self.memory.issue(u*self.bus.limits[0,:5])
            self.trace.append(self.bus.player.advance)
        return u


def transform(role,make,*args):
    assert role in ROLES
    bus = job.prior.transform('online',make,*args).__self__
    return Adapter(bus,role).step


if __name__=='__main__':
    job.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(m.__file__),
            Path(context.__file__),Path(archive.__file__),archive.TABLE))

"""CL1066. Learn how informative the last motor experience is for the next."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import intercept_body as old
from .intercept_body import live,game,motor
from .body_games import worker,digest,source,PITCH

ROOT = Path('artifacts/cl1066_response_persistence')
ALLOCATION = ROOT/'deck.json'
ORDER = (0,)*3+(1,)*3+(0,)*3+(2,)*3
ROLES = ('nominal','current','recent','learned')


def strength(i):
    return np.array([1.,*((.83,1.17,1.26),(1.34,.87,.79),(1.11,1.29,.73))[i],1.])


def allocate():
    path = old.deck.ALLOCATION
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    d['pins'][str(path)] = digest(path)
    d['deck']['assessment'] = d['deck']['assessment'][12:]
    assert len(d['deck']['assessment'])==len(ORDER)
    worker._write(ALLOCATION,d)


class Persistence(live.Reader):
    def __init__(self,limits,adaptive):
        super().__init__(limits,[])
        self.count = np.ones(2)
        self.adaptive = adaptive

    def begin(self):
        if hasattr(self,'likelihood'):
            # Previous predictions were fixed before their evidence arrived.
            if self.adaptive and len(self.priors)==2:
                evidence = (self.priors*self.likelihood).sum(axis=1).prod(axis=1)
                self.count += evidence/evidence.sum()
            self.history.clear()
            self.store()
        super().begin()
        if len(self.priors)==2:
            # joint_recall.posterior multiplies evidence on three axes.
            self.priors *= np.cbrt(self.count/self.count.sum())[:,None,None]


@contextmanager
def context():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(motor.__file__),Path(motor.train.__file__),
             Path(motor.motor.__file__),Path(motor.motor.ramp.__code__.co_filename),Path(old.deck.__file__),
             Path(motor.train.motion_attention.__file__),Path(live.__file__)}
    bank,excluded,_ = motor.train.training(files)
    roster = motor.train.load(ALLOCATION,files)['deck']
    assert excluded.isdisjoint(map(int,roster['fingerprints']))
    def preload(sources):
        sources.update(files)
        return []

    class Learning(live.Learning):
        def __init__(self,role,train,history):
            super().__init__(role,train,history)
            self.skill = motor.Rally('carry',train,bank)
            if role in ('recent','learned'):
                self.reader = Persistence(self.limits,role=='learned')

        def step(self,receipt,x,q):
            if self.role!='nominal':
                return super().step(receipt,x,q)
            u = self.skill.step(receipt,x,q,self.desired)
            center = self.desired[PITCH].copy()
            stride,lo,hi = self.limits
            self.desired = np.clip(self.desired+stride*u,lo,hi)
            return u,np.ones(3),center

    with (patch.multiple(live,ROOT=ROOT,ROLES=ROLES,ORDER=ORDER,lessons=preload,Learning=Learning),
          patch.object(source,'strength',strength),patch.object(game.baseline,'ALLOCATION',ALLOCATION),
          live.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1]=='allocate':
        allocate()
    else:
        slot = int(sys.argv[1])
        with context():
            (game.game.run if slot<4 else game.replay.run)(slot%4)

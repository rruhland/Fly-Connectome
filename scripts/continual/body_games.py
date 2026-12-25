"""CL1059. Retrieve an unknown body from unordered likelihoods of real movements."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import body_crossover as source,drive_rally as game
from .body_crossover import GRID,base,PITCH,worker,digest
from .joint_recall import posterior

ROOT = Path('artifacts/cl1059_body_games')
ROLES = ('carry','table','fixed','reset')
ORDER = (0,2,1,3,1,0,3,2,3,1,2,0)
N = len(ORDER)


def lessons(files):
    items = []
    for i in range(4):
        p = source.ROOT/f'case-{i}.json.gz'
        files.add(p)
        e = worker._read(p)['evidence']
        items.append(np.array(e['profiles']['bounce'])[:,PITCH])
    return items


class Reader:
    def __init__(self,limits,history):
        self.stride,self.lo,self.hi = limits[:,PITCH]
        self.history = list(history)

    def begin(self):
        broad = np.tile(base.prior()[:,None],(1,3))
        self.priors = np.stack([broad]+[.9*h+.1*broad for h in self.history])
        self.likelihood = np.ones_like(broad)

    def start(self,ready):
        self.last = None
        self.refs = np.tile(ready[PITCH],(len(GRID),1))

    def act(self,q,desired,u):
        z = base.encoder(q[PITCH])
        if self.last is not None:
            err = (z-self.last-np.clip(self.refs-self.last,-.045,.045))/.006
            self.likelihood /= 1.+err**2
            self.likelihood /= self.likelihood.max(axis=0)
        self.last = z
        prob = posterior(self.priors,self.likelihood)
        gain = prob.T@GRID
        center = np.sum(prob*self.refs,axis=0)
        sent = u.copy()
        sent[PITCH] = np.clip(((desired[PITCH]-center)/self.stride+u[PITCH])/gain,-.8,.8)
        self.refs = np.clip(self.refs+self.stride*np.clip(GRID[:,None]*sent[PITCH],-.8,.8),self.lo,self.hi)
        return sent,gain,center

    def store(self):
        self.history.append(self.likelihood/self.likelihood.sum(axis=0))


class Learning:
    def __init__(self,role,train,history):
        self.role = role
        self.skill = game.job.Rally('online',train)
        self.limits = self.skill.player.bank.limits[:,:5]
        self.reader = Reader(self.limits,history if role in ('carry','fixed') else [])

    def begin(self,sign):
        self.skill.begin(sign)
        if self.role in ('table','carry') and hasattr(self.reader,'likelihood'):
            self.reader.store()
        self.reader.begin()

    def point(self,ready):
        self.skill.point()
        self.desired = ready.copy()
        self.reader.start(ready)

    def step(self,receipt,x,q):
        u = self.skill.step(receipt,x,q,self.desired)
        sent,gain,center = self.reader.act(q,self.desired,u)
        stride,lo,hi = self.limits
        self.desired = np.clip(self.desired+stride*u,lo,hi)
        return sent,gain,center


class Harness(game.Harness):
    def __init__(self,role,train,history):
        self.policy = Learning(role,train,history)
        self.player = self.policy.skill.player
        self.i = -1
        self.traces = []

    def step(self,receipt,x,q,ref):
        if self.start:
            self.policy.point(ref[:5].copy())
            self.start = False
        u,estimate,center = self.policy.step(receipt,x,q)
        assert np.max(abs(u))<=.8
        self.traces[-1][-1].append([u.tolist(),estimate.tolist(),center.tolist(),self.policy.skill.recovering])
        return np.clip(u*source.strength(ORDER[self.i]),-.8,.8)


@contextmanager
def context():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(source.__file__),Path(source.job.__file__),source.ROOT/'results.json'}
    history = lessons(files)
    write = game.base._write
    def save(path,data):
        for f in files:
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,data)
    def harness(role,train):
        return Harness(role,train,history)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,Harness=harness,N=N),
          patch.object(game.base,'_write',save),game.context()):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.game.run if slot<4 else game.replay.run)(slot%4)

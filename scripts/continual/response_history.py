"""CL634. Learn a distribution of recurring drive responses from active movement."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import drive_rally as old
from .drive_rally import motor,digest,game,replay

ROOT = Path('artifacts/cl634_response_history')
ROLES = ('history','forget','scramble','flat')
ARCHIVE = old.ROOT/'results.json'


class History(old.Observer):
    def __init__(self,limits,role):
        super().__init__(limits)
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.counts = np.zeros(len(motor.GRID))
        self.openings = []

    def prior(self):
        if self.role=='flat':
            return np.ones_like(self.counts)/len(self.counts)
        history = np.roll(self.counts,5) if self.role=='scramble' else self.counts
        return (history+24.*motor.prior())/(history.sum()+24.)

    def start(self,ready):
        self.initial = self.prior()
        self.weight = self.initial.copy()
        self.openings.append(dict(counts=self.counts.tolist(),prior=self.initial.tolist()))
        self.moving = False
        super().start(ready)

    def action(self,q,desired,intended):
        self.initial = self.prior()
        sent,gain,center = super().action(q,desired,intended)
        # Recover posterior before the parent replenishes its hypotheses.
        moving = bool(np.any(abs(sent)>1.e-6))
        if self.moving:
            post = (self.weight-.02*self.initial)/.98 if moving else self.weight
            self.counts += np.maximum(0.,post)
        self.moving = moving
        return sent,gain,center


class Policy(old.Policy):
    def __init__(self,role,train):
        super().__init__(role,train)
        self.obs = History(self.skill.player.bank.limits,role)

    def begin(self,sign):
        if self.role=='forget':
            self.obs.counts.fill(0.)
        super().begin(sign)


@contextmanager
def context():
    write = old.base._write
    original = old.Harness
    instances = []
    def harness(role,train):
        obj = original(role,train)
        instances.append(obj)
        return obj
    def save(path,d):
        if 'games' in d:
            agent, = instances
            d['openings'] = agent.policy.obs.openings
        for f in (Path(__file__),ROOT/'PROTOCOL.md',ARCHIVE):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(old,Policy=Policy,Harness=harness,ROOT=ROOT,ROLES=ROLES),patch.object(
            old.base,'_write',save),old.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.run)(slot%4)

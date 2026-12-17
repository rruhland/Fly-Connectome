"""CL405. Learn signed movement differences under a late public observation."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import motion_attention as motor,motion_attention_fit as fit
from .live_consensus import game,replay,policy,digest,_read,_write

ROOT = Path('artifacts/cl405_experience_attention')
ROLES = ('signed','fixed','blind','reverse')


class Episodes:
    def __init__(self,role):
        self.memory = self
        self.n = 0
        self.role = role
        self.keys,self.values = [],[]

    def write(self,key,difference,won):
        if self.role=='fixed':
            return
        direction = (1 if won else -1)
        if self.role=='blind':
            direction = 1
        if self.role=='reverse':
            direction *= -1
        self.keys.append(key)
        self.values.append(direction*np.clip(difference,-.24,.24))
        self.n += 1

    def read(self,key):
        if not self.n:
            return np.zeros((46,5))
        cost = np.sum(((np.stack(self.keys)-key)/motor.SCALE)**2,axis=1)
        idx = np.argsort(cost,kind='stable')[:8]
        w = np.exp(-.5*cost[idx])
        w /= 1.+w.sum()
        u = motor.align(np.stack([self.values[i] for i in idx]),np.array([self.keys[i][2] for i in idx]),key[2])
        return np.einsum('i,ijk->jk',w,u)


class Player:
    def __init__(self,role,train):
        base = game.game.motor.Motor(False)
        self.bank = SimpleNamespace(limits=base.limits,observer=base.observer)
        self.memory = Episodes(role)
        self.theta = np.zeros(2)
        self.keys,self.values = [a[::16] for a in train[1:]]
        self.pending = None

    def direct(self,k):
        return motor.recall(self.keys,self.values,k,'small')

    def cue(self,h,sign):
        assert self.pending is None
        self.f = self.bank.observer.predict(*game.game.motor.cam.features(h['x']))
        self.key = np.r_[self.f,sign]
        self.clock = 60.*self.f[2]
        self.track = []
        self.commands = np.clip(self.direct(self.key)+self.memory.read(self.key),-.8,.8)
        self.pending = {}

    def command(self,x,q,ref):
        j = len(self.track)
        self.track.append(x)
        if not self.pending:
            sample = game.game.motor.cam.measurement(self.track)
            if sample is not None:
                assert sample[0]==j
                key = np.r_[sample[1],self.key[-1]]
                self.pending.update(key=key,difference=self.commands-self.direct(key))
        return self.commands[j] if j<46 else np.zeros(5)

    def resolve(self,won):
        if self.pending:
            self.memory.write(**self.pending,won=won)
        self.pending = None


class Rally(game.source.Rally):
    def __init__(self,role,train):
        self.player = Player(role,train)

    def begin(self,sign):
        # A new complete streak follows a terminal arm fault.
        self.player.resolve(False)
        super().begin(sign)

    def point(self):
        # Additional serves within a streak follow an opponent fault.
        self.player.resolve(True)
        super().point()

    def step(self,receipt,x,q,ref):
        if receipt:
            self.player.resolve(True)
        return super().step(receipt,x,q,ref)


@contextmanager
def context():
    files = {Path(m.__file__) for m in (motor,fit,game,game.source)}|{Path(__file__)}
    train = fit.load(files)
    assert not set(train[0][:,0])&{row['id'] for row in game.deck_for(files)['assessment']}
    def build(arm,role):
        return Rally(role,train)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)

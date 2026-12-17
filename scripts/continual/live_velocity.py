"""CL407. Stream altered public camera packets while issuing physical commands."""
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import live_velocity_deck as allocation,velocity_stream as model,intent_transfer as earlier
from .live_velocity_deck import ROOT,fit,digest,_read,_write
from .intent_transfer import game,replay

ROLES = ('carry','reset','last','fixed')
SCHEDULE = (.90,1.10,1.,.90)


class Player:
    def __init__(self,role,train):
        base = game.game.motor.Motor(False)
        self.bank = SimpleNamespace(limits=base.limits,observer=base.observer)
        self.memory = SimpleNamespace(memory=SimpleNamespace(n=0))
        self.keys,self.values = [v[::16] for v in train[1:]]
        self.role = role
        self.p = model.START
        self.theta = np.zeros(2)

    def cue(self,h,sign):
        self.first = np.array(h['x'])
        self.sign = sign
        self.issued = np.zeros(5)
        self.i = 0
        self.clock = 60.*model.cam.flight(h['x'])[0][2]
        if self.role!='carry':
            self.p = model.START
        self.theta = np.array([float(self.p@model.GRID),0.])
        self.gains = []

    def command(self,x,q,ref):
        i = self.i
        self.i += 1
        if i>=46:
            return np.zeros(5)
        if i==0 or (i<=10 and self.role!='fixed'):
            packet = None if x is None else np.array(x)
            if i:
                z = model.measure(self.prev,packet)
                if self.role=='last':
                    self.p = model.START
                self.p = model.step(self.p,z)
                self.memory.memory.n += int(z is not None)
            self.prev = packet
            gain = float(np.exp(self.p@model.GRID)) if self.role!='fixed' else 1.
            self.gains.append(gain)
            first = self.first.copy()
            first[3:] *= gain
            f = self.bank.observer.predict(*model.cam.features(first))
            self.u = model.motor.recall(self.keys,self.values,np.r_[f,self.sign],'small')
        cmd = self.u[i]
        if self.role!='fixed':
            cmd = np.clip(cmd+.25*(self.u[:i].sum(axis=0)-self.issued),-.8,.8)
        self.issued += cmd
        return cmd


class Rally(game.source.Rally):
    def __init__(self,role,train):
        self.player = Player(role,train)

    def step(self,*args):
        count = len(self.requests)
        u = super().step(*args)
        if len(self.requests)>count:
            self.requests[-1]['correction'] = self.player.gains
        return u


class InputChannel:
    """Evaluator boundary. Apply the perturbation before exposing each packet."""
    def __init__(self,role,train):
        self.actor = Rally(role,train)
        self.player = self.actor.player
        self.index = -1

    def begin(self,sign):
        self.index += 1
        self.actor.begin(sign)
        self.requests = self.actor.requests

    def point(self):
        self.actor.point()

    def step(self,receipt,x,q,ref):
        if x is not None:
            v = np.array(x)
            v[3:] *= SCHEDULE[self.index//4]
            x = v.tolist()
        return self.actor.step(receipt,x,q,ref)


@contextmanager
def context():
    files = {Path(m.__file__) for m in (allocation,model,model.motor,model.cam,fit,earlier,replay,game,game.source)}
    files.add(Path(__file__))
    train = fit.load(files)
    def build(arm,role):
        return InputChannel(role,train)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save,check=earlier.check),
          patch.object(earlier,'Rally',build),
          patch.object(game.allocation,'ALLOCATION',allocation.ALLOCATION)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)

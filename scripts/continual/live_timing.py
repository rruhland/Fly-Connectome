"""CL409. Use movement timing and velocity estimation jointly in full rallies."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import numpy as np
from . import live_velocity as visual,response_timing_trials as practice
from .live_velocity import game,earlier,replay,allocation,fit,digest,_read,_write
from .response_timing_trials import agent,CUT,timing

ROOT = Path('artifacts/cl409_live_timing')
ROLES = ('carry','current','simple','visual')
SETTINGS = ((.8,0,1.),(.8,2,1.10),(1.,0,1.),(.8,2,.90))


class Player(visual.Player):
    def __init__(self,role,train,coef):
        super().__init__('reset',train)
        self.mode = role
        self.coef = coef
        self.old = None

    def cue(self,h,sign):
        super().cue(h,sign)
        self.obs,self.sent = [],[]
        self.note = {}
        self.lead = 0.

    def command(self,x,q,ref):
        i = self.i
        before = self.issued.copy()
        cmd = super().command(x,q,ref)
        if i<CUT:
            self.obs.append(agent.sensor.encoder(q[:5]))
            self.sent.append(cmd.copy())
            return cmd
        if i==CUT:
            self.obs.append(agent.sensor.encoder(q[:5]))
            z,simple = agent.evidence(self.coef,self.bank.limits,np.stack(self.obs),np.stack(self.sent))
            carry = agent.estimate(self.old,z)
            self.lead = dict(carry=carry,current=z,simple=simple,visual=0.)[self.mode]
            self.note.update(lead=self.lead,estimate=z,simple=simple)
            if self.mode=='carry':
                self.old = carry
        if i>=46 or not self.lead:
            return cmd
        t = np.clip(i+self.lead,0.,45.)
        j = int(t)
        a = t-j
        rate = (1.-a)*self.u[j]+a*self.u[min(j+1,45)]
        desired = self.u[:j].sum(axis=0)+a*self.u[j]
        u = np.clip(rate+.25*(desired-before),-.8,.8)
        self.issued = before+u
        return u


class Rally(visual.Rally):
    def __init__(self,role,train,coef):
        self.player = Player(role,train,coef)

    def step(self,*args):
        n = len(self.requests)
        cmd = super().step(*args)
        if len(self.requests)>n:
            self.requests[-1]['body'] = self.player.note
        return cmd


class Channel(visual.InputChannel):
    def __init__(self,role,train,coef):
        self.actor = Rally(role,train,coef)
        self.player = self.actor.player
        self.index = -1
        self.stride,self.lo,self.hi = self.player.bank.limits[:,:5]

    def point(self):
        self.actor.point()
        self.queue = deque(np.zeros((SETTINGS[self.index//4][1],5)))
        self.ref = None
        self.issued = []

    def step(self,receipt,x,q,ref):
        if x is not None:
            x = np.asarray(x)*[1,1,1,*([SETTINGS[self.index//4][2]]*3)]
            x = x.tolist()
        if self.ref is None:
            self.ref = ref[:5].copy()
        cmd = self.actor.step(receipt,x,q,self.ref)
        self.ref = np.clip(self.ref+self.stride*cmd,self.lo,self.hi)
        self.issued.append(cmd.tolist())
        self.queue.append(cmd)
        return self.queue.popleft()


def scale(a,factor):
    return timing.scale(SimpleNamespace(model=a.model,axes=a._arm_ids[1][2]),factor)


@contextmanager
def context():
    from scripts.experimental import tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (visual,practice,agent,agent.sensor,timing,allocation,
          agent.stream,agent.stream.cam,agent.stream.motor,fit,earlier,replay,game,game.source))}
    coef,_ = practice.training(files)
    train = fit.load(files)
    def build(arm,role):
        return Channel(role,train,coef)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    point,verify = game.game.point,w.replay
    def play(a,res,env,roi,actor,*args):
        gain = SETTINGS[actor.index//4][0]
        with scale(a,gain):
            p = point(a,res,env,roi,actor,*args)
        return dict(p,gain=gain,issued=actor.issued)
    def repeat(a,p,opening):
        with scale(a,p['gain']):
            return verify(a,p,opening)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save,check=earlier.check),
          patch.object(earlier,'Rally',build),patch.object(game.game,'point',play),
          patch.object(w,'replay',repeat),patch.object(game.allocation,'ALLOCATION',allocation.ALLOCATION)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)

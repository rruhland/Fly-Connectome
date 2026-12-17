"""CL413. Active learning under a shared assisted goal supplier."""
from contextlib import contextmanager
from pathlib import Path
from copy import deepcopy
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import achieved_motion as skill,fast_consensus as fast,offer_capture as practice
from .live_velocity import game,earlier,replay,allocation,digest,_read,_write

ROOT = Path('artifacts/cl413_achieved_motion')
ROLES = ('online','frozen','cold','fixed')


def train(files):
    start = process_time()
    model = skill.Policy(game.game.motor.Motor(False).limits[0])
    count = 0
    ids = set()
    for slot in range(4):
        for _,p,requests in practice.points(slot,files):
            ids.add(p['card']['id'])
            for t in requests:
                model.reset()
                count += 1
                for j in range(t,min(t+46,len(p['obs']))):
                    _,x,q,ref = p['obs'][j]
                    model.observe(q,ref,True)
                    model.record(p['actions'][j])
    assert count==70
    model.reset()
    return model,ids,process_time()-start


class Player(fast.Player):
    def __init__(self,arm,role,warm):
        super().__init__(arm,'frozen')
        self.role = role
        self.model = skill.Policy(warm.stride) if role=='cold' else deepcopy(warm)
        self.fixed = fast.policy.servo.Servo('fixed',self.bank.limits)

    def cue(self,h,sign):
        super().cue(h,sign)
        self.model.reset()
        self.goal = np.median(self.aim,axis=0)
        self.speed = np.median(self.rate,axis=0)
        self.i = 0

    def command(self,x,q,reference):
        h = self.clock-self.i
        self.i += 1
        if h<=-2. or self.i>46:
            return np.zeros(5)
        if self.role=='fixed':
            return self.fixed.step(q[:5],reference[:5],self.goal,self.speed,h)[0]
        self.model.observe(q,reference,self.role!='frozen')
        self.memory.memory.n = self.model.n
        self.pending = True
        return self.model.read(self.goal,self.speed,h)


class Rally(game.source.Rally):
    def __init__(self,arm,role,warm):
        self.player = Player(arm,role,warm)

    def step(self,receipt,x,q,ref):
        p = self.player
        p.pending = False
        u = super().step(receipt,x,q,ref)
        if p.pending:
            p.model.record(u)
        return u


@contextmanager
def context():
    files = {Path(m.__file__) for m in (allocation,practice,skill,fast,fast.live,fast.ensemble,
             fast.ensemble.job,fast.ensemble.forecast,earlier,replay,game,game.source)}
    files.add(Path(__file__))
    warm,ids,cost = train(files)
    assert ids.isdisjoint(map(int,_read(allocation.ALLOCATION)['deck']['fingerprints']))
    def build(arm,role):
        return Rally(arm,role,warm)
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,dict(d,practice=warm.n,training_cpu=cost))
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=build,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES,_write=save,check=earlier.check),
          patch.object(earlier,'Rally',build),
          patch.object(game.allocation,'ALLOCATION',allocation.ALLOCATION)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)

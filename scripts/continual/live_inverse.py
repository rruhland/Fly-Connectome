"""CL368. Transfer a fitted direct joint correction to the reactive game."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import inverse_transfer as fit,live_credit as prior
from .live_credit import game,replay,_read,_write,digest

ROOT = Path('artifacts/cl368_live_inverse')
BANK = ROOT/'demonstrations.json.gz'
ROLES = ('base','mean','imitate','online')
policy = game.game.policy


def demonstrations():
    files = {Path(__file__),ROOT/'PROTOCOL.md',game.allocation.ALLOCATION}
    deck = _read(game.allocation.ALLOCATION)['deck']
    avoid = {r['id'] for r in deck['assessment']}|set(deck['continuation_ids'])
    launches = set()
    rows = []
    for i in range(4):
        path = fit.ROOT/f'case-{i}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        for row in d['rows']:
            launches.add(row['id'])
            if row['label'] is not None:
                rows.append([row['feature'],row['label'][:10]])
    assert not launches&avoid and len(launches)==32 and len(rows)==62
    return dict(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


def readout(rows):
    X,Y = map(np.stack,zip(*rows))
    center = X.mean(0)
    scale = np.maximum(X.std(0),.005)
    normalized = (X-center)/scale
    mean = Y.mean(0)
    gram = np.exp(-.5*((normalized[:,None]-normalized[None])**2).mean(2))
    gram += normalized@normalized.T/X.shape[1]
    coef = np.linalg.solve(gram+.22*np.eye(len(X)),Y-mean)
    def predict(x):
        a = (x-center)/scale
        kernel = np.exp(-.5*((a-normalized)**2).mean(1))+normalized@a/X.shape[1]
        return mean+kernel@coef
    return mean,predict


def key(f,q,v,t,initial,limits,sign):
    x,vin = fit.old.forecast.at_clock(f,t)
    stride,lo,hi = limits[:,:5]
    ref = np.array(initial[:5])
    servo = policy.servo.Servo('fixed',limits)
    residual = []
    for i in range(round(t)):
        cmd = servo.step(None,ref,q,v,t-i)[0]
        ref = np.clip(ref+stride*cmd,lo,hi)
        if i+1 in (round(t)-7,round(t)-2):
            residual.extend(ref-q-(i+3-t)*v)
    assert len(residual)==10
    return np.r_[x,vin,q,v,t,(q-initial[:5])/t,residual,sign]


def adjust(nominal,u,current,limits,clock,t,z):
    stride,lo,hi = limits[:,:5]
    knots = [-14,-7,-2,3]
    a = np.interp(t+1-clock,knots,[0,1,0,0])
    b = np.interp(t+1-clock,knots,[0,0,1,0])
    target = nominal+stride*u
    cmd = np.clip((target+.075*(a*z[:5]+b*z[5:])-current[:5])/stride,-.8,.8)
    return np.clip(target,lo,hi),cmd


class Player(game.game.live.Player):
    def __init__(self,arm,role):
        super().__init__(arm)
        self.role = role
        self.mean,self.predict = readout(_read(BANK)['rows'])
        self.memory = prior.scalar.Robust() if role=='online' else policy.Stream('reset')

    def cue(self,h,sign):
        super().cue(h,sign)
        self.nominal = h['ref'][:5].copy()
        self.z = self.mean
        if self.role!='mean':
            x = key(self.f+self.d@self.theta,self.aim,self.rate,self.clock,self.nominal,self.bank.limits,sign)
            self.z = self.predict(x)

    def command(self,x,q,reference):
        t = len(self.track)
        u = super().command(x,q,self.nominal)
        if t>=46:
            return np.zeros(5)
        self.nominal,cmd = adjust(self.nominal,u,reference,self.bank.limits,self.clock,t,self.z)
        return cmd


def player(arm,role):
    assert role in ROLES
    agent = game.source.Rally(arm,False)
    if role!='base':
        agent.player = Player(arm,role)
    return agent


@contextmanager
def context():
    def save(path,d):
        for f in (Path(__file__),Path(game.__file__),BANK,Path(prior.scalar.__file__),
                  Path(fit.__file__),Path(fit.old.forecast.__file__),Path(prior.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=player,_write=save),
          patch.multiple(replay.witness,ROOT=ROOT,ROLES=ROLES)):
        yield


if __name__=='__main__':
    if sys.argv[1]=='bank':
        _write(BANK,demonstrations())
    else:
        slot = int(sys.argv[1])
        with context():
            (game.run if slot<4 else replay.witness.run)(slot%4)

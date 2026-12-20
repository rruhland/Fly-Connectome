"""CL646. Project the same body memory onto partially specified effects."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import early_pair as panel, follow_motion as table, follow_games as active
from .early_pair import prior,learned,worker,digest,start,scatter,fit,trial,condition

ROOT = Path('artifacts/cl646_shared_moments')
ROLES = ('carry','frozen','cold','rotated')
H = table.bridge.H


def prior_map(files):
    engine = table.job.engine
    files.update((Path(__file__),Path(table.__file__),Path(active.__file__),Path(engine.motor.__file__),
                  engine.motor.BANK,Path(panel.__file__),Path(prior.__file__),Path(prior.prior.__file__),
                  Path(learned.__file__),Path(fit.__file__),panel.SCREEN,learned.source.split.DATA))
    limits = engine.motor.Motor(False).limits[:,:5]
    return table.Learned(files,limits)


def projection(h):
    # (q_goal - r_now) / h = (r_goal - r_now) / h + (q_goal - r_goal) / h
    p = np.eye(8)[[0,2,4,5,6,7]]
    p[0,1] = 1./h
    return p


class Joint:
    def __init__(self,bank,role):
        self.role = role
        self.stride = bank.stride.copy()
        _,g,b = bank.prior
        if role=='cold':
            g = np.tile(np.diag([2.,8.,8.,8.,16.,16.,32.,32.])/560.,(H,1,1))
            b = g[:,:,0]
        self.gram,self.rhs = g.copy(),b.copy()
        self.previous = None
        self.last = self.older = np.zeros(5)
        self.recent = []
        self.n = 0

    def observe(self,q,ref,learn):
        assert learn==(self.role!='frozen')
        q,ref = np.array(q[:5]),np.array(ref[:5])
        v = np.zeros(5) if self.previous is None else (q-self.previous)/self.stride
        self.previous = q
        self.state = np.stack((ref,(q-ref)/self.stride,v,self.last,self.older))
        n = len(self.recent)
        if learn and n:
            rows = np.stack(self.recent[::-1])
            delta = (ref-rows[:,0])/(np.arange(1,n+1)[:,None]*self.stride)
            end = np.broadcast_to(self.state[1:4],(n,3,5))
            x = np.concatenate((delta[:,None],end,rows[:,1:5]),axis=1)
            y = rows[:,5]
            if self.role=='rotated':
                y = np.roll(y,1,axis=1)
            self.gram[:n] += x@x.transpose(0,2,1)
            self.rhs[:n] += (x@y[...,None])[...,0]
            self.n += n*5

    def record(self,u):
        self.recent.append(np.vstack((self.state,u[:5])))
        del self.recent[:-H]
        self.last,self.older = u[:5].copy(),self.last

    def coefficient(self,h):
        p = projection(h)
        return np.linalg.solve(p@self.gram[h-1]@p.T,p@self.rhs[h-1])

    def command(self,goal,velocity,remaining):
        t = float(np.clip(remaining,2.,H))
        h = int(t)
        c = self.coefficient(h)
        if t>h:
            c += (t-h)*(self.coefficient(h+1)-c)
        aim = goal+(t-remaining)*velocity
        x = np.vstack(((aim-self.state[0])/(self.stride*t),velocity/self.stride,self.state[1:]))
        return c@x

    def full(self):
        return active.solve(self.gram,self.rhs)


def read(p):
    pool = p.cue@p.axis
    tangent = p.cue-np.outer(pool,p.axis)
    velocity = np.outer(p.axial,p.effect[0])@(pool/60)
    turn = ((p.cross@tangent.T)@p.effect[1])/p.scale
    return p.model.command(p.rest+turn,velocity,p.deadline-p.tick)


def build(bank,view,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = learned.build(view,'frozen',make,*args)
    p = step.__self__.player
    np.testing.assert_allclose(p.stride,bank.stride,rtol=0.,atol=2.e-17)
    p.model = Joint(bank,role)
    p.learn = role!='frozen'
    p.read = lambda q:read(p)
    prior.prior.install(p,'first',None)
    return step


def run(i):
    files = {ROOT/'PROTOCOL.md'}
    bank = prior_map(files)
    screen = worker._read(panel.SCREEN)
    assert screen['passed'] and all(digest(k)==v for k,v in screen['pins'].items())
    rigs = tuple(fit.adjusted(r,screen['delta']) for r in panel.RIGS)
    launch = scatter.run
    def left(slot,folder,roles,transform,extra):
        return launch(slot%4,folder,roles,transform,extra)
    with patch.object(start,'Range',trial.camera),patch.object(scatter,'run',left):
        start.run(ROOT,i,rigs,condition,ROLES,lambda *args:build(bank,*args),tuple(files))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

"""Prioritize rebound changes crossing near an attained arm patch before verification."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from scipy.spatial import cKDTree
from . import tt2141_rebound_audit as A, tt2142_rebound_support as D
from .tt4_transfer_trial import _read,_write

ROOT = Path('artifacts/tt2170_supported_rise')
R = A.R
P,S,F = R.P,R.S,R.F
PROFILE = 'tt2170-supported-v1'


@lru_cache(maxsize=1)
def patches():
    reg = S.cells.stock.atlas()
    centers = [reg.inner.center+.026*reg.inner.normal]
    times = [reg.inner.clock]
    for data in [reg.sectors[k] for k in ('left','right','forward_low')]+list(S.cells.atlas().all.values()):
        centers.append(data[1])
        times.append(data[3])
    return cKDTree(np.column_stack([np.vstack(centers),np.concatenate(times)])/np.array([.055,.070,.05,.245]))


def coarse(pos,vel,spin,goal,rise):
    x,v,w = (a.copy() for a in (pos,vel,spin))
    dt = .016
    n = len(x)
    net,hit = np.zeros((2,n),bool)
    scores = np.full(n,np.inf)
    upward = np.zeros(n)
    tree = patches()
    for j in range(62):
        a = -P.DRAG*np.linalg.norm(v,axis=1,keepdims=True)*v+P.LIFT*np.cross(w,v)
        a[:,2] -= 9.81
        y = x+dt*(v+.5*dt*a)
        v += dt*a
        net |= (x[:,1]>=0)&(y[:,1]<0)&(y[:,2]>P.NET_TOP)
        new = (x[:,2]>=P.TABLE_TOP)&(y[:,2]<P.TABLE_TOP)&(y[:,1]<-.1)&(y[:,1]>-1.35)&~hit
        hit |= new
        if np.any(new):
            y[new,2] = 2*P.TABLE_TOP-y[new,2]
            slip = v[new,:2]-P.BALL_RADIUS*w[new][:,[1,0]]*[1.,-1.]
            impulse = np.minimum(.24,-.335*v[new,2]/np.maximum(.01,np.linalg.norm(slip,axis=1)))
            v[new,:2] -= impulse[:,None]*slip
            v[new,2] *= -.88
            upward[new] = v[new,2]
        t = (j+1)*dt
        ix = net&hit&(y[:,1]<-.96)&(y[:,1]>-1.79)&(y[:,2]>.84)&(y[:,2]<1.46)
        if .4<t<.99 and np.any(ix):
            feat = np.column_stack([y[ix],np.full(ix.sum(),t)])/[.055,.07,.05,.245]
            dist = tree.query(feat)[0]
            pace = -v[ix,1]
            late = np.maximum(t-.91,0.)
            fast = np.maximum(0.,v[ix,2]-1.55)+np.maximum(0.,-2.1-v[ix,2])
            penalty = np.maximum(0.,2.23-pace)+np.maximum(0.,pace-4.75)+fast+9*late
            penalty += np.maximum(0.,abs(v[ix,0])-1.4)
            cost = (1.35*dist+3.5*penalty+2.6*abs(y[ix,0]-goal[0])+.85*abs(y[ix,2]-goal[2])
                    +.23*abs(pace-goal[3])+8*abs(upward[ix]-rise))
            scores[ix] = np.minimum(scores[ix],cost)
        x = y
        w *= 1.-.18*dt
    return scores


@contextmanager
def enabled(a):
    with patch.multiple(R,PROFILE=PROFILE,coarse=coarse),R.enabled(a) as p:
        yield p


def check_game(g):
    with patch.object(R,'PROFILE',PROFILE):
        R.check_game(g)


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def design():
    d = ROOT/'online'
    d.mkdir(parents=True)
    src = R.ROOT/'online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),src,A.ROOT/'summary.json',
        Path(A.__file__),D.ROOT/'summary.json',Path(D.__file__),S.cells.ROUTES,S.cells.ATLAS]))
    _write(d/'protocol.json',dict(p,source=str(src),
        method='Same TT2140 physical proposals and 64 verification cap. Score '
        'estimated post-bounce paths for space-time proximity to TT256, TT261 '
        'and TT273 attained patches, flight and velocity bounds, as well as '
        'requested rise and placement. Use all original timed certificates, '
        'arena, fallback, draws and streak rules. Same historical panel.'))


def play(slot):
    with study():
        F.play('online',slot)


def witness():
    with study():
        F.witness('online')


def report():
    with patch.object(A,'R',sys.modules[__name__]):
        s = A.report()
    _write(ROOT/'summary.json',s)
    print(s['summary']['stats'],s['summary']['rate'],s['total'],s['opportunities'],s['passed'])
    print(s['bounce'],s['by_type'],s['large'])


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

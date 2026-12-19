"""CL615. Phase feedback at the first visible rise after a fall."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rebound_authority as rebound, conditioned_reach as conditioned
from .rebound_authority import cuts,worker,engine,digest

ROOT = Path('artifacts/cl615_swing_sync')
DELAYS = (0,-2,-1,1,2)


def shift(u,j,delay):
    if not delay:
        return u.copy()
    v = u[j:]
    t = np.arange(len(v)+1)
    x = np.clip(t-np.sign(delay)*np.minimum(.5*t,abs(delay)),0.,len(v))
    total = np.vstack([np.zeros((1,u.shape[1])),v.cumsum(axis=0)])
    k = x.astype(int)
    p = total[k]+(x-k)[:,None]*v[np.minimum(k,len(v)-1)]
    return np.vstack((u[:j],np.clip(np.diff(p,axis=0),-.8,.8)))


def signal(train,p,t,r):
    u = cuts.command(train,p,t,r)
    z = rebound.reversal(x[1] for x in p['obs'][t:t+len(u)])
    return u,z


def batch(u,z):
    if z is None:
        return np.repeat(u[None],len(DELAYS),axis=0)
    return np.stack([shift(u,z[0],d) for d in DELAYS])


def run(slot):
    files = {Path(__file__),Path(cuts.__file__),Path(rebound.__file__),Path(rebound.cam.__file__)}
    train = worker.training(files)
    stream = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(stream)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return batch(*signal(train,p,t,r))
    def save(path,d):
        assert next(stream,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

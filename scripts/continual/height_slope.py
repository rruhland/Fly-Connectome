"""CL571. Isolate height dependence in a neighborhood of public trajectories."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import rebound_authority as earlier
from .rebound_authority import cam,motor,worker,digest,cuts,engine

ROOT = Path('artifacts/cl571_height_slope')
ROLES = ('rolling','slope','reverse','early','full','late')


def response(train,key):
    keys,values = train
    dx = (keys-key)/motor.SCALE
    cost = np.sum(dx*dx,axis=1)
    idx = np.argsort(cost,kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    basis = np.column_stack((np.ones(len(idx)),dx[idx]))
    gram = basis.T@(w[:,None]*basis)+np.diag([0.]+[.08]*dx.shape[1])
    effect = w*(basis@np.linalg.solve(gram,np.eye(len(gram))[2]))/motor.SCALE[1]
    aligned = motor.align(values[idx],keys[idx,2],key[2])
    return np.einsum('i,ijk->jk',effect,aligned)


def apply(u,d,j,clock):
    out = u.copy()
    if j>=min(len(u),clock):
        return out
    # Spread the missing displacement over half the remaining movement.
    n = min(len(u)-j,max(1,int(np.ceil((clock-j)/2))))
    out[j:] += d[j:]
    out[j:j+n] += d[:j].sum(0)/n
    return np.clip(out,-.8,.8)


def heights(seq):
    found = earlier.reversal(seq)
    if found is None:
        return None
    t,f = found
    if t+1>=len(seq) or seq[t+1] is None:
        return None
    x = seq[t+1]
    if x[4]>=-.85 or x[1]<=cam.PLANE:
        return None
    return t,f[1],cam.flight(x,True)[0][1]


def propose(train,p,t,r):
    u = cuts.command(train,p,t,r)
    sample = heights([v[1] for v in p['obs'][t:t+len(u)]])
    if sample is None:
        return np.stack([u]*len(ROLES)),None
    j,a,b = sample
    key = np.r_[r['choice']['f'],r['choice']['key']]
    rev = r['revision']
    if rev['length']<=4:
        key[:6] += np.array(rev['delta'])*rev['weight']*rev['gain']
    slope = response(train,key)
    d = slope*(b-key[1])
    other = key.copy()
    other[1] = b
    full = motor.recall(*train,other,'small')-u
    def change(offset,k):
        return apply(u,offset,k,r['clock'])
    return np.stack((u,change(d,j+1),change(-d,j+1),change(slope*(a-key[1]),j),
                     change(full,j+1),change(d,j+7))),dict(trigger=j,planned=float(key[1]),early=float(a),late=float(b))


def run(slot):
    files = {Path(m.__file__) for m in (motor,cam,earlier,cuts.revise,worker)}
    files.add(Path(__file__))
    train = worker.training(files)
    data = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return propose(train,p,t,r)[0]
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

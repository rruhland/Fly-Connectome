"""CL501. Recover displacement lost to rate clipping after signed retrieval."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import late_axis as worker, motion_attention as motor

ROOT = Path('artifacts/cl501_rate_overflow')
ROLES = ('original','spread','nearest','reverse')


def raw(keys,values,q):
    # Preserve CL404 arithmetic exactly up to the final clip.
    dx = (keys-q)/motor.SCALE
    cost = np.sum(dx*dx,axis=1)
    idx = np.argsort(cost,kind='stable')[:32]
    d = dx[idx]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    basis = np.column_stack([np.ones(len(idx)),d])
    gram = basis.T@(w[:,None]*basis)+np.diag([0.]+[.08]*d.shape[1])
    w *= basis@np.linalg.solve(gram,np.eye(len(gram))[0])
    w /= w.sum()
    return np.einsum('i,ijk->jk',w,motor.align(values[idx],keys[idx,2],q[2]))


def overflow(u,at):
    excess = (u-np.clip(u,-.8,.8))[:at]
    debt = excess.sum(0)
    return excess,debt,bool(abs(debt[0])>.2 or abs(debt[3])>1.)


def redistribute(u,at):
    base = np.clip(u,-.8,.8)
    extra,debt,_ = overflow(u,at)
    stop = at-4
    if not 0<stop<=len(u)-4:
        raise ValueError('Invalid time of arrival')
    spread,near = base.copy(),base.copy()
    capacity = .8-np.sign(debt)*base[:stop]
    portion = np.minimum(1.,np.abs(debt)/np.maximum(1.e-12,capacity.sum(0)))
    spread[:stop] += np.sign(debt)*portion*capacity
    for t,j in zip(*np.nonzero(extra)):
        left = extra[t,j]
        for i in np.argsort(abs(np.arange(stop)-t),kind='stable'):
            change = np.clip(near[i,j]+left,-.8,.8)-near[i,j]
            near[i,j] += change
            left -= change
            if abs(left)<1.e-12:
                break
    return np.clip(np.stack([base,spread,near,2*base-spread]),-.8,.8)


def options(train,original,p,t,r):
    q = np.r_[r['choice']['f'],r['choice']['key']]
    u = raw(*train,q)
    np.testing.assert_array_equal(np.clip(u,-.8,.8),original)
    at = round(r['clock'])
    long = t>=4 and all(x is not None and x[4]<-.85 for _,x,*_ in p['obs'][t-4:t+1])
    if long and overflow(u,at)[2]:
        return redistribute(u,at)
    return np.repeat(original[None],len(ROLES),axis=0)


def run(slot):
    write = worker._write
    train = worker.training(set())
    def generate(u,player,p,t,r):
        return options(train,u,p,t,r)
    def save(path,data):
        f = Path(__file__)
        data['pins'][str(f.resolve().relative_to(Path.cwd()))] = worker.digest(f)
        write(path,data)
    with patch.object(worker,'_write',save):
        worker.run(slot,ROOT,generate)


if __name__=='__main__':
    run(int(sys.argv[1]))

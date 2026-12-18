"""CL515. Learn coordinated movement variations and intervene after visible reversal."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rolling_cuts as cuts, local_effects as engine, motion_attention as motor, arrival_clock as cam
from .rolling_cuts import worker,digest

ROOT = Path('artifacts/cl515_rebound_authority')
DELAY = 6
SCALES = (.5,-.5,1.,-1.)
COUNT = 2+4*len(SCALES)


def reversal(seq):
    falling = False
    n = 0
    for j,x in enumerate(seq):
        if x is None:
            n = 0
            continue
        if x[1]<=cam.PLANE or x[4]>=-.85:
            return None
        falling |= x[5]<-.2
        n = n+1 if falling and x[5]>.2 else 0
        if n==2 and j>=4:
            f = cam.flight(x,True)[0]
            f[2] += j/60
            return j,f
    return None


def modes(train,q):
    keys,values = train
    ids = np.argsort(np.square((keys-q)/motor.SCALE).sum(1),kind='stable')[:32]
    aligned = motor.align(values[ids],keys[ids,2],q[2])
    dif = aligned-aligned.mean(0)
    y = np.cumsum(dif,axis=1).reshape(len(ids),-1)
    s,v = np.linalg.eigh(y@y.T)
    # Principal directions of cumulative commands, expressed back as rates.
    axes = np.einsum('im,ijk->mjk',v[:,-4:][:,::-1],dif)/np.sqrt(len(ids)-1)
    return axes


def variants(train,q,u,f):
    fresh = motor.recall(*train,np.r_[f,q[6]],'small')-u
    axes = modes(train,q)
    # Orient each axis toward the newly proposed change in trajectory.
    dots = (np.cumsum(axes,axis=1)*np.cumsum(fresh,axis=0)).sum((1,2))
    axes[dots<0] *= -1
    return np.stack([fresh,-fresh,*(x*a for a in axes for x in SCALES)])


def apply(u,d,j,clock):
    out = np.broadcast_to(u,(len(d),*u.shape)).copy()
    if j>=min(len(u),clock):
        return out
    n = min(4,max(1,round(clock-j)),len(u)-j)
    out[:,j:] += d[:,j:]
    out[:,j:j+n] += d[:,:j].sum(1)[:,None,:]/n
    return np.clip(out,-.8,.8)


def propose(train,p,t,r):
    u = cuts.command(train,p,t,r)
    found = reversal(x[1] for x in p['obs'][t:t+len(u)])
    if found is None:
        return u[None],None
    j,f = found
    key = np.r_[r['choice']['f'],r['choice']['key']]
    d = variants(train,key,u,f)
    action = np.vstack([u[None],*(apply(u,d,j+k,r['clock']) for k in (0,DELAY))])
    return action,found


def run(slot):
    files = {Path(__file__),Path(motor.__file__),Path(cam.__file__)}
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

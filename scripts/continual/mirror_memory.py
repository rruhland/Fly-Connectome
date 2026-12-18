"""CL536. Reflect public movement experience and account for reference saturation."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import motion_attention as motor, rolling_cuts as cuts, local_effects as engine
from .rolling_cuts import worker,revise,digest

ROOT = Path('artifacts/cl536_mirror_memory')
FLIP = np.array([-1.,1.,1.,-1.,1.,1.,-1.])
JOINT = np.array([-1.,1.,1.,1.,-1.])
FAMILIES = ('old','reflected','both','effective','both_effective')
DIRECTIONS = (-1,0,1)


def mirror(train):
    k,u = train
    return k*FLIP,u*JOINT


def pair(a,b):
    return tuple(np.concatenate(z) for z in zip(a,b))


def effective(train,ref,limits):
    keys,u = train
    stride,lo,hi = limits[:,:5]
    q = np.broadcast_to(ref,(len(keys),5)).copy()
    result = np.empty_like(u)
    for t in range(u.shape[1]):
        r = np.clip(q+stride*u[:,t],lo,hi)
        result[:,t] = (r-q)/stride
        q = r
    return keys,result


def memories(train,ref,limits):
    other = mirror(train)
    both = pair(train,other)
    return train,other,both,effective(train,ref,limits),effective(both,ref,limits)


def action(train,f,direction,correction=None):
    key = np.r_[f,direction]
    u = motor.recall(*train,key,'small')
    if correction is not None:
        delta,gain = correction
        u = revise.revise(train,key,u,delta,gain)
    return u


def propose(train,limits,p,t,r):
    u = cuts.command(train,p,t,r)
    ref = np.array(p['obs'][t][3][:5])
    banks = memories(train,ref,limits)
    f = r['choice']['f']
    info = r['revision']
    correction = None
    if info['length']<=4:
        d,w = revise.change(p['obs'][t][1],p['obs'][t+revise.K][1])
        correction = (d,w*info['gain'])
    cmds = np.stack([u]+[action(bank,f,s,correction) for bank in banks for s in DIRECTIONS])
    np.testing.assert_array_equal(cmds[2+r['choice']['key']],u)
    return cmds


def run(slot):
    files = {Path(k.__file__) for k in (motor,cuts,revise,sys.modules[__name__])}
    train = worker.training(files)
    data = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return propose(train,player.limits,p,t,r)
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))

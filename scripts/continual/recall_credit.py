"""CL614. Does suppressing a movement memory help on later inputs?"""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rolling_cuts as cuts, local_effects as engine, motion_attention as motor
from .rolling_cuts import worker, digest, revise

ROOT = Path('artifacts/cl614_recall_credit')


def candidates(train,query):
    keys,values = train
    near = np.argsort(np.square((keys-query)/motor.SCALE).sum(1),kind='stable')[:32]
    ref = motor.recall(keys,values,query,'small')
    horizon = max(1,min(len(ref),round(query[2]*60)))
    impact = []
    for i in near:
        reduced = tuple(np.delete(a,i,axis=0) for a in train)
        change = motor.recall(*reduced,query,'small')-ref
        impact.append(np.linalg.norm(np.cumsum(change[:horizon],axis=0)))
    order = np.argsort(-np.asarray(impact),kind='stable')[:8]
    return near[order],np.array(impact)[order]


def issue(train,query,revision,omit):
    subset = tuple(np.delete(a,omit,axis=0) for a in train)
    u = motor.recall(*subset,query,'small')
    if revision['length']<=4:
        u = revise.revise(subset,query,u,revision['delta'],revision['gain']*revision['weight'])
    return u


def proposals(train,p,t,r):
    q = np.r_[r['choice']['f'],r['choice']['key']]
    base = cuts.command(train,p,t,r)
    ids,strength = candidates(train,q)
    return ids,strength,np.stack([base]+[issue(train,q,r['revision'],i) for i in ids])


def run(slot):
    files = {Path(__file__),Path(cuts.__file__),Path(revise.__file__)}
    train = worker.training(files)
    stream = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(stream)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return proposals(train,p,t,r)[2]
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

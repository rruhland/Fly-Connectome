"""Use actual host receipt freshness to mediate a learned rate correction."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import ctypes as ct
import json
import sys
from time import process_time

import numpy as np

from . import soft_stop131_train as study, soft_stop131_screen as earlier
from .soft_stop131_train import (MIDDLE as PROFILE,ROOT as BEFORE,STEPS,replace,fast,
             draw,delivery,bank,motor)

ROOT=Path("artifacts/cl2135_keep_motion")
PLAN=ROOT/"PROTOCOL.md"
FIT=ROOT/"fit.npz"
SEED=2135000
EPOCHS=280


def inputs(files):
    (carried,original,_),_,_=earlier.read("middle",files)
    files.update({PLAN,Path(__file__),Path(earlier.__file__)})
    carried[48:56]=0.
    return carried,original


@lru_cache(maxsize=1)
def native():
    text=replace(study.body(PROFILE),"Drive brain{};","Drive brain{}; int arrived=-1;")
    text=replace(text,"T before=brain.shift;","""if(fresh)arrived=j;
            if(arrived<0)throw std::logic_error("unknown exposure");
            T before=brain.shift;""")
    text=replace(text,"q,dq,j/30.-eye.stamp);","q,dq,(j-arrived)/30.);")
    fn=study.rig.blade.compile_source(text).face96_trials
    v=study.rig.blade.ARRAY
    fn.argtypes=[v,v,ct.c_int,v,v,v,v,ct.c_int,ct.c_int,ct.c_int,v,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    return fn


def run(d,w,mode="carry",trace=False):
    if np.any(np.atleast_2d(w)[:,48:56]!=0.):
        raise ValueError("fresh movement changed")
    with patch.object(study,"native",lambda _:native()):
        return study.run(d,w,PROFILE,mode,trace)


def sample(seed,n=8,offers=4,test=False,interruption=False):
    d=draw(seed,n,offers,test)
    random=np.random.default_rng([seed,135])
    rate=1. if interruption else 0. if test else .28
    start=random.integers(12,33,size=(n,offers))
    length=random.integers(2,5,size=(n,offers)) if not interruption else 4
    m=random.random((n,offers))<rate
    u=np.arange(STEPS)-start[...,None]
    gap=(u>=0)&(u<np.broadcast_to(length,m.shape)[...,None])&m[...,None]
    d.lens[...,0][gap]=0.
    return d


def objective(x):
    v=x[...,1]
    old=v[-1]
    credit=.5*x[...,4]+.20*x[...,3]+.22*x[...,2]+2.*np.minimum(4.,v)+.8*v
    lost=3.*np.maximum(0.,np.minimum(old,4.)-np.minimum(v,4.))
    charge=.028*x[...,20]+.006*x[...,21]+.032*x[...,22]+.029*x[...,19]
    motion=.000012*x[...,15]+.028*x[...,18]
    return (credit-lost-charge-motion).mean(axis=(1,2))


def fit():
    t=process_time()
    files=set()
    start,old=inputs(files)
    legacy=study.run(sample(SEED-1),old,PROFILE,"carry",True)
    direct=run(sample(SEED-1),old,"carry",True)
    for a,b in zip(direct,legacy,strict=True):
        np.testing.assert_array_equal(a,b)
    history=[]
    es=bank.es.Population(start[56:].copy(),np.random.default_rng(SEED-2),.75,16)
    for i in range(EPOCHS):
        d=sample(SEED+i)
        weights=np.vstack([es.proposals(),es.mean,start[56:],old[56:]])
        w=np.tile(old,(len(weights),1))
        w[:,56:]=weights
        y=run(d,w)
        price=objective(y)
        es.update(price[:-3])
        history.append([*price[-3:],es.scale,*(float(x[...,20].mean()) for x in y[-3:]),
            *(int(np.sum(x[...,1]>=k)) for k in (1,2,3,4) for x in y[-3:])])
        if (i+1)%40==0:
            print(i+1,np.round(np.mean(history[-40:],axis=0),2),round(process_time()-t,2),flush=True)
    with FIT.open("xb") as f:
        np.savez_compressed(f,history=history,new=np.r_[old[:56],es.mean],
                   start=start,old=old,pins=json.dumps(delivery.pins(files)),cpu=process_time()-t)


def load(files):
    expected=inputs(files)
    with np.load(FIT,allow_pickle=False) as f:
        p=json.loads(str(f["pins"]))
        assert delivery.pins(map(Path,p))==p
        files.update({FIT,*map(Path,p)})
        models=f["new"],f["old"],f["start"]
        for a,b in zip(expected,models[:0:-1],strict=True):
            np.testing.assert_array_equal(a,b)
        assert len(f["history"])==EPOCHS
        return models,float(f["cpu"])


if __name__=="__main__":
    fit()

"""Paired counterfactuals before, during and after an unannounced switch."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json

import numpy as np

from . import recall125 as motor,lift_bank123_lessons as lab
from .lift_bank123_lessons import source,delivery,train

ROOT=Path("artifacts/cl2125_recall")
PLAN=ROOT/"PROTOCOL.md"
DATA=ROOT/"study.npz"
SEED=2125000
BATCHES=16
N=16
L=4
NAMES=("stable","material","arm","drop","all")
PLAYERS=("recall","carry","reset","boundary")


def generate(seed):
    """Same first and last offers. Separate, paired middle counterfactuals."""
    a=lab.crossed(seed,N,L*3)
    b=lab.crossed(seed+257,N,L*3)
    group=np.random.default_rng([seed,25])
    ix=np.empty(N,int)
    for k in (0,1):
        ix[a.config[:,0]==k]=group.permutation(np.flatnonzero(b.config[:,0]!=k))
    assert np.all(a.config[:,0]!=b.config[ix,0])
    grip=np.array([0,2,3,4])
    tools=group.permutation(np.tile(np.arange(4),N//4))
    a.config[:,2]=grip[tools]
    b.config[ix,2]=grip[(tools+group.integers(1,len(grip),N))%len(grip)]
    assert np.all(a.config[:,2]!=b.config[ix,2])
    draw=type(a)
    def slice_a(start):
        return draw(a.p[:,start:start+L].copy(),a.k.copy(),a.config.copy(),
                    a.lens[:,start:start+L].copy())
    first,last=slice_a(0),slice_a(2*L)
    def interval(which):
        mid=slice_a(L)
        if which in ("material","all"):
            mid.p[:,:,109]=b.p[:,L:2*L,109]
            mid.p[:,:,141:144]=b.p[:,L:2*L,141:144]
        if which in ("arm","all"):
            mid.k[:]=b.k[ix]
            mid.config[:]=b.config[ix]
        if which in ("drop","all"):
            mid.p[:,:,115:121]=b.p[:,L:2*L,115:121]
            mid.p[:,:,138]=b.p[:,L:2*L,138]
            mid.lens[:]=b.lens[:,L:2*L]
        return mid
    return first,[interval(label) for label in NAMES],last


def observed(d,w):
    native=source.fast.run
    issue=[]
    def call(*a,**kw):
        x,u,saved=native(*a,**kw)
        z=u[...,23:]
        assert np.array_equal(z,z.astype(np.int8)) and abs(z).max()<=8
        issue.append(z.astype(np.int8))
        return x,u,saved
    with patch.object(source.fast,"run",call):
        x,c,l,e=lab.samples(d,w)
    u,=issue
    return x,c,l,e,u


def history(forest,data):
    out=np.empty((len(PLAYERS),N,3,L,19))
    choices=np.zeros((len(PLAYERS),N,3,L),np.int8)
    steps=np.zeros((len(PLAYERS),N,3,L,50,3),np.int8)
    for i in range(N):
        for r,name in enumerate(PLAYERS):
            state=motor.Context(name)
            for s,(x,c,z,e,u) in enumerate(data):
                if name=="boundary":
                    state=motor.Context(name)
                for j,cue in enumerate(c[i]):
                    selected=state.select(cue,forest)
                    choices[r,i,s,j]=selected
                    steps[r,i,s,j]=u[selected,i,j]
                    out[r,i,s,j]=[*x[selected,i,j],*e[selected,i,j],len(state.past)]
                    state.add(cue,z[selected][i][j])
    assert np.array_equal(steps[0,:,0,0],steps[1,:,0,0])
    assert np.array_equal(steps[2,:,0,0],steps[1,:,0,0])
    assert np.array_equal(steps[1,:,0],steps[3,:,0])
    assert np.array_equal(steps[2,:,:,0],steps[3,:,:,0])
    return out,choices,steps


def run():
    files={Path(__file__),Path(motor.__file__),PLAN}
    t=process_time()
    forest,_=lab.load(files)
    w,_=train.load(files)
    batches=[]
    for k in range(BATCHES):
        a,b,c=generate(SEED+k)
        x,z=observed(a,w),observed(c,w)
        combined=[history(forest,(x,observed(y,w),z)) for y in b]
        bundle=[np.stack(col) for col in zip(*combined)]
        for arr in bundle:
            assert all(np.array_equal(v[:,:,0],arr[0,:,:,0]) for v in arr)
            assert all(np.array_equal(v[2,:,2],arr[0,2,:,2]) for v in arr)
        batches.append(bundle)
        print(k,round(process_time()-t,2),flush=True)
    x,pick,rates=[np.concatenate(item,axis=2) for item in zip(*batches)]
    with DATA.open("xb") as f:
        np.savez_compressed(f,x=x,pick=pick,rates=rates,pins=json.dumps(delivery.pins(files)),
                            cpu=process_time()-t)


if __name__=="__main__":
    run()

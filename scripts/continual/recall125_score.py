"""Matched installation contrasts and uncertainty across independent batches."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import recall125_chain as app
from .recall125_chain import ROOT,DATA,NAMES,PLAYERS,N,L,BATCHES,delivery

OUT=ROOT/"summary.json"


def describe(a):
    def thresholds(f):
        x=a[...,f]
        return [int((x>=k).sum()) for k in (1,2,3,4,8)]
    return dict(total=int(a[...,1].sum()),run=thresholds(1),strong=thresholds(3),
                small=thresholds(2),n=int(a[...,1].size),active=int((a[...,13]<50).sum()),
                jerk=900*float(np.sqrt(a[...,15].sum()/max(a[...,16].sum(),1.))))


def match(u,v):
    # One unit is one installation with every intervention attached. Resample
    # the entire generation batch to additionally cover balanced assignments.
    z=(u>=np.arange(1,5)[:,None,None,None,None]).astype(int)-(
              v>=np.arange(1,5)[:,None,None,None,None])
    g=np.sum(z,axis=(1,3,4))
    d=g.reshape(4,BATCHES,N).sum(-1)
    bootstrap=np.random.default_rng(2125402).integers(0,BATCHES,(2000,BATCHES))
    ci=np.percentile(d[:,bootstrap].sum(-1),[2.5,97.5],axis=1)
    return [dict(gain=int((v>0).sum()),loss=int((v<0).sum()),net=int(v.sum()),
                 omit=int(v.sum()-max(0,h.max())),positive=int((h>0).sum()),
                 negative=int((h<0).sum()),interval=ci[:,k].tolist()) for k,(v,h) in enumerate(
                 zip(z,g,strict=True))]


def changed(u,v):
    # u and v are [shift,installation,period,offer,tick,joint].
    diff=(u!=v).any(-1)
    onset=diff.argmax(-1)[diff.any(-1)]
    return dict(affected=len(onset),reads=int(diff.sum()),first=float(np.median(onset))
                            if len(onset) else None)


def summarize(x,rates):
    # Keep the changed and restoration period together for the primary contrast.
    assert x.ndim==6 and x.shape[1:3]==(len(PLAYERS),BATCHES*N)
    return dict(scores={name:describe(x[:,i]) for i,name in enumerate(PLAYERS)},
             contrast={name:match(x[:,0,...,1],x[:,i,...,1]) for i,name in enumerate(PLAYERS) if i},
             changed={name:changed(rates[:,0],rates[:,i]) for i,name in enumerate(PLAYERS) if i})


def score():
    start=process_time()
    with np.load(DATA,allow_pickle=False) as npz:
        pins=json.loads(str(npz["pins"]))
        assert delivery.pins(map(Path,pins))==pins
        files=set(map(Path,pins))|{Path(__file__),DATA}
        x,p,r=npz["x"],npz["pick"],npz["rates"]
        cost=float(npz["cpu"])
    assert np.isfinite(x).all() and p.min()>=0 and p.max()<6 and abs(r).max()<=8
    assert x.shape==(len(NAMES),len(PLAYERS),N*BATCHES,3,L,19)
    assert np.array_equal(r[0:1,0,:,0,0],r[0:1,2,:,0,0])
    assert np.array_equal(r[:,2,:,:,0],r[:,3,:,:,0])
    result={}
    for label,mask in (("changes",slice(1,None)),*((name,slice(i,i+1)) for i,name in enumerate(NAMES))):
        data={}
        for key,span in (("combined",slice(1,None)),("B",slice(1,2)),("A2",slice(2,3))):
            for tag,ticks in (("",slice(None)),("_initial",slice(1)),("_later",slice(1,None))):
                if key=="combined" and tag:
                    continue
                idx=mask,slice(None),slice(None),span,ticks
                data[key+tag]=summarize(x[idx],r[idx])
        result[label]=data
        print(label,[[r["run"][:4] for r in data[k]["scores"].values()] for k in ("B","A2")],
              flush=True)
    def passes(name):
        a=result["changes"]["combined"]["contrast"][name]
        stable=result["stable"]["combined"]["contrast"][name]
        return a[0]["net"]>=0 and a[1]["net"]>0 and a[2]["omit"]>0 and stable[2]["net"]>=0
    accepted={k:passes(k) for k in ("carry","reset")}
    print("pass",accepted,flush=True)
    idx=slice(1),slice(None),slice(None),slice(1),slice(None)
    first=summarize(x[idx],r[idx])
    with OUT.open("x") as f:
        json.dump(dict(initial=first,panels=result,checks=accepted,cpu=cost+process_time()-start,
                    pins=delivery.pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    score()

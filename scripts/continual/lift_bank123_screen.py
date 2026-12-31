"""Different actions on a separate pilot, and whether one could hope to do better."""
from pathlib import Path
from time import process_time
import json

import numpy as np
from . import lift_bank123 as train
from .lift_bank123 import ROOT, source, delivery, KINDS

NAMES=("old",*KINDS)
SEED=2123500
BATCH=12
ROOMS=16
OFFERS=6
PILOT=ROOT/"pilot.json"
SCORES=ROOT/"pilot.npz"


def masks(seed,n,config):
    return {k:(np.arange(n)+seed)%4==j for j,k in enumerate(KINDS[1:])}|{
           "coupled":config[:,0]==1,"signed":config[:,0]==0,"all":config[:,0]>=0}


def crossed(seed,n=ROOMS,offers=OFFERS,test=True,stress=True):
    # Cross arm and ball material. In the mixed player's practice their row
    # indices line up. Rotate the actuator model and kernel within each set.
    if n%8:
        raise ValueError("expected complete groups of eight")
    d=train.draw(seed,n,offers,test=test,stress=stress)
    rng=np.random.default_rng([seed,231])
    order=[]
    for b in range(0,n,8):
        parts=[list(rng.permutation(np.arange(k,8,2)+b)) for k in (0,1)]
        parity=rng.integers(0,2,4)
        order.extend(parts[int(t)].pop() for t in np.r_[parity,1-parity])
    tools=d.config[:,2].copy()
    d.k[:]=d.k[order]
    d.config[:]=d.config[order]
    d.config[:,2]=tools
    return d


def compare(x):
    v=x[...,1]
    def counts(y):
        return [int((y>=k).sum()) for k in (1,2,3,4,5,8)]
    def best(field):
        return counts(x[...,field].max(axis=0))
    pickup=np.stack([v>=k for k in (1,2,3,4)])
    # The first criterion for choosing one movement in a room is triples,
    # with ties settled by pairs and openings. Only a diagnostic.
    k=np.argmax(np.sum((pickup[2].astype(int)*100+pickup[1]*10+pickup[0]),axis=2),axis=0)
    rooms=counts(v[k,np.arange(len(k))])
    return dict(by_role={n:source.stats(z) for n,z in zip(NAMES,x,strict=True)},
          previous={n:[source.compare(z,x[0],t) for t in (1,2,3,4)] for n,z in zip(NAMES,x,strict=True)},
          unique_triples=((pickup[2].sum(axis=0)==1)&pickup[2]).sum(axis=(1,2)).tolist(),
          oracle=dict(rooms=rooms,per_offer=best(1),strong=best(3),lower=best(2)))


def run():
    files={Path(__file__)}
    t=process_time()
    w,cost=train.load(files)
    configs=[]
    series=[]
    mask=[]
    for i in range(BATCH):
        d=crossed(SEED+i)
        x=source.fast.run(d,w,"frozen")
        assert x.shape==(len(NAMES),ROOMS,OFFERS,15)
        np.testing.assert_array_equal(x[...,13],np.broadcast_to(x[0,...,13],x[...,13].shape))
        configs.append(d.config)
        series.append(x)
        mask.append(masks(SEED+i,ROOMS,d.config))
    x=np.concatenate(series,axis=1)
    results={key:compare(x[:,np.concatenate([s[key] for s in mask])]) for key in mask[0]}
    with SCORES.open("xb") as f:
        np.savez_compressed(f,config=np.vstack(configs),x=x)
    for key,a in results.items():
        print(key,[z["count"][1:5] for z in a["by_role"].values()],a["oracle"]["per_offer"],
               a["oracle"]["rooms"],flush=True)
    with PILOT.open("x") as f:
        json.dump(dict(roles=NAMES,results=results,pins=delivery.pins(files|{SCORES}),fit=cost,
                      cpu=process_time()-t),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

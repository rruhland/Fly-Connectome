"""Shifted encounters at two different simulated command envelopes."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import power_practice130_train as train
from .power_practice130_train import ROOT,fast,source,HIGH,MIDDLE,OLD,delivery

OUT=ROOT/"screen.json"
TAPE=ROOT/"data.npz"
ROLES=("carry","reset","frozen","reverse","original","original_plus","trained_old","trained_middle")
SEED=2130900
ROOMS=16
BATCH=32
OFFERS=6


def choose(key,w,prior):
    if key in fast.MODES:
        return w,key,HIGH
    if key=="original":
        return prior,"frozen",OLD
    if key=="original_plus":
        return prior,"frozen",HIGH
    if key=="trained_old":
        return w,"carry",OLD
    if key=="trained_middle":
        return w,"carry",MIDDLE
    raise ValueError("unavailable role")


def screen():
    t=process_time()
    files={Path(__file__)}
    w,prior,cpu=train.load(files)
    test=json.loads(train.VERIFY.read_bytes())
    assert test["pins"]==delivery.pins(map(Path,test["pins"]))
    interim=[]
    masks=[]
    for j in range(BATCH):
        d=fast.draw(SEED+j,ROOMS,OFFERS,test=True)
        h=d.p[:,:,117].mean(axis=1)
        masks.append(dict(all=h>0,ordinary=h<.32,higher=h>=.32,desk=d.config[:,2]==2,
              coupled=d.config[:,0]==1,soft=d.p[:,0,109]<.68))
        actions=[]
        for key in ROLES:
            u,mode,pair=choose(key,w,prior)
            x=fast.run(d,u,mode,profile=pair)
            actions.append(x[0])
        interim.append(actions)
    x=np.concatenate(interim,axis=1)
    assert x.shape==(len(ROLES),BATCH*ROOMS,OFFERS,15)
    np.testing.assert_array_equal(x[0,:,0],x[1,:,0])
    np.testing.assert_array_equal(x[...,13],np.broadcast_to(x[0,...,13],x[...,13].shape))
    checks={}
    for key in masks[0]:
        z=x[:,np.concatenate([v[key] for v in masks])]
        results={k:source.stats(a) for k,a in zip(ROLES,z,strict=True)}
        diff={k:[source.compare(z[0],a,t) for t in (1,2,3,4,8)]
              for k,a in zip(ROLES[1:],z[1:],strict=True)}
        checks[key]=dict(roles=results,first={k:source.stats(a[:,:1]) for k,a in zip(
                     ROLES,z,strict=True)},effects=diff,starts=int(np.sum(z[0,...,13]<fast.STEPS)),
                     offers=int(np.prod(z.shape[1:3])))
        print(key,[v["count"][1:] for v in results.values()],flush=True)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,scores=x,**{k:np.concatenate([v[k] for v in masks]) for k in masks[0]})
    with OUT.open("x") as f:
        json.dump(dict(results=checks,pins=delivery.pins(files|{TAPE}),fit=cpu,
                  cpu=process_time()-t,verification=test["cpu"]),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    screen()

"""Resetting a vision clock only on a new usable packet. Separate physical checks."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import keep_motion135 as app
from .keep_motion135 import ROOT,study,earlier,delivery,PROFILE,fast
from .soft_stop131_screen import test

ROLES=("carry","old","transfer","reset","frozen")
SCREEN=ROOT/"screen.json"
SCORES=ROOT/"screen.npz"
SEED=2135400
BATCH=24


def verify(d,w,mode):
    s,u,m=app.run(d,w,mode,True)
    np.testing.assert_array_equal(s,app.run(d,w,mode))
    f=test.motor.raw
    count=0
    with fast.scope(PROFILE):
        for b,candidate in enumerate(w):
            for i,room in enumerate(u[b]):
                player=test.old.motor.Skill(candidate[:48],mode)
                for j,rows in enumerate(room):
                    ticks=np.flatnonzero(rows[:,0])
                    stamps=iter(ticks)
                    arrived=None
                    def read(weights,request,rate,ref,q,dq,age):
                        nonlocal arrived
                        tick=next(stamps)
                        if rows[tick,1]:
                            arrived=tick
                        assert arrived is not None
                        return f(weights,request,rate,ref,q,dq,(tick-arrived)/30.)
                    fast.source.train.observe(rows)
                    with patch.object(test.motor,"raw",read):
                        n=test.actions(rows,m[b,i,j],candidate,mode,player,PROFILE)
                    assert n==len(ticks)
                    count+=n
                    test.grade(d,i,j,rows,s[b,i,j],PROFILE)
    return count


def screen():
    start=process_time()
    files={Path(__file__),Path(test.__file__)}
    models,cpu=app.load(files)
    checks={}
    for mode in ("carry","reset","frozen"):
        checks[mode]=verify(app.sample(SEED-1,8,2,True,True),
                       models if mode=="carry" else [models[0]],mode)
        print(mode,checks[mode],flush=True)
    report={}
    tapes={}
    for stress in (False,True):
        label="interruption" if stress else "random"
        batches=[]
        masks=[]
        for i in range(BATCH):
            d=app.sample(SEED+i,16,6,True,stress)
            a,b,c=app.run(d,models)
            x=app.run(d,models[0],"reset")[0]
            y=app.run(d,models[0],"frozen")[0]
            np.testing.assert_array_equal(a[:,0],x[:,0])
            z=np.stack([a,b,c,x,y])
            np.testing.assert_array_equal(z[...,13],np.broadcast_to(a[...,13],z[...,13].shape))
            if i==0:
                np.testing.assert_array_equal(b,study.run(d,models[1],PROFILE)[0])
            batches.append(z)
            k=d.config
            masks.append(dict(all=k[:,0]>=0,coupled=k[:,0]==1,desk=(k[:,0]==1)&(k[:,2]==2),
                           other=(k[:,0]==0)))
        tape=np.concatenate(batches,axis=1)
        tapes[label]=tape
        report[label]={}
        for key in masks[0]:
            mask=np.concatenate([m[key] for m in masks])
            if key in tapes:
                np.testing.assert_array_equal(mask,tapes[key])
            tapes[key]=mask
            x=tape[:,mask]
            report[label][key]=dict(rows={k:study.summary(r) for k,r in zip(ROLES,x,strict=True)},
                    changes={k:earlier.compare(x[0],r) for k,r in zip(ROLES[1:],x[1:],strict=True)})
            print(label,key,[(s["count"],round(s["travel"][0],2),round(s["mean"],2))
                 for s in report[label][key]["rows"].values()],flush=True)
    with SCORES.open("xb") as f:
        np.savez_compressed(f,**tapes)
    with SCREEN.open("x") as f:
        json.dump(dict(results=report,checks=checks,cpu=cpu+process_time()-start,
                  pins=delivery.pins(files|{SCORES})),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    screen()

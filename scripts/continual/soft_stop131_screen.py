"""Fifteen different reads after a freeze. Only evaluator observes the hold."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import soft_stop131_train as guide, soft_stop131_check as test
from .soft_stop131_train import ROOT,PROFILES,STEPS,delivery,draw,run,summary

ROLES=("carry","old","no_age","reset","frozen")
SEED=2131800
BATCH=24


def read(name,files):
    path=ROOT/f"{name}.npz"
    with np.load(path,allow_pickle=False) as f:
        pins=json.loads(str(f["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        files.update({path,*map(Path,pins)})
        flag=guide.choose(f["pilot"])
        assert flag==json.loads(str(f["decision"]))
        steps=guide.EPOCHS if flag["passed"] else guide.PILOT
        assert len(f["history"])==steps
        fail=f["w"].copy()
        fail[56:]=0.
        return (f["w"],f["original"],fail),float(f["cpu"]),flag


def compare(x,y):
    return {k:dict(gain=int(np.sum((x[...,1]>=k)&(y[...,1]<k))),
             lost=int(np.sum((x[...,1]<k)&(y[...,1]>=k)))) for k in (1,2,3,4,8)}


def screen(name):
    t=process_time()
    profile=PROFILES[name]
    files={Path(__file__)}
    triple,cpu,flag=read(name,files)
    count=test.verify(draw(SEED-1,8,2,True),[triple[0]],profile,"carry")
    batches=[]
    masks=[]
    for i in range(BATCH):
        d=draw(SEED+i,16,6,True)
        a,b,c=run(d,np.stack(triple),profile)
        g=run(d,triple[0],profile,"reset")[0]
        h=run(d,triple[0],profile,"frozen")[0]
        np.testing.assert_array_equal(a[:,0],g[:,0])
        series=np.stack([a,b,c,g,h])
        np.testing.assert_array_equal(series[...,13],np.broadcast_to(a[...,13],series[...,13].shape))
        batches.append(series)
        y=d.config
        masks.append(dict(all=y[:,0]>=0,coupled=y[:,0]==1,desk=(y[:,0]==1)&(y[:,2]==2),
                positive=d.p[:,0,108]>0))
    result=np.concatenate(batches,axis=1)
    groups={}
    for k in masks[0]:
        x=result[:,np.concatenate([m[k] for m in masks])]
        groups[k]=dict(rows={key:summary(r) for key,r in zip(ROLES,x,strict=True)},
            changes={key:compare(x[0],r) for key,r in zip(ROLES[1:],x[1:],strict=True)})
        print(name,k,[(s["count"],round(s["travel"][0],2),round(s["mean"],2))
                        for s in groups[k]["rows"].values()],flush=True)
    path=ROOT/f"{name}-screen.npz"
    with path.open("xb") as f:
        np.savez_compressed(f,data=result,**{k:np.concatenate([m[k] for m in masks]) for k in masks[0]})
    with (ROOT/f"{name}-screen.json").open("x") as f:
        json.dump(dict(groups=groups,verified=count,pilot=flag,cpu=cpu+process_time()-t,
                   pins=delivery.pins(files|{path})),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    for key in sys.argv[1:]:
        screen(key)

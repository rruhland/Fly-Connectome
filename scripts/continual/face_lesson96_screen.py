"""Final training mean. Held-out bodies, timing and blade response. All offers."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import face_lesson96_train as train
from .face_lesson96_train import ROOT,W,fast,delivery


ROLES=(*fast.MODES,"prior")
ROOMS=16
GROUPS=24
OFFERS=6
SEED=2096800
OUT=ROOT/"screen.json"
TAPE=ROOT/"scores.npz"


def load():
    with np.load(train.FIT,allow_pickle=False) as a:
        d=json.loads(str(a["pins"]))
        assert delivery.pins(map(Path,d))==d
        assert a["progress"].shape==(train.EPOCHS,10)
        return a["w"],float(a["cpu"])


def compare(a,b,k=2):
    z=(a[...,1]>=k).astype(int)-(b[...,1]>=k)
    net=int(z.sum())
    return dict(gains=int((z>0).sum()),losses=int((z<0).sum()),net=net,
                omit=net-max(0,int(z.sum(axis=1).max())))


def stats(x):
    def counts(field):
        return [int(x[...,field].sum()),*[int(np.sum(x[...,field]>=n)) for n in (1,2,3,4,8)]]
    return dict(count=counts(1),strong=counts(3),lower=counts(2),cost=float(x[...,5].mean()),
                utility=float(x[...,0].mean()),per_offer=(x[...,1]>=2).sum(axis=0).tolist())


def screen():
    t=process_time()
    w,cost=load()
    configs=[]
    series=[]
    for i in range(GROUPS):
        d=fast.create(SEED+i,ROOMS,OFFERS,1.,True)
        players=[fast.run(d,w,mode)[0] for mode in fast.MODES]
        players.append(fast.run(d,np.zeros(W))[0])
        configs.append(d.config)
        series.append(players)
    x=np.concatenate(series,axis=1)
    mech=np.vstack(configs)
    assert x.shape==(len(ROLES),ROOMS*GROUPS,OFFERS,15)
    assert np.array_equal(x[0,:,0],x[1,:,0])
    masks={"all":np.ones(len(mech),bool),"flex":mech[:,2]>=2,
           "coupled":mech[:,0]==1,"signed":mech[:,0]==0}
    for blade in np.unique(mech[:,2]):
        masks[fast.rig.NAMES[int(blade)+1]]=mech[:,2]==blade
    data={}
    for name,pick in masks.items():
        a=x[:,pick]
        data[name]=dict(rooms=int(pick.sum()),by_role={k:stats(v) for k,v in zip(ROLES,a,strict=True)},
                        effects={k:[compare(a[0],v,h) for h in (1,2,3,4)] for k,v in zip(
                                  ROLES[1:],a[1:],strict=True)})
        print(name,[q["count"] for q in data[name]["by_role"].values()],flush=True)
    checks={}
    for key in ("prior","frozen","reset","reverse"):
        u=data["flex"]["effects"][key]
        v=data["all"]["effects"][key]
        checks[key]=bool(u[0]["net"]>=0 and u[1]["net"]>0 and v[1]["omit"]>0)
    print(checks)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,scores=x,config=mech)
    with OUT.open("x") as f:
        json.dump(dict(results=data,passes=checks,fit=cost,cpu=process_time()-t,
                  pins=delivery.pins(train.sources()|{train.CHECK,train.FIT,TAPE,Path(__file__)})),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    screen()

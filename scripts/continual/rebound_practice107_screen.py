"""Frozen, carried, reset and incorrect use on new arms. No historical drops."""
from time import process_time
from pathlib import Path
import json
import numpy as np
from . import rebound_practice107_train as train, face_lesson96_screen as base
from .rebound_practice107_train import ROOT, W, fast, delivery, EPOCHS
from .face_lesson96_screen import ROOMS, GROUPS, OFFERS, compare, stats

SEED=2107800
ROLES=(*fast.MODES,"prior","early")
OUT=ROOT/"screen.json"
TAPE=ROOT/"scores.npz"


def load():
    with np.load(train.FIT,allow_pickle=False) as d:
        pins=json.loads(str(d["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        assert d["progress"].shape==(EPOCHS,10)
        return d["w"],float(d["cpu"])


def screen():
    t=process_time()
    w,cost=load()
    old=base.load()[0]
    configs=[]
    series=[]
    for i in range(GROUPS):
        d=fast.create(SEED+i,ROOMS,OFFERS,1.,True)
        players=[fast.run(d,w,mode)[0] for mode in fast.MODES]
        players.extend(fast.run(d,np.array([np.zeros(W),old])))
        configs.append(d.config)
        series.append(players)
    x=np.concatenate(series,axis=1)
    mech=np.vstack(configs)
    assert x.shape==(len(ROLES),ROOMS*GROUPS,OFFERS,15)
    assert np.array_equal(x[0,:,0],x[1,:,0])
    np.testing.assert_array_equal(x[...,13],np.broadcast_to(x[0,...,13],x[...,13].shape))
    groups={"all":mech[:,2]>=-1,"flex":mech[:,2]>=2,"slow":mech[:,0]==1}
    for blade in np.unique(mech[:,2]):
        groups[fast.rig.NAMES[int(blade)+1]]=mech[:,2]==blade
    data={}
    for name,pick in groups.items():
        a=x[:,pick]
        summary={k:stats(v) for k,v in zip(ROLES,a,strict=True)}
        effects={k:[compare(a[0],v,h) for h in (1,2,3,4)] for k,v in zip(
                                  ROLES[1:],a[1:],strict=True)}
        passed={k:bool(d[0]["net"]>=0 and d[1]["omit"]>0) for k,d in effects.items()}
        data[name]=dict(rooms=int(pick.sum()),starts=int((a[0,...,13]<50).sum()),
                 by_role=summary,effects=effects,criteria=passed)
        print(name,[q["count"] for q in summary.values()],flush=True)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,scores=x,config=mech)
    sources=train.sources()|{train.CHECK,train.FIT,TAPE,Path(__file__),Path(base.__file__),base.train.FIT}
    with OUT.open("x") as f:
        json.dump(dict(results=data,fit=cost,cpu=process_time()-t,pins=delivery.pins(sources)),f,
                  allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    screen()

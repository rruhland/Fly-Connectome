"""Generalization and causal contribution of the sensory histories."""
from pathlib import Path
import json
from time import process_time
import numpy as np

from . import impact_memory121_train as train
from .impact_memory121_train import W,ROOT,delivery,motor,source,fast
from .rebound_practice107_screen import ROOMS,OFFERS,GROUPS,stats,compare

ROLES=(*fast.MODES,"earlier","prior","no_turn","no_arm")
OUT=ROOT/"screen.json"
TAPE=ROOT/"scores.npz"
SEED=2121850


def load():
    with np.load(train.FIT,allow_pickle=False) as d:
        pins=json.loads(str(d["pins"]))
        assert pins==delivery.pins(map(Path,pins))
        assert d["progress"].shape==(train.EPOCHS,10)
        return d["w"],float(d["cpu"])


def variant(w,key):
    if key in fast.MODES:
        return w,key
    if key in ("prior","earlier"):
        return np.zeros_like(w),"frozen" if key=="prior" else "carry"
    v=np.array(w,copy=True).reshape(3,16)
    v[:,{"no_turn":slice(6,12),"no_arm":slice(12,None)}[key]]=0.
    return v.ravel(),"carry"


def sources():
    return train.sources()|{train.FIT,train.CHECK,Path(__file__),Path(source.base.__file__)}


def run():
    t=process_time()
    w,cost=load()
    configs=[]
    series=[]
    for i in range(GROUPS):
        draw=fast.create(SEED+i,ROOMS,OFFERS,1.,True)
        outputs=[fast.run(draw,*variant(w,k))[0] for k in ROLES]
        for key in ("earlier","prior"):
            old=source.fast.run(draw,fast.prior()[106:],variant(w,key)[1])[0]
            np.testing.assert_array_equal(outputs[ROLES.index(key)][...,1:],old[...,1:])
        configs.append(draw.config)
        series.append(outputs)
    x=np.concatenate(series,axis=1)
    mech=np.vstack(configs)
    assert x.shape==(len(ROLES),ROOMS*GROUPS,OFFERS,15)
    np.testing.assert_array_equal(x[0,:,0],x[1,:,0])
    np.testing.assert_array_equal(x[...,13],np.broadcast_to(x[0,...,13],x[...,13].shape))
    groups={"all":mech[:,2]>=-1,"flex":mech[:,2]>=2,
            "coupled":mech[:,0]==1,"signed":mech[:,0]==0}
    for blade in np.unique(mech[:,2]):
        groups[fast.rig.NAMES[int(blade)+1]]=mech[:,2]==blade
    data={}
    for name,pick in groups.items():
        a=x[:,pick]
        summary={k:stats(v) for k,v in zip(ROLES,a,strict=True)}
        effect={k:[compare(a[0],v,h) for h in (1,2,3,4)]
                for k,v in zip(ROLES[1:],a[1:],strict=True)}
        passed={k:bool(min(d[0]["net"],d[1]["net"])>=0 and d[2]["omit"]>0)
                         for k,d in effect.items()}
        data[name]=dict(rooms=int(pick.sum()),starts=int((a[0,...,13]<50).sum()),
                 by_role=summary,effects=effect,criteria=passed)
        print(name,[q["count"] for q in summary.values()],flush=True)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,scores=x,config=mech)
    with OUT.open("x") as f:
        json.dump(dict(results=data,fit=cost,cpu=process_time()-t,pins=delivery.pins(
                  sources()|{TAPE})),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

"""Offline portfolio opportunities. The room assignments see future scores."""
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import shared_practice139 as train
from .shared_practice139 import ROOT,study,delivery

SEED=2139750
BATCH=24
SUMMARY=ROOT/"summary.json"
TAPE=ROOT/"scores.npz"


def challenge(name,files):
    a,pilot,cpu,checked=train.load(name,files)
    old=train.inputs(files)
    before=[]
    grouped=[]
    profile=train.PROFILES[name]
    for i in range(BATCH):
        d=study.draw(SEED+i,16,6,True)
        w=np.vstack((old,a[1:]))
        y=train.run(d,w,profile)
        np.testing.assert_array_equal(y[...,13],np.broadcast_to(y[0,...,13],y[...,13].shape))
        grouped.append(y)
        before.extend(d.p[:,0,108].tolist())
    scores=np.concatenate(grouped,axis=1)
    summaries={}
    for label,mask in (("all",np.ones(len(before),bool)),("negative",np.array(before)<0),
                       ("positive",np.array(before)>=0)):
        x=scores[:,mask]
        options=train.decide(x)
        del options["extend"]
        summaries[label]=dict(**options,both=train.evaluation(x),
               roles=[study.summary(b) for b in x])
    print(name,{k:[(key,v[key]["room"]) for key in ("initial","practiced","both")]
                    for k,v in summaries.items()},flush=True)
    return scores,before,dict(pilot=pilot,tests=summaries,checked=checked,fit=cpu)


def main():
    files={Path(__file__)}
    t=process_time()
    data={}
    stats={}
    for name in train.PROFILES:
        data[name],slopes,stats[name]=challenge(name,files)
        if "slope" in data:
            np.testing.assert_array_equal(data["slope"],slopes)
        data["slope"]=slopes
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**data)
    with SUMMARY.open("x") as f:
        total=sum(v["fit"] for v in stats.values())+process_time()-t
        json.dump(dict(tests=stats,cpu=total,pins=delivery.pins(files|{TAPE})),
                   f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()

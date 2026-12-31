"""Separate motion after the first cue from a pre-positioned simulated arm."""
from pathlib import Path
import json
from time import process_time

import numpy as np

from . import active_posture89 as job
from .active_posture89 import ROOT,MODES,OUT,LEVELS,FIELDS,delivery


def sensitivity(data):
    # Compare -16 vs +16 or the common 0, on the matched subset with two first contacts.
    mask=np.isfinite(data[:,0,2])&np.isfinite(data[:,-1,2])
    ix=np.array([2,3,4,5,6,7,8,9])
    delta=abs(data[mask,0][:,ix]-data[mask,-1][:,ix])
    return dict(n=int(mask.sum()),median=dict(zip([FIELDS[i] for i in ix],
                np.median(delta,axis=0).tolist(),strict=True)))


def opportunity(data):
    run=data[...,0]
    outcomes=np.stack([run>=n for n in (1,2,3,4)]+[run],axis=-1)
    total=outcomes.sum(axis=0)
    rooms=outcomes.reshape(8,8,len(LEVELS),-1).sum(axis=1)
    return dict(totals=total.astype(int).tolist(),common=total.max(axis=0).astype(int).tolist(),
                neutral=total[len(LEVELS)//2].astype(int).tolist(),
                within=rooms.max(axis=1).sum(axis=0).astype(int).tolist(),
                each=outcomes.max(axis=1).sum(axis=0).astype(int).tolist(),
                **sensitivity(data))


def assess(name,files):
    f=ROOT/(name+".npz")
    with np.load(f) as d:
        data=d["values"]
        cost=float(d["cpu"])
        pins=json.loads(str(d["pins"]))
    assert delivery.pins(map(Path,pins))==pins
    files.add(f)
    files.update(map(Path,pins))
    assert data.shape==(3,64,len(LEVELS),len(FIELDS))
    for k in (1,2):
        np.testing.assert_array_equal(data[0,:,4],data[k,:,4])
    out={label:opportunity(data[m]) for m,label in enumerate(MODES[:2])}
    out["pitch"]=sensitivity(data[2])
    eligible=data[0,:,4,2]
    time=eligible[np.isfinite(eligible)]
    out["read_to_hit_s"]=np.percentile(time,[0,25,50,75,100]).tolist()
    out["supported"]=len(time)
    a=out["active"]["median"]["lateral"]
    b=out["prepared"]["median"]["lateral"]
    out["ratio"]=a/b
    out["passes"]=bool(a>=.5*b)
    print(name,out["supported"],round(out["ratio"],4),
          *(out[k]["within"] for k in MODES[:2]),flush=True)
    return out,cost


def run():
    t=process_time()
    files={Path(__file__)}
    cost=0.
    panels={}
    for name in job.previous.SETS:
        panels[name],v=assess(name,files)
        cost+=v
    checks=all(panels[k]["passes"] for k in ("signed","coupled"))
    with OUT.open("x") as f:
        json.dump(dict(panels=panels,passes=checks,levels=LEVELS.tolist(),fields=FIELDS,
                       cpu=cost+process_time()-t,pins=delivery.pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

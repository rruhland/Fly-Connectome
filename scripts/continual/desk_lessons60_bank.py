"""CL2060. Independent release training, with responsive sensors and later mechanical teachers."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import desk_authority57 as teacher, desk_stress49 as sample
from .desk_stress49 import live, previous, delivery

ROOT=Path("artifacts/cl2060_desk_lessons")
PLAN=ROOT/"PROTOCOL.md"
SPLIT={"training":(2060100,24),"pilot":(2060200,24),"transfer":(2060300,32)}
N=6


def families(k,split):
    seed,n=SPLIT[split]
    assert k in range(n)
    base=np.random.default_rng(seed+k)
    uniform=base.uniform
    flexible=k%4
    changing=(k//4)%2
    p=np.array([uniform(26.,61.),1.,uniform(-6.,6.),uniform(-21.,21.),flexible,
                uniform(.1,.27),uniform(.56,.78),uniform(.18,.52)*changing,
                uniform(.0,.036)*changing])
    # Independent free drops. Placement is never changed in response to a movement.
    position=np.column_stack([uniform(-.016,.016,N),uniform(-.026,.026,N),uniform(.18,.29,N)])
    velocity=np.column_stack([uniform(-.06,.06,N),uniform(-.113,.113,N),np.zeros(N)])
    config=np.tile(p,(N,1))
    config[:,3]+=uniform(-4.,4.,N)
    return sample.fitted.parameters(config,position,velocity),config


def camera(k,j,split,config,mode="proxy"):
    idx=SPLIT[split][0]+k
    optics=sample.dev.cameras
    side=sample.replace(optics.SIDE,age_s=config[0]/1000.,process_s=.00481)
    seed=10*idx+j
    pair=optics.Cameras(seed,mode=mode,side=side)
    if mode=="mjpg":
        return sample.reviewed.IMAGES.Render(pair,seed,"drop")
    return pair


def kernels():
    p=delivery.read(delivery.fit.FIT)["kernels"]
    return np.asarray([p[k] for k in sample.CHOICES])


def sources():
    return {Path(__file__),PLAN,*sample.sources(),Path(sample.fitted.drops.__file__),
                 Path(teacher.__file__),Path(teacher.grade.__file__),delivery.fit.FIT}


def training():
    t=process_time()
    rows=[]
    setup="training"
    arm=kernels()[0]
    params=np.load(previous.MOTOR)["params"]
    for i in range(SPLIT[setup][1]):
        states,config=families(i,setup)
        actor=live.prior.player("curve")
        for j,p in enumerate(states):
            learner=sample.agent(actor,params)
            sense=camera(i,j,setup,config[j])
            row,reading=sample.play(p,arm,sense,learner)
            row.update(i=i,j=j,params=p.tolist(),before=actor.save())
            actor.update(reading)
            row.update(after=actor.save())
            rows.append(row)
        print(i,sum(r["active"] for r in rows),sum(r["combined"] for r in rows),round(process_time()-t,2),flush=True)
    delivery.store(ROOT/"practice.json.gz",dict(rows=rows,pins=delivery.pins(sources()),cpu=process_time()-t))


def lessons():
    t=process_time()
    source=ROOT/"practice.json.gz"
    rows=delivery.read(source)["rows"]
    files=sources()|{source}
    data=teacher.explore(rows,kernels(),2060400)
    delivery.store(ROOT/"teacher.json.gz",dict(data,pins=delivery.pins(files),cpu=process_time()-t))


if __name__=="__main__":
    {"start":training,"teach":lessons}[sys.argv[1]]()

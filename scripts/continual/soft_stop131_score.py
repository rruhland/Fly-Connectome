"""Replay receipt-by-receipt, then stop at every active time separately."""
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import soft_stop131_panel as panel, power_practice130_score as replay
from .soft_stop131_panel import ROOT,app,images,prior,study,delivery,ROLES
from .power_practice130_score import audit,bench

OUT=ROOT/"summary.json"


def redo(key,rows,models,profile,params):
    def validate(u,start,end,_):
        return replay.check(u,start,end,profile)
    with (patch.object(images,"make",lambda k,w,p,_:panel.Skill(k,w,p)),
          patch.object(audit.base.check,"validate",validate),prior.simulated(profile)):
        return audit.redo({key:rows},models,profile,params,range(8))


def effects(held):
    z=held[:,8]
    lo,hi=sorted([z[0],z[-1]])
    return [np.abs(np.diff(z)).sum()*1000.,np.linalg.norm(
           np.diff(held[:,6:9],axis=0),axis=1).sum()*1000.,
           max(lo-z.min(),z.max()-hi)*1000.,np.abs(held[:,2:5]).max()]


def early(p,k,cfg,u,start,end):
    world=bench.lab.arena(p,k,cfg,"desk_pitch")
    world.advance(u[None,:start])
    values=[]
    for i in range(start,end):
        pose=world.step(u[i:i+1])[0]
        before=world.mem.copy()
        tail=world.advance(np.repeat(u[None,i:i+1],15,axis=1),dense=True)
        world.mem[:]=before
        values.append(effects(np.vstack((pose,tail.reshape(-1,26)))))
    return np.stack(values)


def stress(rows,h):
    result=[]
    for r in rows:
        if not r["j"]:
            p,k,_,cfg=app.source.source(r["i"],h)
        if not r["active"]:
            continue
        u=np.array(r["command"],float)
        samples=early(p[r["j"]],k,cfg,u,r["start"],r["end"])
        # Replay the original entire action stream through the stopping point.
        t=r["end"]
        dense=bench.lab.run(p[r["j"]],k,cfg,"desk_pitch",
                     np.vstack([u,np.repeat(u[-1:],15,axis=0)]))
        held=dense[0,t-1:t+15].reshape(-1,26)[21:]
        np.testing.assert_array_equal(effects(held),samples[-1])
        result.append(dict(i=r["i"],j=r["j"],start=r["start"],means=samples.mean(axis=0).tolist(),
                worst=samples.max(axis=0).tolist(),end=samples[-1].tolist(),
                movements=len(samples),worst_at=int(r["start"]+np.argmax(samples[:,0]))))
    def report(field):
        x=np.array([r[field] for r in result])
        return dict(quantiles=np.percentile(x,[50,90,100],axis=0).tolist(),
                    mean=x.mean(axis=0).tolist(),outside34=int(np.sum(x[:,3]>34.)))
    return dict(active=len(result),reads=sum(r["movements"] for r in result),
                mean=report("means"),worst=report("worst"),end=report("end")),result


def score(name):
    time=process_time()
    files={Path(__file__),*(Path(m.__file__) for m in (replay,bench,bench.motion,bench.lab,
                audit,audit.base,audit.base.audit,audit.base.check))}
    models,profile,params=panel.inputs(name,files)
    screen=replay.read_json(ROOT/f"{name}-screen.json",files)
    cpu=screen["cpu"]
    levels={}
    records={}
    for h in app.H:
        raw=audit.base.read(panel.path(name,h),files)
        cpu+=raw["cpu"]
        groups=raw["groups"]
        assert tuple(groups)==ROLES
        danger={}
        held={}
        n=0
        for key,rows in groups.items():
            n+=redo(key,rows,models,profile,params)
            held[key]=replay.movement(rows,h)
            if key in ("carry","old"):
                danger[key],records[f"{h}-{key}"]=stress(rows,h)
        levels[h]={**audit.detail(groups,{},n),"motion":held,"stops":danger}
    detail=ROOT/f"{name}-stops.json.gz"
    delivery.store(detail,records)
    files.add(detail)
    with (ROOT/f"{name}-grades.json").open("x") as f:
        json.dump(dict(levels=levels,screen=screen["groups"]["all"],pins=delivery.pins(files),
                  cpu=cpu+process_time()-time),f,indent=2,allow_nan=False)
        f.write("\n")


def join():
    files={Path(__file__)}
    cost=replay.read_json(study.guide.CHECK,files)["cpu"]
    results={}
    for name in study.PROFILES:
        data=replay.read_json(ROOT/f"{name}-grades.json",files)
        cost+=data.pop("cpu")
        data.pop("pins")
        results[name]=data
    with OUT.open("x") as f:
        json.dump(dict(arms=results,cpu=cost,pins=delivery.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    for key in sys.argv[1:]:
        join() if key=="join" else score(key)

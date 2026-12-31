"""Verify every responsive trace from public inputs and independent physics."""
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch

import numpy as np

from . import grip_cycle115_score as bench, power_practice130_panel as panel
from .power_practice130_panel import ROOT,app,images,audit,screen,delivery,train

OUT=ROOT/"summary.json"


def check(u,start,end,pair):
    if (u.shape!=(60,5) or not np.isfinite(u).all() or np.any(u[:,[0,4]]) or
        not np.array_equal(u,np.rint(u)) or np.max(abs(u))>34):
        raise ValueError("invalid issued movement")
    if end==0:
        if start!=60 or u.any():
            raise ValueError("moved without start")
        return 0
    if (not 0<=start<end<=60 or np.any(u[:start]) or np.any(u[end:]!=u[end-1])):
        raise ValueError("outside active period")
    v=np.diff(u,axis=0,prepend=np.zeros((1,5)))
    a=np.diff(v,axis=0,prepend=np.zeros((1,5)))
    if np.max(abs(v))>pair[0] or np.max(abs(a[:end]))>pair[1]:
        raise ValueError("outside simulation profile")
    return int(np.max(abs(a[end]))) if end<60 else 0


def redo(name,rows,models,original,params,rooms):
    pair=panel.recipe(name,models,original)[2]
    def validate(u,start,end,_limit):
        return check(u,start,end,pair)
    with (patch.object(images,"make",lambda k,w,p,_:panel.Skill(k,w,p)),
          patch.object(audit.base.check,"validate",validate),panel.simulated(pair)):
        return audit.redo({name:rows},models,original,params,rooms)


def movement(rows,h):
    values=[]
    for r in rows:
        u=np.array(r["command"],float)
        if not r["j"]:
            p,k,_,cfg=app.source.source(r["i"],h)
        settings=p[r["j"]],k,cfg,"desk_pitch"
        x=bench.lab.run(*settings,np.vstack((u,np.repeat(u[-1:],15,axis=0))))
        np.testing.assert_array_equal(r["hits"],bench.c.contacts(x[:,:60]))
        end=r["end"]
        if end:
            assert bench.lab.powers(x[:,:end])[0]==r["combined"]
            detail=bench.detail(x,u,end)
            detail["stop_step"]=float(np.abs(np.diff(u,axis=0))[end-2].max())
            values.append(detail)
    keys=("held_travel","held_excess","peak_joint","peak_tilt","stop_step")
    return {key:np.percentile([v[key] for v in values],[50,90,100]).tolist() for key in keys}


def read_json(path,files):
    d=json.loads(path.read_bytes())
    assert d["pins"]==delivery.pins(map(Path,d["pins"]))
    files.update({path,*map(Path,d["pins"])})
    return d


def score():
    start=process_time()
    files={Path(__file__),*(Path(m.__file__) for m in (bench,bench.motion,bench.lab,
           audit,audit.base,audit.base.check,audit.base.audit))}
    models,original,params=panel.materials(files)
    data=read_json(screen.OUT,files)
    read_json(train.VERIFY,files)
    cost=sum(data[k] for k in ("fit","verification","cpu"))
    with np.load(screen.TAPE,allow_pickle=False) as f:
        for k,summary in data["results"].items():
            z=f["scores"][:,f[k]]
            for name,x in zip(screen.ROLES,z,strict=True):
                assert summary["roles"][name]==json.loads(json.dumps(screen.source.stats(x)))
    results={}
    for h,pixels in ((0,False),(160,False),(160,True)):
        raw=audit.base.read(panel.output(h,pixels),files)
        cost+=raw["cpu"]
        groups=raw["groups"]
        assert tuple(groups)==(panel.SELECT if pixels else panel.ROLES)
        n=0
        motion={}
        for name,rows in groups.items():
            rooms=images.ROOMS if pixels else range(8)
            n+=redo(name,rows,models,original,params,rooms)
            motion[name]=movement(rows,h)
        results["pixels" if pixels else str(h)]={**audit.detail(groups,{},n),"motion":motion}
    with OUT.open("x") as f:
        json.dump(dict(screen=data["results"]["all"],panels=results,pins=delivery.pins(files),
             cpu=cost+process_time()-start),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    score()

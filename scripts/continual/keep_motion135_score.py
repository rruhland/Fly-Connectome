"""Check public feedback and compare predicted, delayed and immediate stops."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import keep_motion135_panel as panel,soft_stop131_score as base
from .keep_motion135_panel import ROOT,PROFILE,delivery,images,field,ROLES,prior
from .soft_stop131_score import audit,replay

OUT=ROOT/"projection.json"
SAMPLES=ROOT/"stops.json.gz"


def redo(key,rows,models,params,rooms):
    def validate(u,start,end,_):
        return replay.check(u,start,end,PROFILE)
    with (patch.object(images,"make",lambda k,w,p,_:panel.Skill(k,w)),
          patch.object(audit.base.check,"validate",validate),prior.simulated(PROFILE)):
        return audit.redo({key:rows},models,None,params,rooms)


def arrival(rows,old):
    active=unchanged=changes=first=missing=0
    for x,y in zip(rows,old,strict=True):
        if x["start"]!=y["start"]:
            raise ValueError("early change")
        exposed=list(zip(x["log"],x["command"],y["command"],strict=True))
        k=next((i for i,(_,a,b) in enumerate(exposed) if a!=b),None)
        active+=int(x["active"])
        changes+=int(x["trace"]!=x["retained"])
        if k is None:
            unchanged+=int(x["active"])
            continue
        if x["before"]==y["before"] and x["trace"]==y["trace"]:
            assert k>=x["start"]+2
            assert all(exposed[j][0][-1]=="recent exposure" for j in (k-1,k))
            first+=1
        if k+3>=min(x["end"],y["end"]):
            missing+=1
    return dict(active=active,unchanged=unchanged,lessons=changes,
                 isolated=first,within_three=missing)


def evaluate():
    t=process_time()
    files={Path(__file__),*(Path(m.__file__) for m in (base,replay,base.bench,base.bench.motion,
            base.bench.lab,audit,audit.base,audit.base.audit,audit.base.check))}
    models,params=panel.inputs(files)
    screen=replay.read_json(field.SCREEN,files)
    cpu=screen["cpu"]
    grades={}
    detail={}
    for h in panel.bench.H:
        data=audit.base.read(panel.path(h),files)
        cpu+=data["cpu"]
        groups=data["groups"]
        assert tuple(groups)==ROLES
        held={}
        stress={}
        n=0
        for key,rows in groups.items():
            n+=redo(key,rows,models,params,range(8))
            held[key]=replay.movement(rows,h)
            if key in ("carry","old"):
                stress[key],detail[f"{h}-{key}"]=base.stress(rows,h)
        timing=arrival(groups["carry"],groups["old"])
        grades[h]={**audit.detail(groups,{},n),"motion":held,"timing":timing,"stops":stress}
        print("vertical path",h,round(held["carry"]["held_travel"][0],2),
              round(held["old"]["held_travel"][0],2),timing,flush=True)
    delivery.store(SAMPLES,detail)
    files.add(SAMPLES)
    with OUT.open("x") as f:
        json.dump(dict(grades=grades,pressure=screen["results"],cpu=cpu+process_time()-t,
                   pins=delivery.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    evaluate()

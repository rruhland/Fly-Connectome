"""CL2101. Native evidence for direct readout and reach approximations."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np

from . import rally_pressure01_live as actor,rally_contact94_trial as trial
from .rally_pressure01_live import prior,fit,live,motor
from .rally_pressure01_fit import ROOT,stage,history,checked,save
from . import rally_contact94_score as score

PILOT=ROOT/"direct.json.gz"
STUDY=dict(carry="inertial",ordinary="ordinary",early="early",carry_fixed="inertial")


def prepare(files):
    files.update(Path(m.__file__) for m in (actor,motor,trial,score))
    files.add(Path(__file__))
    checked(prior.TRAINED,files)
    body,maps,lag,data=fit.ingredients(files)
    maps[4]=live.eye.Map()
    for panel in stage.PRACTICE:
        for _,p,*_ in stage.stream(panel,files):
            z=live.eye.label(body,p["x"],p["q"])
            live.observe(body,maps[4],live.read(body,p,4),z)
    with np.load(prior.BANK,allow_pickle=False) as data:
        student=actor.Student(**dict(data))
    return body,maps,lag,student


def evaluate(panels,roles,dest,*,build=actor.Stroke,activated=False,extra=()):
    from . import rival_symmetry_match as match,rival_floor_shadow as geometry
    files={Path(geometry.__file__),*extra}
    body,maps,lag,student=prepare(files)
    rows=[]
    with match.native(files) as court:
        for panel in panels:
            memory=deepcopy(maps)
            for sample in stage.stream(panel,files,cuts=True):
                meta,p,_,tape,_=sample
                def players():
                    return {name:build(body,maps if name.endswith("_fixed") else memory,student,
                                       court.limits,lag,p["f"],mode) for name,mode in roles.items()}
                if activated and not any(not np.array_equal(trial.prefix(a,p,tape),tape)
                                         for a in players().values()):
                    fit.learn(body,memory,p)
                    continue
                r=trial.evaluate(court,match,geometry,sample,players())
                r["before"]={str(k):len(m.keys) for k,m in memory.items()}
                r["written"]=fit.learn(body,memory,p)
                rows.append(r)
                if len(r["results"])>1:
                    print(meta["index"],meta["branch"],"".join(("!" if score.value(r,key)["clearance"]["negative"]
                        else "")+("W" if score.grade(r,key)["win"] else "h" if score.grade(r,key)["hit"]
                        else "-") for key in r["roles"]),round(history.cpu(),2),flush=True)
                elif len(rows)%50==0:
                    print(panel,len(rows),round(history.cpu(),2),flush=True)
        save(dest,files,rows=rows,checks=court.checks,limits=court.limits,
             roles=roles,panels=panels,activated=activated)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    evaluate(stage.DEV,STUDY,PILOT,activated=True)

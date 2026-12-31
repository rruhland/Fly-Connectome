"""Verify the three matched histories before measuring fresh gains."""
from collections import Counter
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np

from . import rival_stride63 as study, rival_fresh_score as prior
from .rival_stride63 import ROOT,DECK,LOCK,ROLES,expansion
from .rival_fresh_score import evidence,scoring,score,shadow,cpu,pins,job

REPORT=ROOT/"summary.json"


def selection(files):
    with (patch.multiple(prior,DECK=DECK,LOCK=LOCK,study=study),
          patch.multiple(expansion,RANGES=ROOT/"ranges.json",PREPARE=LOCK)):
        return prior.selection(files)


def pair(games,reference):
    data=score.compare(games,reference)
    # A direct attribution is allowed only on the matched first changed shot.
    data["after"]=data.pop("optical")
    grouped=Counter()
    for g,row in zip(games,data["rows"],strict=True):
        d=row["change"]
        if not d:
            assert row["delta"]==0
            continue
        offset=sum(len(p["obs"]) for p in g["points"][:d["point"]])
        t=offset+d["t"]
        r=next(r for r in reversed(g["requests"]) if r["tick"]<=t)
        trial=next((a for a in g["trials"] if a.get("cue")==r["tick"]),{})
        b=trial.get("branch","ordinary")
        row.update(since=t-r["tick"],kind=b,fresh=trial.get("revision",False),
                   ordinary=r["revision"]["changed"])
        grouped[b]+=1
    data["groups"]=dict(grouped)
    return data


def change(games):
    """Consecutive opponent replies only, without joining across serves."""
    rows=[]
    for g in games:
        for p in g["points"]:
            hits=p["placements"]["delivered"][1:]
            q=[h["near_bounce"] for h in hits]
            for a,b in zip(q,q[1:]):
                rows.append([abs(a["ball"][0]-b["ball"][0]),abs(a["ball"][1]-b["ball"][1]),
                             abs(a["velocity"][1]-b["velocity"][1]),b["time"]-a["time"]])
    if not rows:
        return dict(n=0)
    a=np.asarray(rows)
    return dict(n=len(a),lateral_20cm=int(sum(a[:,0]>.2)),depth_25cm=int(sum(a[:,1]>.25)),
                speed_1ms=int(sum(a[:,2]>1.)),p50_95_max=np.percentile(a,[50,95,100],axis=0).tolist())


def panel(role,files):
    from . import intercept_games as native
    with study.court(role) as (deck,practice,models,locked),native.context():
        files.update(map(Path,locked))
        games,cost=scoring.collect(role,deck,practice,models,locked,files)
        with job.guard.supported():
            row=scoring.summary(games,role=="frozen")
    assert row["complete"]==24
    clear,_=shadow.checked(ROOT/f"clearance-{role}.json",24,files)
    assert clear["native"]["scores"]==row["scores"]
    revised=[r for g in games for r in g["trials"] if r.get("revision")]
    triggers=[prior.activations(g) for g in games]
    out=dict(data=row,cost=cost,clearance=clear,triggers=triggers,
             changed=sum(r["revision"]["changed"] for g in games for r in g["requests"]),
             revised=len(revised),changes=change(games))
    print(role,row["scores"],row["total"],row["median"],row["above_two"],row["max"],row["zeros"],
          clear["games_affected"],cost["unsupported"],out["revised"],flush=True)
    return games,out


def run():
    t=cpu()
    files=evidence.fileset(study)
    files.update([Path(__file__),Path(prior.__file__),Path(expansion.__file__)])
    selected=selection(files)
    data,series={},{}
    for role in ROLES:
        series[role],data[role]=panel(role,files)
    matched={k:pair(series["carry"],series[k]) for k in ROLES[1:]}
    for key,result in matched.items():
        print(key,{k:v for k,v in result.items() if k!="rows"})
    main=data["carry"]
    checks=prior.grade(main["data"],data["frozen"]["data"],matched["frozen"],
                    main["clearance"]["games_affected"],main["cost"]["unsupported"])
    print(checks)
    total=sum(a["cost"]["play"]+a["cost"]["replay"] for a in data.values())+cpu()-t
    total+=json.loads((ROOT/"public.json").read_bytes())["cpu"]
    with REPORT.open("x") as f:
        json.dump(dict(panels=data,choice=selected,paired=matched,checks=checks,cpu=total,
                       pins=pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

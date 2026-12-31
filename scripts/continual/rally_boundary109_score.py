"""Counter-based shell streams and actual incoming balls. No removal of games."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np

from . import rally_boundary109_audit as review, rally_random100_score as earlier
from .rally_boundary109_audit import ROOT,ROLES,N,study,app,match,job
from .rally_random100_score import exposure,distribution,paired,audit,evidence

OUT=ROOT/"summary.json"


def checked(path,files):
    record=json.loads(path.read_bytes())
    paths=set(map(Path,record["pins"]))
    assert job.pins(paths)==record["pins"]
    files.update(paths|{path})
    return record


def field(games):
    loads=[]
    starts=[]
    actual=[]
    next_shots=[]
    for game in games:
        for j,p in enumerate(game["points"]):
            s=p["shot"]
            speed=np.linalg.norm([s["vel_"+k] for k in "xyz"])
            loads.append(speed)
            if not j:
                starts.append(speed)
            for i,h in enumerate(p["placements"]["delivered"]):
                a=h["near_bounce"]
                v=a["velocity"]
                row=[np.linalg.norm(v),abs(v[1]),abs(a["ball"][0]),-a["ball"][1],
                     np.linalg.norm(a["spin"])]
                (actual if not i else next_shots).append(row)
    def pack(x):
        return dict(n=len(x),quantiles=np.percentile(x,[10,50,90],axis=0).tolist() if x else [])
    return dict(start=pack(starts),feeds=pack(loads),first=pack(actual),rally=pack(next_shots))


def former(files):
    summary=checked(earlier.OUT,files)
    paths=[earlier.ROOT/f"carry-{i}.json.gz" for i in range(24)]
    games=[job.read(p)["game"] for p in paths]
    assert [g["returns"] for g in games]==summary["panels"]["carry"]["data"]["scores"]
    files.update(paths)
    return field(games)


def panel(role,files):
    record=checked(ROOT/f"panel-{role}.json",files)
    native=checked(ROOT/f"{role}.json",files)
    shadow=checked(ROOT/f"clearance-{role}.json",files)
    checked(ROOT/f"cuts-{role}.json",files)
    assert audit.shadow.summary(shadow["rows"])==record["clearance"]
    assert len(native["rows"])==N
    games=[]
    previous=None
    cpu=0.
    unsupported=0
    with study.court(role) as (_,_,_,locked):
        files.update(map(Path,locked))
        for i,row in enumerate(native["rows"]):
            path=ROOT/f"{role}-{i}.json.gz"
            files.add(path)
            item=job.read(path)
            study.metadata(item,i,role,locked)
            if previous is not None:
                assert item["before"]==previous
            previous=item["after"]
            cpu+=item["cpu"]
            unsupported+=len(item["absent"])
            g=item["game"]
            assert row["i"]==i and row["score"]==g["returns"]
            assert item["ready"]==match.native.READY
            games.append(g)
        with job.guard.supported():
            data=audit.scoring.summary(games,role=="frozen")
    recount=match.referee.history(study.source,games)
    assert all(record[k]==v for k,v in recount.items())
    assert data["scores"]==record["clearance"]["native"]["scores"]
    assert data["replies"]==record["reply_fraction"]
    assert data["complete"]==N and record["unsupported"]==unsupported
    detail=exposure(games)
    scores=data["scores"]
    row=dict(data=data,field=field(games),wide=paired.usage(games),exposure=detail,
             first=distribution(scores[:N//2]),second=distribution(scores[N//2:]),
             public=recount,after=previous,physical=record["clearance"]["games_affected"],
             unsupported=unsupported,play=cpu,verification=record["cpu"])
    print(role,data["scores"],row["unsupported"],row["physical"],record["reply_fraction"],flush=True)
    return games,row


def status(rows,delta):
    def valid(x):
        return bool(x["physical"]==0 and x["unsupported"]==0 and
              x["data"]["complete"]==N and x["data"]["replies"]>=.99)
    good={k:valid(v) for k,v in rows.items()}
    x,y=rows["carry"]["data"],rows["frozen"]["data"]
    return dict(verified=good,interim=bool(good["carry"] and x["median"]>5 and
                 x["above_two"]>=36 and x["zeros"]<=2),
             ahead=bool(all(good.values()) and x["median"]>y["median"] and
                 x["above_two"]>=y["above_two"] and x["zeros"]<=y["zeros"] and
                 delta["trim"]>0),measured=False)


def score():
    t=process_time()
    files=evidence.fileset(app)|{Path(__file__),Path(earlier.__file__),Path(paired.__file__),
         Path(audit.__file__),Path(review.__file__),Path(match.referee.__file__)}
    strict=former(files)
    series={}
    rows={}
    for k in ROLES:
        series[k],rows[k]=panel(k,files)
    d=paired.matched(series["carry"],series["frozen"])
    x=np.array([r["delta"] for r in d["rows"]])
    d.update(first24=int(x[:N//2].sum()),last24=int(x[N//2:].sum()))
    # CL2095's early/late split is after 12. Use the two 24-start halves here.
    del d["early"],d["late"]
    checks=status(rows,d)
    cpu=sum(r["play"]+r["verification"] for r in rows.values())+process_time()-t
    print(checks,cpu,flush=True)
    match.write_once(OUT,dict(panels=rows,strict=strict,paired=d,checks=checks,pins=job.pins(files),cpu=cpu))


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    score()

"""CL2071. Distinguish a new motor, updates, and consequences after divergence."""
from collections import Counter
from pathlib import Path
import json
import sys
from unittest.mock import patch

import numpy as np
from . import rival_stride63_score as audit, rival_renew71 as app
from .rival_renew71 import job, ROOT, ROLES, old
from .rival_stride63_score import evidence, cpu, pins

REPORT=ROOT/"summary.json"


def profile(games):
    segments={}
    final=[]
    for i,g in enumerate(games):
        last=g["points"][-1]
        assert last["reason"]=="arm_fault"
        r=list(audit.score.records(g))[-1]
        assert not r["legal"]
        final.append(dict(i=i,n=g["returns"],branch=r["branch"],hit=r["hit"],
                          leg=r["leg"],reason=last["terminal"]["reason"]))
    for a,b in ((0,6),(6,12),(0,12),(12,24),(0,24)):
        subset=final[a:b]
        scores=[r["n"] for r in subset]
        segments[f"{a}-{b}"]=dict(n=b-a,total=sum(scores),median=float(np.median(scores)),
                    above_two=sum(v>2 for v in scores),fail=Counter(r["branch"] for r in subset),
                    short=Counter(r["branch"] for r in subset if r["n"]<=2))
    return dict(segments=segments,losses=final)


def previous(files):
    paths=[old.ROOT/f"carry-{i}.json.gz" for i in range(24)]
    data=json.loads(audit.REPORT.read_bytes())
    assert pins(map(Path,data["pins"]))==data["pins"]
    files.update([*paths,audit.REPORT])
    games=[job.read(p)["game"] for p in paths]
    reference=data["panels"]["carry"]
    assert [g["returns"] for g in games]==reference["data"]["scores"]
    return games,reference


def grade(d,matched):
    a,b,c=[d[k]["data"] for k in (*ROLES,"previous")]
    support=(a["complete"]==24 and a["replies"]>=.99 and not d["carry"]["cost"]["unsupported"]
             and not d["carry"]["clearance"]["games_affected"])
    no_zero=all(u>0 or not v for u,v in zip(a["scores"],c["scores"],strict=True))
    advance=(a["above_two"]>c["above_two"] or a["median"]>c["median"])
    learning=a["median"]>b["median"] and matched["fixed"]["trim"]>0
    return dict(coverage=support,central=advance,no_new_zero=no_zero,
                progression=bool(support and no_zero and advance and matched["previous"]["net"]>0),
                learning=bool(support and learning))


def histories(role):
    counts=[]
    previous=None
    for i in range(24):
        row=job.read(ROOT/f"{role}-{i}.json.gz")
        if previous is not None:
            assert row["before"]==previous
        else:
            assert row["before"]["ordinary_rising"]==app.update.Memory().signature()
        previous=row["after"]
        counts.append([previous["n"],previous["transit"]["updates"],
                       previous["ordinary_rising"]["updates"]])
        if role=="fixed":
            assert previous["ordinary_rising"]==app.update.Memory().signature()
    assert all(u[0]<v[0] and u[1]<=v[1] and u[2]<=v[2] for u,v in zip(counts,counts[1:]))
    return counts


def run():
    t=cpu()
    files=evidence.fileset(app)
    files.update((Path(__file__),Path(audit.__file__),Path(audit.prior.__file__)))
    data,series={},{}
    series["previous"],data["previous"]=previous(files)
    with patch.multiple(audit,study=app,ROOT=ROOT):
        for role in ROLES:
            series[role],data[role]=audit.panel(role,files)
            data[role]["writes"]=histories(role)
    for key,games in series.items():
        data[key]["profile"]=profile(games)
    contrasts={}
    for key in ("fixed","previous"):
        pair=audit.pair(series["carry"],series[key])
        pair["early"]=sum(r["delta"] for r in pair["rows"][:12])
        pair["late"]=pair["net"]-pair["early"]
        print(key,{k:v for k,v in pair.items() if k!="rows"},flush=True)
        contrasts[key]=pair
    checks=grade(data,contrasts)
    total=sum(data[k]["cost"]["play"]+data[k]["cost"]["replay"] for k in ROLES)+cpu()-t
    print(checks,total)
    with REPORT.open("x") as f:
        json.dump(dict(panels=data,paired=contrasts,checks=checks,cpu=total,
                       pins=pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

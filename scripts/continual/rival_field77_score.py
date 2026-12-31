"""CL2077. Rescore three independent online histories after uncached witnesses."""
from collections import Counter
from pathlib import Path
import json
import sys
from unittest.mock import patch

from . import rival_field77 as app, rival_renew71_score as previous
from .rival_field77 import job, ROOT, ROLES
from .rival_renew71_score import audit, evidence, cpu, pins

REPORT=ROOT/"summary.json"


def grade(panels,paired):
    online,fixed,base=[panels[k]["data"] for k in ROLES]
    run=panels["carry"]
    valid=bool(online["complete"]==24 and online["replies"]>=.99 and
               not run["cost"]["unsupported"] and not run["clearance"]["games_affected"])
    previous_gain=(online["above_two"]>base["above_two"] or online["median"]>base["median"])
    return dict(valid=valid,interim=valid and online["median"]>=6 and online["above_two"]>=20
                and online["zeros"]<=1, high=valid and previous_gain and paired["reference"]["net"]>0,
                carries=valid and online["median"]>fixed["median"] and paired["frozen"]["trim"]>0,
                target=valid and online["median"]>=30 and online["zeros"]<=1 and online["max"]>=100)


def histories(role):
    counts=[]
    seen=Counter()
    latest=None
    for i in range(24):
        row=job.read(ROOT/f"{role}-{i}.json.gz")
        assert (row["i"],row["role"],row["deck"])==(i,role,str(app.DECK))
        if latest is None:
            assert row["before"]["ordinary_rising"]==app.update.Memory().signature()
        else:
            assert row["before"]==latest
        latest=row["after"]
        counts.append([latest["n"],latest["transit"]["updates"],latest["ordinary_rising"]["updates"]])
        if role=="frozen":
            assert row["before"]==latest
        seen.update(row["cache"])
    assert all(all(a<=b for a,b in zip(u,v,strict=True)) for u,v in zip(counts,counts[1:]))
    return dict(writes=counts,reuse=dict(seen))


def selection(files):
    with patch.multiple(audit,study=app,ROOT=ROOT,DECK=app.DECK,LOCK=app.LOCK):
        return audit.selection(files)


def run():
    t=cpu()
    files=evidence.fileset(app)
    files.update((Path(__file__),*(Path(m.__file__) for m in
                   (audit,previous,audit.prior,audit.expansion))))
    selected=selection(files)
    panels,series={},{}
    with patch.multiple(audit,study=app,ROOT=ROOT,DECK=app.DECK,LOCK=app.LOCK):
        for role in ROLES:
            games,panel=audit.panel(role,files)
            series[role]=games
            panels[role]=dict(panel,profile=previous.profile(games),**histories(role))
    pairs={}
    for key in ROLES[1:]:
        d=audit.pair(series["carry"],series[key])
        d["early"]=sum(r["delta"] for r in d["rows"][:12])
        d["late"]=d["net"]-d["early"]
        pairs[key]=d
        print(key,{k:v for k,v in d.items() if k!="rows"},flush=True)
    checks=grade(panels,pairs)
    cost=sum(p["cost"]["play"]+p["cost"]["replay"] for p in panels.values())+cpu()-t
    print(checks,cost)
    with REPORT.open("x") as f:
        json.dump(dict(panels=panels,paired=pairs,choice=selected,checks=checks,
                       cpu=cost,pins=pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

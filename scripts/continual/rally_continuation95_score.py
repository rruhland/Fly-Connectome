"""CL2095. Independent native proofs, paired first differences and post-change survival."""
from pathlib import Path
from time import process_time
import json
import sys
from unittest.mock import patch

import numpy as np

from . import rally_continuation95 as app, rival_field77_score as prior
from .rally_continuation95 import ROOT,ROLES,job,parent
from .rival_field77_score import audit,evidence,previous,pins,cpu

REPORT=ROOT/"summary.json"


def archived(role,files):
    d=json.loads(prior.REPORT.read_bytes())
    assert pins(map(Path,d["pins"]))==d["pins"]
    paths=[parent.ROOT/f"{role}-{i}.json.gz" for i in range(24)]
    files.update(paths)
    files.add(prior.REPORT)
    games=[]
    for i,path in enumerate(paths):
        g=job.read(path)
        assert g["i"]==i and g["role"]==role and g["deck"]==str(app.DECK)
        games.append(g["game"])
    record=d["panels"][role]
    assert record["data"]["scores"]==[g["returns"] for g in games]
    return games,record


def usage(games):
    counts={}
    for g in games:
        choices={r.get("cue"):r for r in g["trials"] if r.get("branch")=="wide"}
        legs=list(audit.score.records(g))
        for j,r in enumerate(legs):
            if r["branch"]!="wide":
                continue
            meta=choices.pop(r["tick"])
            key="used" if meta.get("wide_prior") else ("kept" if "wide_prior" in meta else "short")
            count=counts.setdefault(key,dict(n=0,hit=0,legal=0,next=0,next_return=0))
            count["n"]+=1
            count["hit"]+=int(r["hit"])
            count["legal"]+=int(r["legal"])
            if r["legal"] and j+1<len(legs) and legs[j+1]["point"]==r["point"]:
                count["next"]+=1
                count["next_return"]+=int(legs[j+1]["legal"])
        assert not choices
    return counts


def matched(a,b):
    d=audit.pair(a,b)
    deltas=np.array([r["delta"] for r in d["rows"]])
    x,y=[np.array([g["returns"] for g in games]) for games in (a,b)]
    assert np.array_equal(deltas,x-y)
    d.update(early=int(deltas[:12].sum()),late=int(deltas[12:].sum()),
             gained_three=int(((x>2)&(y<=2)).sum()),lost_three=int(((x<=2)&(y>2)).sum()),
             new_zero=int(((x==0)&(y!=0)).sum()),
             gained_ten=int(((x>=10)&(y<10)).sum()),lost_ten=int(((x<10)&(y>=10)).sum()),
             without_best=[float(np.median(np.delete(z,np.argmax(deltas)))) for z in (x,y)])
    print({k:v for k,v in d.items() if k!="rows"},flush=True)
    return d


def grade(data,contrasts):
    a,b,c=[data[k]["data"] for k in ("carry","frozen","previous")]
    valid=bool(a["complete"]==24 and a["replies"]>=.99 and not data["carry"]["cost"]["unsupported"]
               and not data["carry"]["clearance"]["games_affected"])
    advance=bool(a["above_two"]>c["above_two"] or a["median"]>c["median"])
    p=contrasts["previous"]
    better=bool(advance and valid and p["trim"]>0 and not p["new_zero"])
    memory=bool(valid and a["median"]>b["median"] and contrasts["frozen"]["trim"]>0)
    return dict(valid=valid,progress=better,memory=memory,
                matches_target=bool(valid and a["median"]>=30 and a["zeros"]<=1 and a["max"]>=100),
                fresh=False)


def run():
    start=cpu()
    files=evidence.fileset(app)
    files.update(Path(m.__file__) for m in (prior,audit,previous,audit.prior,audit.expansion))
    files.add(Path(__file__))
    data,series={},{}
    for key,mode in (("previous","carry"),("previous_fixed","frozen")):
        series[key],data[key]=archived(mode,files)
    with patch.multiple(audit,study=app,ROOT=ROOT),patch.multiple(prior,app=app,ROOT=ROOT):
        for k in ROLES:
            games,r=audit.panel(k,files)
            data[k]=dict(r,profile=previous.profile(games),**prior.histories(k),wide=usage(games))
            series[k]=games
    contrast={key:matched(series["carry"],series[key]) for key in ("previous","frozen")}
    contrast["acquired_fixed"]=matched(series["frozen"],series["previous_fixed"])
    checks=grade(data,contrast)
    cost=sum(data[k]["cost"]["play"]+data[k]["cost"]["replay"] for k in ROLES)+cpu()-start
    print(checks,cost)
    with REPORT.open("x") as f:
        json.dump(dict(panels=data,paired=contrast,checks=checks,cpu=cost,pins=pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

"""CL2028. Separate native outcomes, full-motion checks, and learning effects."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

from . import rival_fresh as study, rival_fresh_expand as expansion
from . import rival_guarded_score as evidence
from .rival_guarded_score import scoring,score,shadow,cpu,pins,job
from .rival_fresh import ROOT,DECK,LOCK,ROLES

REPORT=ROOT/"summary.json"


def selection(files):
    from scripts.experimental import tt562_rehearsal_course as allocator
    pool,raw=allocator.S.match.measured()
    data=json.loads(DECK.read_bytes())
    roster=data["deck"]
    study.check(roster)
    dates=json.loads(expansion.RANGES.read_bytes())
    assert pins(map(Path,dates["pins"]))==dates["pins"]
    files.update({expansion.RANGES,expansion.PREPARE,DECK,LOCK,*map(Path,dates["pins"])})
    rows=expansion.describe(roster,raw,pool,np.array(dates["limits"]))
    assert rows==dates["measured"]
    by={r["id"]:r for r in rows}
    assessment=[by[r["id"]] for r in roster["assessment"]]
    assert len(assessment)==24 and all(r["assessment"] for r in assessment)
    out=Counter(key for r in assessment for key in r["outside"])
    return dict(eligible=dates["current"],old=dates["old"],starts=assessment,fields=out,
                expanded=sum(bool(r["outside"]) for r in assessment))


def activations(game):
    triggered=[]
    for p in game["points"]:
        seen=study.opening.motor.Onset()
        offset=sum(len(q["obs"]) for q in game["points"][:p["point_index"]])
        first=next((m["tick"]-offset for m in game["requests"]
                    if offset<=m["tick"]<offset+len(p["obs"])),len(p["obs"]))
        armed=next((t for t,obs in enumerate(p["obs"][:first]) if seen.update(obs[1]) is not None),None)
        if armed is not None:
            arrivals=p["placements"]["delivered"]
            triggered.append(dict(point=p["point_index"],onset=armed,cue=first,
                award=bool(arrivals and arrivals[0]["near_landed"])))
    return triggered


def compare(a,b):
    result=score.compare(a,b)
    result["after_cue"]=result.pop("optical")
    for x,y,entry in zip(a,b,result["rows"],strict=True):
        changed=entry["change"]
        if changed:
            assert not changed["early"]
            p=changed["point"]
            offset=sum(len(q["obs"]) for q in x["points"][:p])
            t=changed["t"]+offset
            chosen=next(r for r in reversed(x["requests"]) if r["tick"]<=t)
            entry["first_from_cue"]=t-chosen["tick"]
            entry["inward"]=chosen["revision"]["length"]
            entry["gain"]=chosen["revision"]["gain"]
            # All controls up to the first displacement were equal.
            assert chosen["revision"]["changed"]
            assert entry["first_from_cue"]>=4
    return result


def grade(online,control,matched,overlaps,unsupported):
    return dict(target=bool(online["median"]>=30 and online["zeros"]<=1 and online["max"]>=100
                           and online["complete"]>=24 and online["replies"]>=.99 and
                           not overlaps and not unsupported),
                intermediate=bool(online["median"]>=6 and online["above_two"]>=20 and
                            online["zeros"]<=1 and not overlaps and not unsupported),
                carries=bool(online["median"]>control["median"] and matched["trim"]>0))


def run():
    from . import intercept_games as native
    t=cpu()
    files=evidence.fileset(study)
    files.update([Path(__file__),Path(expansion.__file__)])
    selected=selection(files)
    data,series={},{}
    for role in ROLES:
        with study.court(role) as (deck,practice,models,locked),native.context():
            files.update(map(Path,locked))
            games,cost=scoring.collect(role,deck,practice,models,locked,files)
            with job.guard.supported():
                row=scoring.summary(games,role=="frozen")
        assert row["complete"]==24
        series[role]=games
        clear,_=shadow.checked(ROOT/f"clearance-{role}.json",24,files)
        assert clear["native"]["scores"]==row["scores"]
        triggers=[activations(g) for g in games]
        usages=[(r["revision"]["changed"],r["revision"]["length"]) for g in games for r in g["requests"]]
        data[role]=dict(data=row,cost=cost,clearance=clear,triggers=triggers,
                        changed=sum(bool(x) for x,_ in usages),short=sum(n<=4 for _,n in usages))
        print(role,row["scores"],row["total"],row["median"],row["above_two"],row["max"],row["zeros"],
              clear["games_affected"],cost["unsupported"],len([r for a in triggers for r in a]),flush=True)
    matched=compare(series["carry"],series["frozen"])
    print({k:v for k,v in matched.items() if k!="rows"})
    main=data["carry"]
    checks=grade(main["data"],data["frozen"]["data"],matched,main["clearance"]["games_affected"],
                 main["cost"]["unsupported"])
    print(checks)
    total=sum(a["cost"]["play"]+a["cost"]["replay"] for a in data.values())+cpu()-t
    with REPORT.open("x") as f:
        json.dump(dict(panels=data,choice=selected,paired=matched,checks=checks,cpu=total,pins=pins(files)),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

"""New matches, old and new motor, chronological and frozen. Complete histories only."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rally_random100_native as app, rally_continuation95_score as paired
from . import new_matches98_referee as referee
from .rally_random100_native import ROOT,ROLES,job,study,player
from .rally_continuation95_score import prior,previous,evidence,audit,pins,cpu

OUT=ROOT/"summary.json"


def distribution(values):
    x=np.asarray(values)
    return dict(n=len(x),scores=x.tolist(),percentile=np.percentile(x,[10,25,50,75,90]).tolist(),
                past_two=int(sum(x>2)),ten=int(sum(x>=10)),thirty=int(sum(x>=30)),
                zero=int(sum(x==0)),total=int(x.sum()),longest=int(x.max()))


def exposure(games):
    rows={}
    for label in ("compact","lateral","both"):
        group=[g for g in games if label=="both" or g["points"][0]["card"]["exposure"]==label]
        bounces=[]
        for g in group:
            for pt in g["points"]:
                for leg in pt["placements"]["delivered"]:
                    x=leg["near_bounce"]
                    bounces.append([*x["ball"][:2],*x["velocity"]])
        rows[label]=dict(**distribution([g["returns"] for g in group]),
                quantiles=np.percentile(bounces,[10,50,90],axis=0).tolist(),
                changes=audit.change(group))
    return rows


def passes(row):
    return (row["data"]["complete"]==24 and row["data"]["replies"]>=.99 and
          not row["cost"]["unsupported"] and not row["clearance"]["games_affected"])


def grade(data,diff):
    k="carry"
    arm=data[k]["data"]
    check={r:passes(g) for r,g in data.items()}
    def contrast(other):
        that=data[other]["data"]
        return bool(check[k] and check[other] and arm["median"]>that["median"] and
                    arm["above_two"]>=that["above_two"] and diff[other]["trim"]>0 and
                    arm["zeros"]<=that["zeros"])
    return dict(valid=check,all_valid=all(check.values()),ahead_previous=contrast("reference"),
                ahead_frozen=contrast("frozen"),strict_synthetic=True,measured=False,
                milestones=bool(check[k] and arm["median"]>=30 and arm["zeros"]<=1 and arm["max"]>=100))


def panel(key,files):
    games,detail=audit.panel(key,files)
    d=detail["data"]
    recount=referee.history(study.source,games)
    assert (recount["totals"]["score"],recount["median"],recount["zeros"],
            recount["above_two"],recount["reply_fraction"])==(
           d["total"],d["median"],d["zeros"],d["above_two"],d["replies"])
    assert sum(len(g["points"]) for g in games)==recount["totals"]["serves"]
    for i in range(24):
        item=job.read(ROOT/f"{key}-{i}.json.gz")
        assert item["ready"]==app.match.native.READY
        assert item["role"]==key and item["i"]==i
        assert item["game"]==games[i]
    return games,dict(detail,profile=previous.profile(games),exposure=exposure(games),audit=recount,
                  wide=paired.usage(games) if key!="reference" else {},**prior.histories(key))


def run():
    start=cpu()
    files=evidence.fileset(app)
    files.update(Path(m.__file__) for m in (player,app.match,app.match.native,referee,referee.feed,
                paired,prior,audit,previous,audit.prior,audit.expansion))
    files.update([Path(__file__),app.PLAN,study.declaration,study.manifest])
    data,series={},{}
    with patch.multiple(audit,study=app,ROOT=ROOT),patch.multiple(prior,app=app,ROOT=ROOT):
        for key in ROLES:
            series[key],data[key]=panel(key,files)
    diff={key:paired.matched(series["carry"],series[key]) for key in ROLES[1:]}
    checks=grade(data,diff)
    cost=sum(r["cost"]["play"]+r["cost"]["replay"] for r in data.values())+cpu()-start
    print(checks,cost,flush=True)
    app.match.write_once(OUT,dict(panels=data,paired=diff,checks=checks,cpu=cost,pins=pins(files)))


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

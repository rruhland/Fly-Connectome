"""CL1990. Verify the reset alternatives and isolate cross-game carry."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

from . import rival_retention as job, rival_settle_score as settlement
from .rival_settle_score import scoring
from .rival_random_score import score,pins,read,earlier,cpu
from .rival_retention import ROOT, ROLES

OUT=ROOT/"summary.json"


def summary(role,games):
    if role=="settlefixed":
        return scoring.summary(games,True)
    if role not in ROLES:
        raise ValueError(role)
    fit=score.calibrate.audit
    with patch.object(score.calibrate,"audit",lambda gs,*_:fit(gs,"reset",None,0)):
        return scoring.summary(games)


def check(role,files):
    deck,practice,library,locked=job.roster(role)
    report=ROOT/f"{role}.json"
    support=json.loads(report.read_bytes())
    assert all(earlier.digest(k)==v for k,v in support["pins"].items())
    files.update([report,*map(Path,support["pins"]),*map(Path,locked)])
    carried,other=[],[]
    same=[]
    cost=dict(play=0.,replay=support["cpu"],unsupported=0,images=0)
    for i,(card,v) in enumerate(zip(deck["assessment"],support["rows"],strict=True)):
        saved=read(job.path(role,i))
        g=job.reissue(role,i,saved,practice,library,locked)
        assert saved["deck"]==str(job.source.DECK) and g["points"][0]["card"]==card
        assert (i,g["returns"],len(g["samples"]))==(v["i"],v["score"],v["images"])
        job.field.witness.check.check_points(g,v["points"])
        original=read(job.primary(role,i))["game"]
        first=score.first(original,g)
        assert (first is None)==saved["identical"]
        if first is None:
            assert original["samples"]==g["samples"]
            same.append(i)
        else:
            assert not first["early"]
            t=first["t"]+sum(len(p["obs"]) for p in g["points"][:first["point"]])
            assert [r for r in original["samples"] if r[0]<=t]==[r for r in g["samples"] if r[0]<=t]
        other.append(g)
        carried.append(original)
        cost["play"]+=saved["cpu"]
        cost["images"]+=len(g["samples"])
        cost["unsupported"]+=len(saved["absent"])
    with job.guard.supported():
        metrics=summary(role,other)
    if role!="settlefixed":
        assert same[0]==0
    pair=score.compare(carried,other)
    assert pair["optical"]==len(other)-len(same)
    return dict(data=metrics,costs=cost,pair=pair,repeated=same)


def run():
    from . import intercept_games as study
    sys.setrecursionlimit(7600)
    t=cpu()
    files={Path(__file__),scoring.OUT,settlement.OUT,*[Path(m.__file__) for m in (
           scoring,settlement,score,score.stats,score.stats.audit,score.calibrate,
           score.stats.audit.audit,score.stats.audit.timing,score.audit,study)]}
    for p in [scoring.OUT,settlement.OUT]:
        assert all(earlier.digest(k)==v for k,v in json.loads(p.read_bytes())["pins"].items())
    data={}
    with study.context():
        for role in ROLES:
            d=data[role]=check(role,files)
            print(role,d["data"]["scores"],d["data"]["total"],d["data"]["median"],
                  {k:v for k,v in d["pair"].items() if k!="rows"},flush=True)
    with OUT.open("x") as f:
        json.dump(dict(data=data,pins=pins(files),cpu=cpu()-t),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

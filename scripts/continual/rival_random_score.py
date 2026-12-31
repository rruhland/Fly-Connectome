"""CL1986. Check public actions, evidence and the first divergence on each launch."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys

import numpy as np

from . import rival_random as job, rival_random_witness as proof, rival_games_score as score
from .rival_random import ROOT, read, game, earlier, guard, pins, cpu

OUT=ROOT/"summary.json"


def summary(games,fixed=False):
    # Refit gain from public measurements for every learned decision. The fixed
    # control receives the same stream but never increments its evidence count.
    if fixed:
        audit=score.calibrate.audit
        initial=SimpleNamespace(cross=0., norm=1.)
        with patch.object(score.calibrate,"audit",lambda gs,*_:audit(gs,"fixed",initial,0)):
            s=score.summary(games)
        assert all(t["gain"]==0. for t in s["optical"])
    else:
        s=score.summary(games)
    s["shots"]=sum(len(g["requests"]) for g in games)
    s["p25"]=float(np.percentile(s["scores"],25))
    s["p75"]=float(np.percentile(s["scores"],75))
    s["at_least_30"]=sum(x>=30 for x in s["scores"])
    s["reached_target"]=bool(len(games)>=24 and s["median"]>=30 and s["zeros"]<=1)
    return s


def collect(role,deck,practice,models,locked,files):
    paths,report,cuts=proof.inputs(role)
    files.update([*paths,report,cuts,cuts.with_suffix(".json")])
    tape=json.loads(report.read_bytes())
    assert all(earlier.digest(k)==v for k,v in tape["pins"].items())
    a=job.player(role,practice)
    games=[]
    cost=dict(play=0.,replay=tape["cpu"],unsupported=0,images=0)
    with guard.supported() as absent:
        for i,(card,p,v) in enumerate(zip(deck["assessment"],paths,tape["rows"],strict=True)):
            saved=read(p)
            assert (saved["i"],saved["role"],saved["pins"])==(i,role,locked)
            g=saved["game"]
            assert saved["deck"]==str(job.DECK) and g["points"][0]["card"]==card
            before=len(absent)
            job.reissue(a,models,saved)
            assert saved["absent"]==absent[before:]
            assert (i,g["returns"],len(g["samples"]))==(v["i"],v["score"],v["images"])
            proof.witness.check.check_points(g,v["points"])
            games.append(g)
            cost["play"]+=saved["cpu"]
            cost["images"]+=len(g["samples"])
            cost["unsupported"]+=len(saved["absent"])
    n=sum(1 for _ in proof.cases(role,files))
    assert n==sum(len(g["requests"]) for g in games)
    cost["gain"]=job.state(a)
    return games,cost


def run():
    sys.setrecursionlimit(7500)
    t0=cpu()
    from . import intercept_games as study
    deck,practice,models,locked=job.roster()
    files={*map(Path,locked),Path(__file__),*[Path(m.__file__) for m in (score,score.stats,
           score.stats.audit,score.stats.audit.audit,score.stats.audit.timing,score.calibrate,
           proof,proof.witness,proof.witness.check,score.audit,study)]}
    data,series,costs={},{},{}
    with study.context():
        for role in job.ROLES:
            games,cost=collect(role,deck,practice,models,locked,files)
            with guard.supported():
                data[role]=s=summary(games,role=="frozen")
            series[role]=games
            costs[role]=cost
            print(role,s["scores"],s["total"],s["median"],s["above_two"],s["branches"],flush=True)
    paired={b:score.compare(series["high"],series[b]) for b in ("frozen","original")}
    for b,row in paired.items():
        print(b,{k:v for k,v in row.items() if k!="rows"})
    with OUT.open("x") as f:
        json.dump(dict(data=data,costs=costs,pair=paired,cpu=cpu()-t0,pins=pins(files)),f,
                  allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

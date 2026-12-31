"""CL1987. Reissue the public movement and grade against both carried comparisons."""
import sys
import json
from pathlib import Path

from . import rival_settle as live, rival_random_score as scoring
from .rival_settle import ROOT, NAME
from .rival_random_score import score,read,earlier,pins,cpu

OUT=ROOT/"summary.json"


def effect(a,b):
    diff=score.compare(a,b)
    for r in diff["rows"]:
        first=r["change"]
        if first is None:
            continue
        offset=sum(len(p["obs"]) for p in a[r["i"]]["points"][:first["point"]])
        t=offset+first["t"]
        # Held preparation can extend to another read. Check that a motion
        # other than preparation is never accidentally assigned to a prior leg.
        point=a[r["i"]]["points"][first["point"]]
        arrivals=point["placements"]["delivered"]
        active=[]
        for g in (a[r["i"]],b[r["i"]]):
            previous=next((m for m in reversed(g["requests"]) if offset<=m["tick"]<=t),None)
            assert previous
            if previous.get("recovery",t+1)+8<=t:
                active.append(any(x["t"]==t and x["side"] for x in g["trials"]))
        if active:
            # At +8 it is enough for *one* player to initiate a reach.
            # Both players must have the same history through the pending ball.
            assert len(active)==2 and first["early"] and any(active)
            assert first["leg"]==sum(offset<=q["tick"]<=t for q in a[r["i"]]["requests"])
        else:
            assert not first["early"]
        assert ([pair for pair in a[r["i"]]["samples"] if pair[0]<=t]==
                [pair for pair in b[r["i"]]["samples"] if pair[0]<=t])
        if first["paired"]:
            assert first["leg"]<len(arrivals)
    return diff


def run():
    sys.setrecursionlimit(7700)
    from . import intercept_games as study
    t=cpu()
    prior=json.loads(scoring.OUT.read_bytes())
    assert all(earlier.digest(p)==h for p,h in prior["pins"].items())
    files={Path(__file__),scoring.OUT,Path(scoring.__file__),Path(score.__file__)}
    with live.protocol(),study.context():
        deck,practice,models,locked=live.job.roster()
        files.update(map(Path,locked))
        games,costs=scoring.collect(NAME,deck,practice,models,locked,files)
        with live.job.guard.supported():
            data=scoring.summary(games)
    compare={}
    for role in ("high","original"):
        paths=[live.job.path(role,i) for i in range(24)]
        files.update(paths)
        other=[read(p)["game"] for p in paths]
        result=compare[role]=effect(games,other)
        print(role,{k:v for k,v in result.items() if k!="rows"})
    print(data["scores"],data["median"],data["total"],data["branches"])
    with OUT.open("x") as f:
        json.dump(dict(data=data,costs=costs,pair=compare,cpu=cpu()-t,pins=pins(files)),
                  f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

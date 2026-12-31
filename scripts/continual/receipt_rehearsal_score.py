"""CL2023. Practice feedback vs fixed actuator, everyday learner and no update."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import receipt_rehearsal_panel as run,receipt_court_score as metrics
from .receipt_rehearsal_panel import ROOT,test

OUT=ROOT/"summary.json"
MODES=(*run.ROLES,"frozen")


def summary(games):
    def score(keys,policy):
        return [r for g in games for arm in keys for r in g["histories"][arm+"_"+policy][1:]]
    out={}
    for label,keys in [("all",test.fit.CHOICES),*[(k,[k]) for k in test.fit.CHOICES]]:
        rows={p:score(keys,p) for p in MODES}
        result=out[label]={}
        for k,v in rows.items():
            count=np.bincount([r["update"]["chosen"] for r in v if r.get("update")],minlength=9)
            full=metrics.grade(v)
            result[k]=dict(total=full,changed=metrics.contrast(v,rows["base"]),
                           prior=metrics.contrast(v,rows["prior"]),chosen=count.tolist(),
                           max_policy_ms=float(max(r["max_ms"][-1] for r in v)))
    return out


def assess(s,p):
    t=s["all"]
    def beats(x):
        a,b=t[p]["total"],t[x]["total"]
        return a["powers"]>b["powers"] and a["runs"][1]>b["runs"][1]
    return bool(beats("base") and beats("prior") and
                min(s[k][p]["total"]["runs"][0]-s[k]["base"]["total"]["runs"][0]
                    for k in test.fit.CHOICES)>=-2)


def main():
    t=process_time()
    files={Path(__file__),Path(metrics.__file__)}
    games=[]
    for i in range(8):
        path=ROOT/f"panel-{i}.json.gz"
        g=test.read(path)
        assert g["i"]==i
        files.update([path,*map(Path,g["pins"])])
        games.append(g)
    times=np.array([v for g in games for v in g["times"]])
    results=summary(games)
    for k,m in results.items():
        print(k,[(name,r["total"]["powers"],r["total"]["runs"][:3],r["total"]["strict"])
                    for name,r in m.items()])
    costs=dict(learn_seconds=np.percentile(times,[0,50,95,100]).tolist(),updates=len(times),
               active_trials=sum(g["trials"] for g in games))
    checks={p:assess(results,p) for p in ("half","full")}
    cpu=sum(g["cpu"] for g in games)+process_time()-t
    print("cost",cpu,costs,checks)
    with OUT.open("x") as fp:
        json.dump(dict(panels=results,cost=costs,passes=checks,cpu=cpu,pins=test.pins(files)),
                  fp,indent=2,allow_nan=False)
        fp.write("\n")


if __name__=="__main__":
    main()

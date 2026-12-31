"""Disentangle prior game experience from immediate feedback on a common prefix."""
from copy import deepcopy
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_renew71_score as score
from .rival_renew71_score import audit,app,job,ROOT,pins,cpu

PLAN=ROOT/"ATTRIBUTION.md"
OUT=ROOT/"attribution.json"


def clone(a,practice,mode):
    agent=job.player(mode,practice)
    agent.flight=deepcopy(a.flight)
    agent.player.gain=deepcopy(a.player.gain)
    agent.player.memory.n=a.player.memory.n
    assert job.state(agent)==dict(job.state(a),ordinary_rising=app.update.Memory().signature())
    return agent


def until(agent,model,i,game):
    """No actions after a departure from the state where it is evaluated."""
    ctrl=app.learner(agent,model)
    ctrl.begin((-1,1)[i%2])
    view=dict(game["samples"])
    for point,p in enumerate(game["points"]):
        ctrl.point()
        for j,(obs,u) in enumerate(zip(p["obs"],p["actions"],strict=True)):
            receipt,x,q,ref=obs
            tick=agent.phase
            candidate=ctrl.step(receipt,x,np.array(q),np.array(ref),view.pop(tick,None))
            if not np.array_equal(candidate,u[:5]):
                return dict(point=point,t=j,alternative=candidate.tolist(),
                            leg=sum(r["tick"]<=tick for r in agent.requests)-1,
                            count=agent.retarget.signature()["updates"])
    return None


def relation(comparison,observed,other):
    if comparison is None:
        return "identical" if observed is None else "extra"
    if observed is None:
        return "unchanged"
    a,b=[(x["point"],x["t"]) for x in (comparison,observed)]
    if a!=b:
        return "earlier" if b<a else "later"
    alt=other["points"][a[0]]["actions"][a[1]][:5]
    return "same replacement" if observed["alternative"]==alt else "different replacement"


def run():
    from . import intercept_games as native
    start=cpu()
    files={PLAN,Path(__file__),Path(score.__file__),Path(audit.__file__),Path(native.__file__)}
    rows=[]
    with app.court("carry") as (_,practice,model,locked),native.context(),job.guard.supported() as absent:
        files.update(map(Path,locked))
        a=job.player("carry",practice)
        for i in range(24):
            paths=[x/f"{k}-{i}.json.gz" for x,k in (
                (ROOT,"carry"),(ROOT,"fixed"),(app.old.ROOT,"carry"))]
            files.update(paths)
            primary,control,baseline=map(job.read,paths)
            assert primary["pins"]==locked
            g=primary["game"]
            options={k:until(clone(a,practice,v),model,i,g) for k,v in (
                        ("reset","carry"),("disabled","fixed"))}
            job.reissue(a,model,primary)
            item=dict(i=i,variants=options)
            for role,other in (("fixed",control["game"]),("previous",baseline["game"])):
                d=audit.score.first(g,other)
                item[role]=dict(delta=g["returns"]-other["returns"],change=d,
                           **{k:relation(d,m,other) for k,m in options.items()})
            rows.append(item)
            print(i,item["fixed"]["delta"],item["fixed"]["reset"],item["fixed"]["disabled"],
                  item["previous"]["delta"],item["previous"]["reset"],flush=True)
    assert not absent
    with OUT.open("x") as f:
        json.dump(dict(rows=rows,pins=pins(files),cpu=cpu()-start),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7700)
    run()

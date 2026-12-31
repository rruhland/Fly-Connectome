"""CL2101. Offline teacher feasibility only. No fitted action at deployment."""
from pathlib import Path
from copy import deepcopy
import sys
import numpy as np
from . import rally_pressure01_fit as fit,rally_pressure01_motion as motor
from .rally_pressure01_fit import ROOT,stage,live,save,history

OUTPUT=ROOT/"teacher.json.gz"


def cases(panels,files,body,maps,*,cuts=False):
    for panel in panels:
        m=deepcopy(maps)
        for case in stage.stream(panel,files,cuts=cuts):
            p=case[1]
            choice=fit.choose(body,m,p)
            learned=fit.learn(body,m,p)
            if choice is not None:
                yield case,choice


def grade(court,match,shadow,case,variants):
    meta,p,s,tape,obs=case
    batch={"archive":match.env.fixed(tape)}
    for name,x in variants.items():
        batch[name]=match.env.fixed(x)
    runs=court.run(s,batch,heights=(0.,-1.,1.))
    baseline=runs["archive"]
    g=baseline["grades"][0]
    assert (g["hit"],g["win"])==(meta["hit"],meta["won"]),meta["index"]
    n=min(len(obs),len(baseline["q"]))
    np.testing.assert_allclose(baseline["q"][:n],[o[2] for o in obs[:n]],atol=1.e-7,rtol=0.)
    shadow.measure(court,s,runs,46)
    return runs,n


def run():
    from . import rival_symmetry_match as match,rival_floor_shadow as shadow
    files={Path(__file__),Path(motor.__file__),Path(shadow.__file__)}
    body,maps,lag,bank=fit.ingredients(files)
    items=list(cases(stage.DEV,files,body,maps,cuts=True))
    x=np.array([a['x'] for _,a in items])
    with match.native(files) as court:
        practices={name:fit.solve(body,court.limits,bank,x,protect=name=="pressure")
                   for name in ("pressure","center")}
        rows=[]
        for i,(case,choice) in enumerate(items):
            meta,p,state,tape,obs=case
            k=choice["k"]
            replacements={};info={}
            for name in ("pressure","center","no_lag"):
                z,cost,support,pace=practices[name if name!="no_lag" else "pressure"]
                goal=fit.convert(z[i],choice["side"])
                rates=motor.rates(goal,choice["f"],k,p["ref"][k],tape[k-1],court.limits,
                                  lag if name!="no_lag" else None)
                replacements[name]=np.vstack((tape[:k],rates))
                info[name]=dict(goal=goal,cost=cost[i],support=support[i],pace=pace[i])
            outcomes,n=grade(court,match,shadow,case,replacements)
            rows.append(dict(**meta,choice=choice,info=info,runs=outcomes,matched=n))
            print(meta["index"],meta["branch"],k,round(info["pressure"]["cost"],1),
                  [("!" if r["clearance"]["negative"] else "")+("W" if r["grades"][0]["win"]
                      else "h" if r["grades"][0]["hit"] else "-") for r in outcomes.values()],
                  round(history.cpu(),2),flush=True)
        save(OUTPUT,files,rows=rows,eligible=len(items),checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(8400)
    run()

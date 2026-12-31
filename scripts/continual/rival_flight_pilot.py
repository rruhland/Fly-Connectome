"""CL2007. Keep practice labels from the queried match out of its correction."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import numpy as np
from . import rival_flight_practice as trial,rival_flight_fit as fit
from .rival_flight_practice import match,job,learner,ROOT,TRAIN,practice,process_time

RULE=ROOT/"PRACTICE.md"
STORE=ROOT/"pilot.npz"


def load(files):
    from scripts.experimental import tt1065_rotary_transfer as arm
    files.update([RULE,TRAIN,Path(arm.__file__),arm.MODEL,Path(fit.__file__),Path(__file__),
                  ROOT/"practice.json"])
    meta=json.loads((ROOT/"practice.json").read_bytes())
    assert job.pins(map(Path,meta["pins"]))==meta["pins"]
    files.update(map(Path,meta["pins"]))
    with np.load(TRAIN) as d:
        return arm.Arm(),dict(d)


def selected(legal,ex,jerk):
    legal=legal.astype(bool)
    total=legal.sum(0)
    base=legal[::5].sum(0)
    hanging=(legal&(ex[:,:,3]<2.70)&(ex[:,:,4]>3.60)).sum(0)
    cost=(jerk**2).mean(0)
    j=np.lexsort((cost,hanging,-base,-total,base<base[0]))[0]
    return int(j) if total[j]>total[0] else 0


def run():
    start=process_time()
    files=set()
    opt,p=load(files)
    X=fit.features(opt,p)
    models=trial.context(files)
    current=None
    rows=[]
    with match.native(files) as court:
        for case in match.history.cases(files):
            for key,cut,tape,view,event in trial.samples(case,court,models,False):
                if current!=key[0]:
                    current=key[0]
                    bank=fit.fit(X,p,p["key"][:,0]!=current)
                for j in range(5):
                    n=len(rows)
                    assert tuple(p["key"][n])==(*key,j)
                    dx=(0.,-.023,.023,-.046,.046)[j]
                    assert view.x[0]+dx==p["x"][n,0]
                    u=fit.commands(view,tape,bank,X[n],fit.OPTIONS)
                    out=trial.native(court,cut,u,dx)
                    for k in ("legal","exit"):
                        np.testing.assert_array_equal(out[k][0],p[k][n,0])
                    rows.append(dict(x=X[n],estimate=bank.estimate(X[n]),
                            jerk=np.sqrt(np.mean(np.diff(u,n=2,axis=1)**2,axis=(1,2))),
                            **{k:out[k] for k in ("legal","exit","approach","landing")}))
                print(key,len(rows),np.sum([r["legal"] for r in rows],0),round(process_time()-start,2),flush=True)
    assert len(rows)==len(X)
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    pick=selected(data["legal"],data["exit"],data["jerk"])
    print(pick,data["legal"][::5].sum(0))
    with STORE.open("xb") as h:
        np.savez_compressed(h,**data,option=fit.OPTIONS)
    with (ROOT/"pilot.json").open("x") as h:
        json.dump(dict(cpu=process_time()-start,pins=job.pins(files|{STORE}),choice=pick),h,
                  allow_nan=False,indent=2)
        h.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

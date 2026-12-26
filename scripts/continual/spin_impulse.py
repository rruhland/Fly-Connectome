"""CL1439 follow-up. Resolve an observed sideways displacement by impact."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import resource
from statistics import median
from unittest.mock import patch

import numpy as np
from .spin_prefix import ROOT,HISTORIES


@contextmanager
def impulses(fork):
    cpp=fork.source()
    old='hit[0]=lift; hit[1]=0; hit[2]=r; hit[3]=now; hit[4]=p[2];'
    assert cpp.count(old)==1
    cpp=cpp.replace('hit[1]=std::max(hit[1],p[2]-hit[4]);','')
    cpp=cpp.replace(old,'''hit[0]=-n[1]*(1+s.elastic)*approach; hit[1]=impulse[1];
                         hit[2]=v[1]; hit[3]=now; hit[4]=n[1];''')
    with patch.object(fork,"source",lambda:cpp),fork.runtime() as measure:
        yield measure


def split(velocity,hits,t,y):
    """Impulse contributions are in mm, with positive toward the observed miss."""
    direction=np.sign(y)
    gain=1000*direction*(t-hits[:,3])
    normal=gain*hits[:,0]
    slip=gain*hits[:,1]
    launch=float(gain[0]*velocity)
    total=launch+normal.sum()+slip.sum()
    direct=1000*direction*float(np.diff(np.r_[hits[:,3],t])@hits[:,2])
    np.testing.assert_allclose(total,direct,rtol=0,atol=1e-7)
    return dict(launch=launch,normal=normal.tolist(),tangent=slip.tolist(),travel=total,
                geometry=abs(y)-total)


def details(r,meta,run):
    raw=run(r["params"],r["commands"][:1])[0]
    h=raw[raw[:,3]>0]
    v=r["params"][119]
    np.testing.assert_allclose(np.diff(np.r_[v,h[:,2]]),h[:,0]+h[:,1],rtol=0,atol=1e-9)
    np.testing.assert_allclose(h[:,3],np.array(r["checks"][0])[:,3],atol=1e-9,rtol=0)
    item=dict(seed=r["seed"],runs=meta["runs"],edge=meta["edge"],launch_vy=v,hits=h.tolist())
    if item["edge"]:
        parts=split(v,h,meta["time"],meta["y"])
        item.update(parts=parts,flip=bool(h[-1,2]*h[0,2]<0))
    return item


def stats(rows):
    result={}
    for k in sorted({x["runs"] for x in rows if x["edge"]}):
        group=[x for x in rows if x["edge"] and x["runs"]==k]
        parts=[x["parts"] for x in group]
        result[k+2]=dict(n=len(group),flip=sum(x["flip"] for x in group),
            launch=median(p["launch"] for p in parts),geometry=median(p["geometry"] for p in parts),
            **{key:dict(total=median(sum(p[key]) for p in parts),
                        each=np.median([p[key] for p in parts],axis=0).tolist()) for key in ("normal","tangent")})
    for label,edge in (("miss",True),("contact",False)):
        g=[x["hits"] for x in rows if x["runs"]==2 and x["edge"]==edge]
        if g:
            result[label]=dict(n=len(g),negative_normal=sum(h[2][0]<0 for h in g),
                magnitude_normal=median(abs(h[2][0]) for h in g),
                magnitude_tangent=median(abs(h[2][1]) for h in g),
                before=median(h[1][2] for h in g),after=median(h[2][2] for h in g))
    return result


def main():
    from . import sliding_impact as fork
    src=ROOT/"results.json"
    primary=json.loads(src.read_text())
    files=[Path(__file__),src,ROOT/"FOLLOWUP.md"]
    rows,summary={},{}
    with impulses(fork) as run:
        for history in HISTORIES:
            inputs=json.loads((ROOT/f"{history}.json").read_text())["rows"]
            meta={m["seed"]:m for m in primary["rows"][history]}
            rows[history]=[details(r,meta[r["seed"]],run) for r in inputs]
            summary[history]=stats(rows[history])
            print(history,summary[history])
    cpu=sum(a.ru_utime+a.ru_stime for a in map(resource.getrusage,(resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))
    print(cpu)
    d=dict(rows=rows,stats=summary,cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):
           sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/"impulses.json").write_text(json.dumps(d,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

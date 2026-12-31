"""CL1997. Check every teacher time series, motion, displacement and weak contact."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np
from . import weak_room_probe as probes
from .weak_room_probe import ROOT,LEVELS,search

OUT=ROOT/"summary.json"


def summarize(rows,shifts=None):
    counts=lambda x:[sum(p>=n for p in x) for n in (1,2,3)]
    x=search.field.audit.summary(rows)
    x["coast_mm"]=float(np.mean([d["coast_mm"] for d in rows]))
    x["directions"]=sum(any(d["dip"]) for d in rows)
    x["constant"]=counts([d["power"]for d in rows[:9]])
    x["dependent"]=counts([d["power"]for d in rows[9:]])
    x["ambiguous_drift"]=counts([d["power"]for i,d in enumerate(rows) if i%9>=3])
    x["fifty"]=sum(d["strict"] for d in rows)
    if shifts is not None:
        x["timing"]=counts([min(a["power"]for a in p) for p in shifts])
        x["timing50"]=counts([min(a["strict"]for a in p) for p in shifts])
        x["offset_ms"]=[float(np.median([(q[j]["hits"][0][3]-q[2]["hits"][0][3])*1.e3
                              for q in shifts])) for j in range(5)]
    return x


def comparison(a,b):
    return {str(n):dict(gained=[i for i,(x,y) in enumerate(zip(a,b)) if x["power"]>=n>y["power"]],
                        lost=[i for i,(x,y) in enumerate(zip(a,b)) if y["power"]>=n>x["power"]])
            for n in (1,2,3)}


def run():
    t0=process_time()
    files={Path(__file__),Path(probes.__file__)}
    sources=list(search.profiles(files))
    cpu=0.

    def get(name):
        nonlocal cpu
        path=ROOT/(name+".json.gz")
        out=json.loads(gzip.decompress(path.read_bytes()))
        assert all(search.sha256(Path(k).read_bytes()).hexdigest()==h for k,h in out["pins"].items())
        cpu+=out["cpu"]
        files.update([path,*map(Path,out["pins"])])
        return out

    records=[get(f"reach-{i}") for i in range(18)]
    for (i,flags,p,row),data in zip(sources,records,strict=True):
        assert data["i"]==i and data["flags"]==flags
        assert data["teacher"]==max([data["base"],*data["alternatives"]],key=search.choose)
        for name,key in (("curve","base"),("teacher","teacher")):
            r=data[key]
            assert r==search.audit(p,row["start"],row["end"],r["command"])
            assert data["sweep"][name]==search.sweep(p,row["start"],row["end"],r["command"])
    root=[t["base"] for t in records]
    teacher=[t["teacher"] for t in records]
    r=dict(curve=summarize(root,[t["sweep"]["curve"] for t in records]),
           teacher=summarize(teacher,[t["sweep"]["teacher"] for t in records]),
           changes=comparison(teacher,root))
    for k in LEVELS:
        d=get("probe-"+k)
        assert d["role"]==k
        items=d["rows"]
        for (i,flags,p,row),v in zip(sources,items,strict=True):
            env,base=probes.scenario(k,p,flags,row)
            a,b=base["start"],base["end"]
            assert v["i"]==i and flags==v["flags"]
            for key in ("curve","prior","refit"):
                assert search.audit(env,a,b,v[key]["command"])==v[key]
            assert v["shift"]==search.sweep(env,a,b,v["refit"]["command"])
        same=[v["prior"] for v in items]
        altered=[v["refit"] for v in items]
        r[k]=dict(prior=summarize(same),curve=summarize([v["curve"] for v in items]),
                  teacher=summarize(altered,[v["shift"] for v in items]),
                  changes=comparison(altered,teacher))
    pins={str(p.resolve().relative_to(Path.cwd())):search.sha256(p.read_bytes()).hexdigest()
          for p in files}
    print("total",cpu+process_time()-t0)
    with OUT.open("x") as f:
        json.dump(dict(data=r,pins=pins,cpu=cpu+process_time()-t0),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()

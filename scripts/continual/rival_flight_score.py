"""CL2007. Check matched prefixes, record all outcomes and measure matched motion."""
import json
import gzip
from pathlib import Path
from time import process_time

import numpy as np
from . import rival_flight_transfer as study
from .rival_flight_transfer import ROOT,pilot,job,fit


def motion(group):
    ret={}
    for key in ("q","tape"):
        traces=[]
        for a,b in group:
            # Cover the same duration as the reference, ending at the earlier
            # observation trace. Tape rates are integrated prior to measurement.
            n=min(len(a["q"]),len(b["q"]),46)
            traces.append(np.asarray(a[key])[:n])
        v=np.vstack([np.diff(y,axis=0)*60. if key=="q" else y*5.2 for y in traces])
        jerk=np.vstack([np.diff(y,n=3,axis=0)*60.**3 if key=="q" else
                        np.diff(y,n=2,axis=0)*5.2*60.**2 for y in traces])
        rms=float(np.sqrt(np.mean(v*v)))
        jr=float(np.sqrt(np.mean(jerk*jerk)))
        ret[key]=dict(speed=rms,jerk=jr,ratio=jr/rms)
    return ret


def evaluate(rows):
    results={}
    for name in rows[0]["results"]:
        series=[(r["results"][name],r["results"]["stock"]) for r in rows]
        grade=lambda g: ([x["win"] for x in g["grades"]])
        a,b=[np.array([grade(u[k]) for u in series]) for k in (0,1)]
        def cases(use):
            return [r["index"] for r,flag in zip(rows,use,strict=True) if flag]
        results[name]=dict(legal=a.sum(0).tolist(),stable=int(a.all(1).sum()),
            touches=sum(r[0]["grades"][0]["hit"] for r in series),
            gained=cases(a[:,0]&~b[:,0]),displaced=cases(b[:,0]&~a[:,0]),motion=motion(series))
    return dict(n=len(rows),clearance_stops=[r["index"] for r in rows if r["lost"]],
                results=results)


def run():
    t0=process_time()
    files={Path(__file__),Path(study.__file__),study.PLAN}
    _,p=pilot.load(files)
    data={}
    y=fit.reward(p)[:,0,:]
    with np.load(pilot.STORE) as bank:
        z=bank["legal"]
        pick=pilot.selected(z,bank["exit"],bank["jerk"])
        pred=bank["estimate"]
        check=dict(pick=pick,option=fit.OPTIONS[pick],totals=z.sum(0).tolist(),
            natural=z[::5].sum(0).tolist(),wins=p["legal"][:,0].reshape(-1,5).sum(0).tolist(),
            ceiling=p["legal"].reshape(-1,5,49).any(2).sum(0).tolist(),
            prediction_mm=(np.nanmean(abs(pred[::5,:2]-y[::5,:2]),axis=0)*fit.SCALE[:2]*1000).tolist())
    train=(ROOT/"practice.json",ROOT/"pilot.json")
    cost=0.
    for path in (*train,ROOT/"settle.json.gz",ROOT/"next.json.gz"):
        files.add(path)
        raw=path.read_bytes()
        o=json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)
        assert job.pins(map(Path,o["pins"]))==o["pins"]
        files.update(map(Path,o["pins"]))
        cost+=o["cpu"]
        if "rows" in o:
            data[path.name.split(".")[0]]=evaluate(o["rows"])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(practice=check,panels=data,cpu=cost+process_time()-t0,
                       pins=job.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()

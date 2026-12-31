"""Measure transfer by pairing each alternative to the actual cue and exposure."""
from pathlib import Path
from time import process_time
import gzip
import json
import numpy as np

from . import rival_glide59_audit as review, rival_transit53_score as metric
from .rival_glide59_audit import ROOT,match


def single(rows):
    roles=list(rows[0].get("roles",rows[0]["results"]))
    scores={}
    for role in roles:
        a=np.array([[int(g["win"]) for g in r["results"][r.get("roles",{}).get(role,role)]["grades"]]
                    for r in rows])
        if role=="base":
            base=a.copy()
        delta=a[:,0]-base[:,0]
        scores[role]=dict(nominal=int(a[:,0].sum()),heights=a.sum(axis=0).tolist(),
                          stable=int(a.min(axis=1).sum()),
                          gains=[r["index"] for i,r in enumerate(rows) if delta[i]>0],
                          lost=[r["index"] for i,r in enumerate(rows) if delta[i]<0])
    motion={}
    for role in ("base","warm"):
        samples=0
        stops=[]
        values=[]
        issues=[]
        worst=[]
        for r in rows:
            d=r["results"]
            y=d[role]
            check=y["clearance"]
            samples+=check["samples"]
            if check["truncated"]:
                assert not y["grades"][0]["win"]
                stops.append(r["index"])
            n=min(r["n"],len(d["base"]["q"]),len(d["warm"]["q"]))
            assert min(check["samples"],n*8+1)>8*(n-1)
            if check["negative"]:
                issues.append(r["index"])
            worst.append(check["minimum"]*1000.)
            values.append(metric.quality(y["q"][:n]))
        speed,jerk=np.mean(values,axis=0).tolist()
        motion[role]=dict(speed=speed,jerk=jerk,samples=samples,early_end=stops,
                          minimum=min(worst),overlaps=issues)
    return dict(scores=scores,motion=motion)


def gate(panels):
    legal=stable=0
    holds=[]
    for result in panels:
        m=result["motion"]
        a,b=result["scores"]["warm"],result["scores"]["base"]
        legal+=a["nominal"]-b["nominal"]
        stable+=a["stable"]-b["stable"]
        holds.append(not a["lost"] and not m["warm"]["overlaps"] and
                     m["warm"]["jerk"]<=1.05*m["base"]["jerk"])
    more=(legal>0 or stable>0) if len(panels)==1 else (legal>=2 and stable>=2)
    return dict(net=legal,stable=stable,retained=holds,passed=bool(more and all(holds)))


def main():
    files={Path(__file__),Path(review.__file__),Path(metric.__file__)}
    t=process_time()
    costs=0.
    report={}
    for k in ("motion-earlier","motion-next","audit-earlier","audit-next","carry"):
        path=ROOT/f"{k}.json.gz"
        files.add(path)
        data=json.loads(gzip.decompress(path.read_bytes()))
        assert match.pins(data["pins"])==data["pins"]
        costs+=data["cpu"]
        report[k]=s=single(data["rows"])
        print(k,s["scores"]["warm"],s["motion"]["warm"]["jerk"])
    checks={k:gate([report[k+"-"+p] for p in ("earlier","next")]) for k in ("motion","audit")}
    checks["transfer"]=gate([report["carry"]])
    out=dict(results=report,checks=checks,cpu=costs+process_time()-t,pins=match.pins(files))
    print(checks,out["cpu"])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()

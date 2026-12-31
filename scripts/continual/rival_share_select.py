"""CL2013. Select using paired archived drives. Reuse a forecast, never an evaluator."""
from pathlib import Path
from time import process_time
import json
import gzip
import numpy as np
from . import rival_share_sample as study,rival_flight_score as scores
from .rival_share_sample import job,actor,ROOT

LOCK=ROOT/"TRANSFER.md"


def read(role,files):
    path=ROOT/f"{role}.json.gz"
    d=json.loads(gzip.decompress(path.read_bytes()))
    assert job.pins(map(Path,d["pins"]))==d["pins"]
    files.update([path,*map(Path,d["pins"])])
    return d


def grade(rows,name):
    pairs=[(x["result"][name],x["result"]["fixed"]) for x in rows]
    z,b=[np.array([[g["win"] for g in p[k]["grades"]] for p in pairs]) for k in (0,1)]
    def index(mask):
        return [r["index"] for r,i in zip(rows,mask,strict=True) if i]
    return dict(legal=z.sum(0).tolist(),stable=int(z.all(1).sum()),motion=scores.motion(pairs),
            hit=sum(a["grades"][0]["hit"] for a,_ in pairs),
            gained=index(z[:,0]&~b[:,0]),lost=index(~z[:,0]&b[:,0]),
            changed=sum(a["tape"]!=b["tape"] for a,b in pairs))


def rank(rows):
    grades={k:grade(rows,k)for k in actor.OPTIONS}
    def key(name):
        z=grades[name]
        return (z["legal"][0],z["stable"],-len(z["lost"]),-z["motion"]["q"]["jerk"])
    base=key("fixed")
    ok=[k for k in actor.MODES if key(k)[0]>base[0] and key(k)[1]>=base[1]]
    return max(ok,key=key) if ok else "fixed"


def transfer(files):
    files.update([LOCK,Path(__file__),Path(scores.__file__)])
    best=rank([r for role in ("prior","earlier") for r in read(role,files)["rows"]])
    assert best=="unit"
    return ("fixed",best,"shared","opposite","static")


def run():
    t0=process_time()
    files=set()
    panels={}
    best=transfer(files)[1]
    cost=0.
    for role in ("prior","earlier","settle","next"):
        data=read(role,files)
        cost+=data["cpu"]
        rows=data["rows"]
        grades={k:grade(rows,k) for k in rows[0]["result"]}
        panels[role]=dict(n=len(rows),native=sum(r["native"] for r in rows),
            changes=sum(r["original"] for r in rows),comparisons=grades,
            gain=np.percentile([r["gain"] for r in rows],[0,25,50,75,100]).tolist())
        print(role,[(k,d["legal"][0],d["stable"]) for k,d in grades.items()])
    effect=[]
    for role in ("settle","next"):
        grades=panels[role]["comparisons"]
        effect.append(grades[best]["legal"][0]-grades["fixed"]["legal"][0])
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(choice=best,passes=bool(min(effect)>=0 and max(effect)>0),
                       panels=panels,cpu=cost+process_time()-t0,pins=job.pins(files)),f,indent=2,
                  allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()

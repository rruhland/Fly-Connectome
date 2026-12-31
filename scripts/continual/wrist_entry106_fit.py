"""Learn wrist-to-side height from paired observations without a moving arm."""
from pathlib import Path
from time import process_time
import json
import numpy as np

from . import wrist_entry106 as sensor, release_energy104 as previous
from .release_energy104 import delivery,play,trial
from . import field_receipts as reader, release_optics

ROOT=Path("artifacts/cl2106_wrist_entry")
PLAN=ROOT/"PROTOCOL.md"
FIT=ROOT/"prior.json"
REPORT=ROOT/"access.json"


def frames(row):
    for j,rec in enumerate(row["log"]):
        yield j,rec[0],rec[3],tuple(reader.Frame(**q) for q in rec[4])


def training():
    start=process_time()
    x=[]
    files={Path(__file__),Path(sensor.__file__),PLAN,Path(reader.__file__)}
    for i in (0,16):
        f=previous.previous.ROOT/f"new-{i}.json.gz"
        d=delivery.read(f)
        files.add(f)
        assert delivery.pins(map(Path,d["pins"]))==d["pins"]
        for r in d["groups"]["neutral"]:
            sample=sensor.Entry(sensor.Transfer([.035,.190],"frozen"))
            for j,t,blade,marks in frames(r):
                sample.step(marks,blade,t,None)
                if r["log"][j][5]:
                    break
            x.extend(sample.samples)
    z=np.asarray(x)[:,1:3]
    design=np.column_stack((np.ones(len(z)),z[:,0]))
    weights=np.ones(len(design))
    for _ in range(5):
        m=design.T*weights
        w=np.linalg.solve(m@design,m@z[:,1])
        residual=design@w-z[:,1]
        weights=np.minimum(1.,.010/np.maximum(1.e-10,abs(residual)))
    data=dict(n=len(x),prior=w.tolist(),mae=float(abs(residual).mean()),
           bearing_range=np.percentile(z[:,0],[0,10,90,100]).tolist(),
           pins=delivery.pins(files),cpu=process_time()-start)
    print(data["n"],data["prior"],data["mae"],data["bearing_range"],flush=True)
    with FIT.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")


def prior(files):
    d=json.loads(FIT.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    files.update({FIT,*map(Path,d["pins"])})
    return d["prior"]


def intake():
    start=process_time()
    files={Path(release_optics.__file__),Path(release_optics.fv.__file__)}
    init=prior(files)
    groups={}
    for h in previous.H:
        f=previous.ROOT/f"height-{h}.json.gz"
        files.add(f)
        data=delivery.read(f)
        rows=data["groups"]["carry"]
        out=[]
        for r in rows:
            if not r["j"]:
                mem=sensor.Transfer(init)
            camera=release_optics.Observer()
            learner=sensor.Entry(mem)
            fired=None
            for j,t,b,marks in frames(r):
                obs=camera.read(t,b,marks)
                new=learner.step(marks,b,t,obs.strict.stamp)
                if new:
                    fired=[j,*new]
                    break
                if r["log"][j][5]:
                    break
            out.append(dict(base=r["start"],new=fired,hit=r["hits"][0][3] if r["hits"] else None,
                            locked=learner.lock is not None,lessons=len(learner.samples)))
        selected=[r for r in out if r["new"]]
        groups[h]=out
        print(h,len(selected),sum(r["locked"] for r in out),
              sum(r["base"]==60 for r in selected),sum(r["new"][0]/30 < r["hit"] for r in selected),
              sum(r["lessons"] for r in out),flush=True)
    with REPORT.open("x") as f:
        json.dump(dict(groups=groups,cpu=process_time()-start,pins=delivery.pins(files)),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    training()
    intake()

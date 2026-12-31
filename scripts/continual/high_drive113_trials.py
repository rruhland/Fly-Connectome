"""CL2113. Native teacher verification. The simulation branch is never deployed."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import high_drive113_teacher as teach, high_drive113_motion as motion
from .high_drive113_teacher import ROOT, TRAIN, checked, save
from .high_drive113_cases import fit, match

OUT = ROOT/"pilot.json.gz"


def evidence(row,result,code):
    g = result["grades"][0]
    hit = g["hit"]
    k = int(code[10])
    q = np.array(result["q"])
    a = np.array(g["approach"])
    b = np.r_[a[10:15],a[15:18],a[0]*60.]
    if len(q)>k+1:
        v = q[k+1]-q[k]
        sampled = np.r_[q[k]+(code[10]-k)*v,v]
    else:
        sampled = None
    dt = row["base"]["approach"][0]*60.-b[-1]
    return dict(code=code.tolist(),grade=g, delta=dt, early=bool(hit and dt>=5.),
                measured=sampled.tolist() if sampled is not None else None,
                saved=bool(g["win"] and not row["base"]["win"]),
                lost=bool(not g["win"] and row["base"]["win"]))


def batch(row,court,codes):
    commands = {k:match.env.fixed(motion.drive(z,row["ref"],row["tape"][0],row["limits"]))
                for k,z in enumerate(codes)}
    data = court.run(fit.state(row),commands,heights=(0.,))
    return [evidence(row,r,z) for r,z in zip(data.values(),codes,strict=True)]


def run():
    files={Path(__file__),Path(motion.__file__),Path(motion.old.__file__),Path(teach.__file__)}
    rows=checked(TRAIN,files)["rows"]
    data=checked(teach.OUT,files)
    assert data["keys"]==[r["index"] for r in rows]
    events=[]
    with match.native(files) as court:
        for row,ideal,capped in zip(rows,np.array(data["solutions"]["0"]),np.array(data["solutions"]["1"]),strict=True):
            i = int(np.argmin(ideal[:,-1]))
            j = int(np.argmin(capped[:,-1]))
            codes = np.vstack([ideal[i,:11],capped[:,:11]])
            trial = batch(row,court,codes)
            if row["fault"]:
                print(row["index"],[int(r["grade"]["win"]) for r in trial],j,
                     round(trial[j+1]["delta"],1),round(process_time(),2),flush=True)
            events.append(dict(index=row["index"],fault=row["fault"],choice=j+1,results=trial))
    save(OUT,files,rows=events)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()

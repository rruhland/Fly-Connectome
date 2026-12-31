"""CL1973. Extend practice laterally, model achieved rather than commanded motion."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rival_reach_transfer as old, rival_damping_native as damper
from .rival_endpoint_capture import ROOT,PLAN

DESIGN = ROOT/"PRACTICE.md"
BANK = ROOT/"spread.npz"


def layout():
    observed = old.cameras.read(909)
    return {(i,j+1):np.array(r["label"]) for i,g in enumerate(observed["games"])
            for j,r in enumerate(g["rows"])}


def demonstrations():
    centers = np.array([f for f in layout().values() if old.wide.area(f)])
    key = np.repeat(centers,48,axis=0)
    rng = np.random.default_rng(197302)
    # Balance the distribution by absolute lateral distance from center.
    x = np.sign(key[:,0])*rng.uniform(.078,.395,len(key))
    key[:,3] += (x-key[:,0])*.75
    key[:,0] = x
    key += rng.normal(size=key.shape)*[.013,.023,.010,.16,.15,.15]
    key = np.vstack((key,key*[-1,1,1,-1,1,1]))
    return key


def errors(reader):
    prior = old.history.read(damper.PRACTICE)
    lookup = layout()
    for row in prior["rows"]:
        for kind in ("hard","filter"):
            trial=row["moves"][kind]
            if trial["kind"]!="wide":
                continue
            f=lookup[row["i"],row["j"]]
            d=reader.code(f)
            r=np.array(trial["ref"])
            q=np.array(trial["actual"]["q"])
            t = int(d[10])
            if t+1>=len(q):
                continue
            v = q[t+1]-q[t]
            actual = np.r_[q[t]+(d[10]-t)*v,v]
            yield f,r,d,actual-d[:10]


def teach():
    sys.setrecursionlimit(6500)
    from scripts.experimental import tt1065_rotary_transfer as body
    t0 = process_time()
    key = demonstrations()
    sample = tuple(np.array(a) for a in zip(*errors(old.wide.model()),strict=True))
    shift=np.load(old.history.phase.SHIFT)["shift"]
    limits=np.array(old.history.read(old.history.phase.PRACTICE)["limits"])
    arm=body.Arm()
    codes,costs=[],[]
    for part in np.array_split(key,16):
        c,loss=old.history.teach.solve(arm,shift,limits,part)
        codes.append(c)
        costs.append(loss)
    cost = np.concatenate(costs)
    print(len(key),len(sample[0]),np.percentile(cost,[10,50,90,99]),process_time()-t0,flush=True)
    with BANK.open("xb") as stream:
        np.savez_compressed(stream,keys=key,codes=np.vstack(codes),cost=cost,queries=sample[0],
                            references=sample[1],original=sample[2],errors=sample[3],cpu=process_time()-t0)


if __name__=="__main__":
    teach()

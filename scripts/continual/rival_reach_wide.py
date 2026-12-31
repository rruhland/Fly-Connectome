"""CL1966. Teach a wider public forecast range from an already committed pose."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from .rival_reach_native import ROOT,history,cameras
from .posture_reserve import Front, approach

BANK = ROOT/"side_bank.npz"
EXTEND = ROOT/"EXTEND.md"


def area(f):
    return .075<abs(f[0])<.46 and .78<f[1]<1.16 and .255<f[2]<.56


def teach():
    sys.setrecursionlimit(6500)
    from scripts.experimental import tt1065_rotary_transfer as body
    a0 = process_time()
    x = np.array([r["label"] for g in cameras.read(909)["games"] for r in g["rows"] if area(r["label"])])
    keys = np.repeat(x,16,axis=0)
    rng = np.random.default_rng(196601)
    keys += rng.normal(size=keys.shape)*[.028,.020,.009,.11,.14,.17]
    keys[::16] = x
    keys = np.vstack((keys,keys*[-1,1,1,-1,1,1]))
    shift = np.load(history.phase.SHIFT)["shift"]
    limits = np.array(history.read(history.phase.PRACTICE)["limits"])
    codes,cost = [],[]
    arm = body.Arm()
    for block in np.array_split(keys,4):
        z,v = history.teach.solve(arm,shift,limits,block)
        codes.append(z)
        cost.append(v)
    data = dict(keys=keys,codes=np.vstack(codes),cost=np.concatenate(cost),cpu=process_time()-a0)
    print(len(keys),np.percentile(data["cost"],[10,50,90,99]),data["cpu"],flush=True)
    with BANK.open("xb") as f:
        np.savez_compressed(f,**data)


def wider(ref,f):
    return area(f) and ref[0]*np.sign(f[0])>.50 and ref[2]>-.66


def model():
    with np.load(BANK) as f:
        return Front(f["keys"],f["codes"])


if __name__=="__main__":
    teach()

"""Measure within-posture interpolation and separate it from a better fixed movement."""
from pathlib import Path
import numpy as np
from . import tt650_paired_inputs as T, tt645_report as old
from .tt4_transfer_trial import _read, _write, _hash


def summary(ok):
    return {r:dict(legal=int(y.sum()),saved=int((y&~ok[:,0]).sum()),lost=int((~y&ok[:,0]).sum()))
            for r,y in zip(T.ROLES,ok.T,strict=True)}


def report():
    p = _read(T.PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    data = old.rows()
    groups = {}
    for mode,cases in p["roster"].items():
        if mode=="native":
            live = _read(T.native.ROOT/"summary.json")["rows"]
            ok = np.array([[v["prior"]["legal"],v["stock"]["legal"]] for v in live])
        else:
            src = sorted([v for v in data if v["mode"]==mode],key=lambda v:v["i"])
            ok = np.array([[v["ok"][1],v["paid"]] for v in src])
        high = np.array([v["hard"] for v in cases])
        groups[mode] = {key:dict(n=len(y),faults=(~y).sum(0).tolist()) for key,y in
                        (("high",ok[high]),("low",ok[~high]))}
    src = {v["i"]:v for v in data if v["mode"]=="practice"}
    files = [T.ROOT/f'lesson-{v["i"]}.json.gz' for v in p["roster"]["practice"] if v["hard"]]
    rows = [_read(f) for f in files]
    assert len(rows)==59 and all(v["protocol"]==_hash(T.PLAN) for v in rows)
    ok = np.array([[v["legal"] for v in r["test"]] for r in rows])
    assert all(src[r["i"]]["ok"][1]==y for r,y in zip(rows,ok[:,2,0],strict=True))
    assert np.all(ok[:,2,2:]==ok[:,2,2:3])
    endpoints = np.array([[v["legal"] for v in r["train"]] for r in rows])
    mid = summary(ok[:,2])
    half = summary(ok[:,:2].reshape(-1,len(T.ROLES)))
    a = half["response"]["legal"]
    response = a>=4+max(half["mean"]["legal"],half["prior"]["legal"]) and a>half["reverse"]["legal"]
    center = mid["response"]["saved"]-mid["response"]["lost"]>=4 and mid["response"]["lost"]<=4
    results = dict(groups=groups,endpoint_base=int(endpoints[:,:,0].sum()),
                   endpoint_any=int(endpoints.any(2).sum()),both=int(endpoints.any(2).all(1).sum()),
                   half=half,mid=mid,response=response,center=center,advance=response and center,
                   parents=len({v["parent"] for v in rows}),cpu=sum(v["cpu"] for v in rows))
    print(results)
    _write(T.ROOT/"summary.json",dict(results,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

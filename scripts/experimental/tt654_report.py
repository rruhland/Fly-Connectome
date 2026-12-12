"""Audit conservation, legal outcomes and tracking before the first impact."""
from pathlib import Path
import numpy as np
from . import tt654_track_donor as T
from .tt4_transfer_trial import _read, _write, _hash


def scores(r,role):
    n = r["before"]
    if n==0:
        return None
    y = np.array(r["rows"][role]["samples"])[1:n+1,:10]
    x = np.array(r["rows"]["donor"]["samples"])[1:n+1,:10]
    assert len(x)==len(y)==n
    return float(np.sqrt(np.mean(((x-y)/T.B.SCALE[:10])**2)))


def report():
    p = T.check()
    files = [T.ROOT/f'case-{v["i"]:02}.json.gz' for v in p["cases"]]
    a = [_read(f) for f in files]
    assert len(set(files))==len(a)
    gain = np.array(_read(T.B.MODEL)["gain"])
    for r,c in zip(a,p["cases"],strict=True):
        assert r["spec"]==c and r["protocol"]==_hash(T.PLAN)
        y = r["rows"]
        for role in ("lag","feedback"):
            for j,u in enumerate(y[role]["commands"]):
                diff = np.subtract(y[role]["samples"][j],y["donor"]["samples"][j])
                np.testing.assert_array_equal(u,T.active(role,y["donor"]["commands"][j],gain,diff))
    counts = {}
    for label,flag in (("lost",False),("retained",True)):
        subset = [r for r in a if r["spec"]["kept"]==flag]
        graded = [r for r in subset if r["before"]>0 and scores(r,"reference")>0.]
        base = np.array([scores(r,"reference") for r in graded])
        stats = {}
        for role in T.ROLES[1:]:
            e = np.array([scores(r,role) for r in graded])
            stats[role] = dict(legal=sum(r["rows"][role]["legal"] for r in subset),
                               rms_median=float(np.median(e)),ratio=float(np.median(e/base)))
        counts[label] = dict(n=len(subset),measurements=len(base),stats=stats)
    x,y = counts["lost"],counts["retained"]
    def total(role):
        return x["stats"][role]["legal"]+y["stats"][role]["legal"]
    advance = (x["stats"]["feedback"]["legal"]*2>=x["n"] and y["stats"]["feedback"]["legal"]>=.90*y["n"]
               and total("feedback")>total("lag") and x["stats"]["feedback"]["ratio"]<=.85)
    results = dict(counts=counts,advance=advance,parents=len({r["parent"] for r in a}),cpu=sum(r["cpu"] for r in a))
    print(results)
    _write(T.ROOT/"summary.json",dict(results,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

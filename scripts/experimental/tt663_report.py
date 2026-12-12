"""Audit the censored drive fit on pupil and demonstration postures."""
from pathlib import Path
import numpy as np
from . import tt663_bounded_drive as T
from .tt4_transfer_trial import _read,_write,_hash


def report():
    T.check()
    files = [T.ROOT/f"part-{i}.json.gz" for i in range(4)]
    rows = []
    old = {}
    for i,f in enumerate(files):
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["fit"]==_hash(T.ROOT/"fit.json")
        rows.extend(z["rows"])
        for v in _read(T.C.ROOT/f"practice-{i}.json.gz")["rows"]:
            old["teacher",str([v["g"],v["j"]])] = v["legal"][0]
        for v in _read(T.T.ROOT/f"practice-{i}.json.gz")["rows"]:
            old["pupil",str(v["i"])] = v["legal"][3]
    assert len(rows)==len(old)==398
    for r in rows:
        assert r["legal"][0]==old.pop((r["mode"],str(r["i"])))
    stats = {}
    for mode in ("pupil","teacher"):
        ok = np.array([v["legal"] for v in rows if v["mode"]==mode])
        stats[mode] = {k:dict(legal=int(y.sum()),saved=int((y&~ok[:,0]).sum()),lost=int((~y&ok[:,0]).sum()))
                       for k,y in zip(T.ROLES,ok.T,strict=True)}
    a,b = stats.values()
    passed = [r for r in T.ROLES[1:3] if a[r]["legal"]>=138 and a[r]["lost"]<=4 and b[r]["legal"]>=240
              and all(z[r]["legal"]>=z["raw"]["legal"] for z in (a,b))]
    out = dict(stats=stats,passed=passed,cpu=sum(v["cpu"] for v in rows),query=sum(v["query"] for v in rows))
    print(out)
    _write(T.ROOT/"summary.json",dict(out,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

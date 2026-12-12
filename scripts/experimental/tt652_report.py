"""Count paid tapes kept and entire arrivals recovered by transport."""
from pathlib import Path
import numpy as np
from . import tt652_same_ball as T
from .tt4_transfer_trial import _read, _write, _hash


def summarize(rows):
    original = np.array([v["results"]["own"]["legal"] for v in rows])
    source = np.array([v["source"] for v in rows])
    out = {}
    for mode in T.MODES:
        y = np.array([v["results"][mode]["legal"] for v in rows])
        retained = (source&y).sum()
        out[mode] = dict(legal=int(y.sum()),kept=int(retained),paid_sources=int(source.sum()),
                         lost=int((source&~y).sum()),from_fault=int((~source&y).sum()),
                         saved_vs_own=int((~original&y).sum()),lost_vs_own=int((original&~y).sum()),
                         passed=bool(mode!="own" and retained>=.95*source.sum() and y.sum()>=.95*original.sum()))
    return out


def report():
    p = T.check()
    files = [T.ROOT/f"case-{i:02}.json.gz" for i in range(len(p["cases"]))]
    cases = [_read(f) for f in files]
    assert len({v["arrival"] for v in cases})==59
    for i,(r,c) in enumerate(zip(cases,p["cases"],strict=True)):
        assert r["arrival"]==c["arrival"] and r["protocol"]==_hash(T.PLAN) and r["i"]==i
        assert [v["x"] for v in r["history"]["stock"]]==[v["x"] for v in r["history"]["guide"]]
        z = _read(T.source(i))
        for v in r["rows"]:
            receipt = z["results"][v["dst"]][v["finish"]]
            b = v["results"]["own"]
            assert b["legal"]==receipt["legal"] and b["events"]==receipt["events"]
    rows = [v for r in cases for v in r["rows"]]
    assert len(rows)==354
    stats = summarize(rows)
    which = {d:summarize([v for v in rows if v["dst"]==d]) for d in T.C.PREP}
    arrival = {mode:sum(all(any(v["results"][mode]["legal"] for v in r["rows"] if v["dst"]==d)
                            for d in T.C.PREP) for r in cases) for mode in T.MODES}
    gaps = [np.linalg.norm(np.subtract(r["history"]["stock"][-1]["q"][:5],
                                        r["history"]["guide"][-1]["q"][:5])) for r in cases]
    results = dict(stats=stats,by_destination=which,both_postures=arrival,median_angle=float(np.median(gaps)),
                   parents=len({r["parent"] for r in cases}),advance=any(v["passed"] for v in stats.values()),
                   cpu=sum(r["cpu"] for r in cases),prefix=sum(r["prefix"] for r in cases))
    print(results)
    _write(T.ROOT/"summary.json",dict(results,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

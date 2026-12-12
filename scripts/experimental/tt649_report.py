"""Audit the TT649 paired grading experiment."""
from pathlib import Path
from . import tt649_forecast_gap as F
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = _read(F.PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    files = [F.ROOT/f'{c["id"]}.json' for c in p["cases"]]
    rows = [_read(f) for f in files]
    assert len({v["id"] for v in rows})==len(rows)==24
    assert all(r["protocol"]==_hash(F.PLAN) for r in rows)
    changed = [r for r in rows if r["prior"]!=r["stock"]]
    assert len(changed)==6
    metrics = {}
    for mode in ("short","full"):
        wrong = {k:[r["id"] for r in rows if r[mode][k]["legal"]!=r["stock" if k=="stock" else "prior"]]
                 for k in F.ROLES}
        ordered = [r["id"] for r in changed if (r[mode]["stock"]["loss"]-r[mode]["prior"]["loss"])*
                   (int(r["prior"])-int(r["stock"]))>0]
        metrics[mode] = dict(wrong=wrong,ordered=ordered,errors=len(wrong["prior"])+len(wrong["stock"]))
    s,t = metrics["short"],metrics["full"]
    fixed = sorted(set(s["wrong"]["forecast"])-set(s["wrong"]["prior"]))
    assert s["wrong"]["forecast"]==_read(F.T.ROOT/"summary.json")["wrong"]
    stats = dict(metrics=metrics,changed=[v["id"] for v in changed],fixed=fixed,suffix=len(fixed)>=2,
                 history=t["errors"]*2<=s["errors"] and len(t["ordered"])>=5,
                 cpu=sum(r["cpu"] for r in rows))
    print(stats)
    _write(F.ROOT/"summary.json",dict(stats,protocol=_hash(F.PLAN),audit=_hash(Path(__file__)),
                                      files={v.name:_hash(v) for v in files}))


if __name__=="__main__":
    report()

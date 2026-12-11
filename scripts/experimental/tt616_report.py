"""Account for every registered matched retention trial."""
from pathlib import Path
import numpy as np

from . import tt616_retained_shots as T, tt616_isolated as wrapper
from .tt4_transfer_trial import _read, _write, _hash


def report():
    p = T.check()
    rows = []
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json.gz"
        d = _read(f)
        assert d["protocol"]==_hash(T.PLAN) and d["i"]==i and d["cut"]["t"]==c["onset"]
        results = d["roles"]
        y = {r:int(results[r]["legal"]) for r in T.ROLES}
        assert y["then"]==c["legal"]
        a,b = (np.array(results[r]["commands"]) for r in ("pre","post"))
        n = min(len(a),len(b),d["exact_commands"])
        rows.append(dict(i=i,order=c["order"],id=c["id"],labels=y,source=_hash(f),
                         common_ticks=n,max_change=float(np.max(abs(a[:n]-b[:n]))),
                         cpu=d["prefix_s"]+sum(v["cpu"] for v in results.values())))
    groups = []
    for k in (0,1):
        block = [x for x in rows if x["order"]==k]
        counts = {r:sum(x["labels"][r] for x in block) for r in T.ROLES}
        lost = [x["i"] for x in block if x["labels"]["pre"]>x["labels"]["post"]]
        saved = [x["i"] for x in block if x["labels"]["pre"]<x["labels"]["post"]]
        groups.append(dict(n=len(block),counts=counts,lost=lost,saved=saved,
                           retained=not lost and counts["post"]>=counts["then"]))
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),runtime=_hash(Path(wrapper.__file__)),
               rows=rows,groups=groups,passed=all(q["retained"] for q in groups),
               cpu=sum(x["cpu"] for x in rows),median_max_change=float(np.median([x["max_change"] for x in rows])))
    _write(T.ROOT/"summary.json",out)
    print(groups,out["cpu"],out["median_max_change"])


if __name__=="__main__":
    report()

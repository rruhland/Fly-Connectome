"""Join physical timing tolerance with separately recorded transfer outcomes."""
from pathlib import Path

import numpy as np

from . import tt608_timing_window as test, tt583_local_memory as memory
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

C = test.course


def group(rows):
    return dict(laws=len(rows),offers=sum(r["offers"] for r in rows),legal=sum(r["legal"] for r in rows),
                mean=float(np.mean([r["legal"]/r["offers"] for r in rows])) if rows else None,
                gain=float(np.mean([(r["legal"]-r["stock"])/r["offers"] for r in rows])) if rows else None)


def contrast(rows):
    stable,fragile = [group([r for r in rows if r["stable"] is status]) for status in (True,False)]
    delta = stable["mean"]-fragile["mean"] if min(stable["laws"],fragile["laws"]) else None
    return dict(stable=stable,fragile=fragile,delta=delta)


def main():
    p = _read(test.PLAN)
    assert all(_hash(Path(f))==v for f,v in p["pins"].items())
    rows = []
    seconds = 0.
    inputs = {}
    for d in p["families"]:
        i,c = d["i"],d["c"]
        f = test.ROOT/f"family-{i:02}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(test.PLAN) and [r["k"] for r in z["rows"]]==d["modes"]
        inputs[str(f)] = _hash(f)
        seconds += z["cpu"]
        for law in z["rows"]:
            k = law["k"]
            assert [t["phase"] for t in law["trials"]]==[0,1,-1]
            for t in law["trials"]:
                if not t.get("infeasible"):
                    assert t["legal"]==rally_outcomes(t["events"])[c["leg"]]["reward"]
            outcomes = [t["legal"] for t in law["trials"]]
            assert outcomes[0]==1.
            neighbors = {}
            for v in c["variants"]:
                name = v["label"]
                r = memory.observed(c,name,i)
                if r is None:
                    neighbors[name] = None
                    continue
                for j in (0,k):
                    f = C.trial_path(i,name,j)
                    inputs[str(f)] = _hash(f)
                current = r["actual"][C.MODES.index(k)]["legal"]
                neighbors[name] = [current,r["actual"][0]["legal"]]
            observed = [v for v in neighbors.values() if v is not None]
            rows.append(dict(i=i,id=c["id"],mode=k,center_stock=C.archive(c,0)["target"]["legal"],
                             stable=all(outcomes) if None not in outcomes else None,phases=outcomes,
                             offers=len(observed),legal=sum(v[0] for v in observed),
                             stock=sum(v[1] for v in observed),neighbors=neighbors))
    within = {i:o["delta"] for i in sorted({r["i"] for r in rows})
              if (o:=contrast([r for r in rows if r["i"]==i]))["delta"] is not None}
    full = contrast(rows)
    advance = (min(full["stable"]["laws"],full["fragile"]["laws"])>=5 and full["delta"]>=.15
               and bool(within) and float(np.mean(list(within.values())))>0.)
    result = dict(all=group(rows),by_tolerance=full,within=within,advance=advance,
                  previous_faults=contrast([r for r in rows if not r["center_stock"]]),cpu=seconds)
    print(result)
    _write(test.ROOT/"summary.json",dict(result,protocol=_hash(test.PLAN),audit=_hash(Path(__file__)),
                                         sources=inputs,rows=rows))


if __name__=="__main__":
    main()

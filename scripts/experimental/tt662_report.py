"""Assess how much teacher-specific correction was needed on each anomalous shot."""
from pathlib import Path
import numpy as np
from . import tt662_correction_ceiling as T
from .tt4_transfer_trial import _read,_write,_hash


def report():
    p = T.check()
    files = [T.ROOT/f"practice-{i}.json.gz" for i in range(4)]
    rows = []
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["fit"]==_hash(T.ROOT/"fit.json")
        rows.extend(z["rows"])
    assert len({(v["g"],v["j"]) for v in rows})==len(rows)==250
    ok = np.array([v["legal"] for v in rows])
    group = np.array([v["g"] for v in rows])
    cost = np.array([v["loss"] for v in rows]).clip(-5,10)
    keys = [g["index"] for g in p["games"]]
    stats = {k:dict(legal=int(y.sum()),saved=int((y&~ok[:,0]).sum()),lost=int((~y&ok[:,0]).sum()),
                    groups=[int(y[group==g].sum()) for g in keys],mean_cost=float(c.mean()))
             for k,y,c in zip(T.ROLES,ok.T,cost.T,strict=True)}
    y = {k:r["legal"] for k,r in stats.items()}
    out = dict(stats=stats,games=keys,reliable=y["teacher"]>=243,half=y["half"]>=240,
               timing=[k for k in ("early","late") if y[k]>=240],
               transfer=[k for k in ("nearest","smooth") if y[k]>=y["direct"]+6 and
                         stats[k]["lost"]<=4 and y[k]>y["shuffled"]],cpu=sum(v["cpu"] for v in rows))
    print(out)
    _write(T.ROOT/"summary.json",dict(out,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

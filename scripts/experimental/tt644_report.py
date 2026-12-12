"""Assess matched held transfer around the learner's own recorded actions."""
from pathlib import Path
import numpy as np
from . import tt644_transfer as F
from .tt4_transfer_trial import _read, _write, _hash

T = F.T


def report():
    p = F.check()
    rows,files = [],[]
    for part in range(4):
        f = F.ROOT/f"transfer-{part}.json.gz"
        z = _read(f)
        assert z["fit"]==_hash(F.FIT)
        rows.extend(z["samples"])
        files.append(_hash(f))
    rows.sort(key=lambda v:v["i"])
    with np.load(F.MODEL) as z:
        model = dict(z)
    for i,(v,s) in enumerate(zip(rows,T.records("transfer"),strict=True)):
        assert i==v["i"] and s["case"]==v["case"]
        assert s["grade"]["ok"][0]==v["legal"][0]
        k = T.skill_key(s)
        for j,name in enumerate(F.ROLES,1):
            np.testing.assert_allclose(F.adjust(k,model,name),v["change"][j],atol=1e-12)
    ok = np.array([v["legal"] for v in rows])
    paid = np.array([v["case"]["paid"] for v in rows])
    y,valid = T.landing([v["feedback"] for v in rows])
    error = np.where(valid,np.linalg.norm(y-model["goal"],axis=-1),3.)
    stats = {}
    for j,name in enumerate(("original",*F.ROLES)):
        gain,loss = ok[:,j]&~ok[:,0],~ok[:,j]&ok[:,0]
        stats[name] = dict(legal=int(sum(ok[:,j])),saved=np.flatnonzero(gain).tolist(),
                           lost=np.flatnonzero(loss).tolist(),actual_fault_repairs=int(sum(~paid&ok[:,j])),
                           no_exit=int(sum(~valid[:,j])),error=float(error[:,j].mean()),
                           fault_error=float(error[~paid,j].mean()))
    m = stats["context"]
    advance = (len(m["saved"])-len(m["lost"])>=4 and len(m["lost"])<=4 and
               m["error"]<stats["original"]["error"] and m["legal"]>max(stats[k]["legal"] for k in F.ROLES[1:]))
    cpu = sum(v["cpu"] for v in rows)
    print(stats,advance,cpu)
    _write(F.ROOT/"summary.json",dict(fit=_hash(F.FIT),audit=_hash(Path(__file__)),stats=stats,
          files=files,cpu=cpu,advance=advance,n=len(rows),practice=p["n"]))


if __name__=="__main__":
    report()

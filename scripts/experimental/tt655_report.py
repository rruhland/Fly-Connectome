"""Compare compiled drive, full key and optical-only control on identical starting observations."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from . import tt655_factored_feedback as T
from .tt4_transfer_trial import _read, _write, _hash


def report(mode):
    T.check()
    files = [T.ROOT/f"{mode}-{i}.json.gz" for i in range(4)]
    rows = []
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and z["fit"]==_hash(T.ROOT/"fit.json")
        rows.extend(z["rows"])
    assert sorted(v["i"] for v in rows)==list(range(148 if mode=="practice" else 178))
    ok = np.array([v["legal"] for v in rows])
    stats = {k:dict(legal=int(a.sum()),saved=int((a&~ok[:,0]).sum()),lost=int((~a&ok[:,0]).sum()))
             for k,a in zip(T.ROLES,ok.T,strict=True)}
    selected = []
    candidates = ("optical","joint") if mode=="practice" else _read(T.ROOT/"practice.json")["selected"]
    for role in candidates:
        s = stats[role]
        controls = ["rate","reference"]
        if mode=="practice" and role=="joint":
            controls.append("optical")
        if s["saved"]-s["lost"]>=5 and s["lost"]<=4 and all(s["legal"]>stats[c]["legal"] for c in controls):
            selected.append(role)
    out = dict(stats=stats,selected=selected,cpu=sum(r["cpu"] for r in rows))
    print(out)
    _write(T.ROOT/f"{mode}.json",dict(out,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                     files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["practice","transfer"])
    report(ap.parse_args().mode)

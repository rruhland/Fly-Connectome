"""Rebuild every public association, movement readout and signed command delta."""
from pathlib import Path
import numpy as np

from . import tt630_movement_credit as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def verify_learning(role,model):
    cal = _read(C.A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"]
    stride,lo,hi = [np.array(a) for a in cal]
    effects = []
    synapses = 0
    for i in range(24):
        z = _read(C.T.path(role,i))
        m = C.Memory(role,z["start"])
        for pt in z["points"]:
            windows = {v["t"]:v for v in pt["windows"]}
            for c in pt["credit"]:
                w = windows.get(c["onset"])
                if w:
                    assert w["memory"]==digest_json(m.state())
                if c["eligibility"] is not None:
                    assert w is not None
                    assert w["stride"]==stride.tolist()
                    k,q = np.array(w["k"]),np.array(w["q"])
                    y,feature,delta = model.output(k,q,stride,m)
                    assert y.tolist()==w["forecast"] and delta.tolist()==w["correction"]
                    diff = np.zeros_like(y)
                    for d in w["ticks"]:
                        j = d["t"]-c["onset"]-C.J.T.OFFSET
                        assert 0<=j<C.N and d["t"]<=c["t"]
                        u = np.array(d["stock"])
                        request = np.clip((np.clip(y[j],lo[:5],hi[:5])-d["ref"])/stride[:5],-.8,.8)
                        send = .5*(u+request)
                        assert send.tolist()==pt["actions"][d["t"]][:5]
                        diff[j] = send-u
                        synapses += 1
                    assert c["eligibility"]==dict(feature=feature.tolist(),influence=diff.tolist())
                    effects.append(float(np.max(abs(delta))))
                m.update(c["eligibility"],c["legal"])
        assert m.state()==z["end"]
    return dict(forecasts=len(effects),adjusted=sum(v>0 for v in effects),
                max_adjustment=max(effects),issued_ticks=synapses)


def report():
    with C.context():
        p = C.T.check()
        with np.load(C.J.MODEL) as data:
            model = C.Model(data)
        results = {}
        for role in ("stock",*C.ROLES):
            d = C.audit.study(role,p)
            if role!="stock":
                d.update(verify_learning(role,model))
            results[role] = d
            print(role,{k:d.get(k) for k in ("scores","total","median","zeros","best","answers","adjusted",
                                             "forecasts","issued_ticks","cpu","updates")},flush=True)
        pairs = {r:C.audit.compare(results["carry"],d) for r,d in results.items() if r!="carry"}
        a = results["carry"]
        passed = (a["zeros"]<=results["stock"]["zeros"] and
                  all(a[k]>results[r][k] for r in ("stock","reset","frozen") for k in ("total","median")))
        print(pairs,passed)
        _write(C.ROOT/"summary.json",dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),results=results,
                                          carry_vs=pairs,passed=passed))


if __name__=="__main__":
    report()

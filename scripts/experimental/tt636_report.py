"""Audit the randomized motor intervention, public credit and full historical games."""
from pathlib import Path

import numpy as np

from . import tt636_exploration as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def verify_learning(role,model):
    stride,lo,hi = [np.array(x)[:5] for x in _read(C.A.receipts.rails.CALIBRATION)["rows"][0]["record"]["calibration"]]
    keys,signs,means = [],[],[]
    ticks = 0
    for i in range(24):
        z = _read(C.T.path(role,i))
        m = C.Memory(role,z["start"])
        for pt in z["points"]:
            windows = {w["t"]:w for w in pt["windows"]}
            for c in pt["credit"]:
                e = c["eligibility"]
                if e:
                    w = windows[c["onset"]]
                    assert w["memory"]==digest_json(m.state())
                    k,q = np.array(w["k"]),np.array(w["q"])
                    forecast,gain,d = model.output(k,q,m)
                    assert d==e and forecast.tolist()==w["forecast"] and gain==w["gain"]
                    keys.append(digest_json(w["k"]))
                    signs.append(e["sign"])
                    means.append(gain-C.AMPLITUDE*e["sign"])
                    for tick in w["ticks"]:
                        j = tick["t"]-c["onset"]
                        assert 0<=j<C.B.N and tick["t"]<=c["t"]
                        request = np.clip((np.clip(forecast[j],lo,hi)-tick["ref"])/stride,-.8,.8)
                        expected = (1-gain)*np.array(tick["stock"])+gain*request
                        assert pt["actions"][tick["t"]][:5]==expected.tolist()
                        ticks += 1
                m.update(e,c["legal"])
        assert m.state()==z["end"]
    return dict(decisions=len(keys),unique_inputs=len(set(keys)),ticks=ticks,
                plus=signs.count(1),minus=signs.count(-1),mean_min=min(means),mean_max=max(means),
                learned=sum(abs(x-.5)>1e-9 for x in means))


def report():
    audit = C.previous.audit
    with C.context():
        p = C.T.check()
        results = {}
        with np.load(C.B.MODEL) as data:
            model = C.Model(data)
        for role in ("stock",*C.ROLES):
            z = audit.study(role,p)
            if role!="stock":
                z["exploration"] = verify_learning(role,model)
            results[role] = z
            print(role,{k:z.get(k) for k in ("scores","total","median","zeros","best","answers","cpu","exploration")},flush=True)
        carried = results["carry"]
        pairs = {r:audit.compare(carried,d) for r,d in results.items() if r!="carry"}
        passed = (carried["zeros"]<=results["stock"]["zeros"] and
                  all(carried[k]>results[r][k] for r in pairs for k in ("median","total")))
        _write(C.ROOT/"summary.json",dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),
                                         results=results,carry_vs=pairs,passed=passed))
        print(passed)


if __name__=="__main__":
    report()

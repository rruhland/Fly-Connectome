"""Replay the TT708 learning rule, every drive command and all streak boundaries."""
from pathlib import Path
import sys
import numpy as np

from . import tt708_stroke_trust as M, tt613_witness as W
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T = M.T
audit = M.P.audit


def verify_choice(z,model,role):
    memory = M.Memory(role,z["start"])
    actions,changes,paid,ticks,held = [],[],[],0,0
    for pt in z["points"]:
        windows = {w["t"]:w for w in pt["windows"]}
        for c in pt["credit"]:
            e = c["eligibility"]
            if e is not None:
                w = windows[c["onset"]]
                assert w["memory"]==digest_json(memory.state())
                key,d = model.read(*(np.array(w[k]) for k in ("x","q","prev","ref")))
                assert d.tolist()==w["drive"]
                assert memory.select(key,model.practice)==e
                assert w["ticks"]
                for j,v in enumerate(w["ticks"]):
                    assert c["onset"]+10+j==v["t"]<=c["t"]
                    if e["action"]==0:
                        expected = v["u"]
                    else:
                        s = np.array(v["s"])
                        expected = (np.r_[np.clip(d[j]-model.actor.gain@s,-.8,.8),0.].tolist()
                                    if j<10 else [0.]*6)
                        held += int(j>=10)
                    assert pt["actions"][v["t"]]==expected
                    ticks += 1
                actions.append(e["action"])
                changes.append(int(e["initial"][1]>=e["initial"][0])!=e["action"])
                paid.append(c["legal"])
            memory.update(e,c["legal"])
    assert memory.state()==z["end"]
    return np.array([len(actions),sum(actions),sum(changes),sum(paid),ticks,held],int)


def behavior(model,role):
    detail = np.stack([verify_choice(_read(T.path(role,i)),model,role) for i in range(24)])
    tags = ["decisions","drive","different_from_practice","wins","ticks","hold_ticks"]
    return dict(zip(tags,detail.sum(0).tolist()))


def gate(results):
    def beats(x,y):
        return x["median"]>y["median"] and x["total"]>y["total"]
    a,b,stock = [results[k] for k in ("carry","drive","stock")]
    return dict(carry=all(beats(a,d) for k,d in results.items() if k!="carry")
                and a["zeros"]<=2 and a["zeros"]<stock["zeros"],
                drive=beats(b,stock) and b["zeros"]<=stock["zeros"])


def report():
    p = T.check()
    with np.load(M.BANK) as data:
        model = M.Model(data)
    results = {}
    for role in ("stock",*M.ROLES):
        z = audit.study(role,p)
        if role!="stock":
            z["behavior"] = behavior(model,role)
            assert z["behavior"]["decisions"]==z["offers"]-z["updates"].get("unobserved",0)
        results[role] = z
        print(role,{k:z.get(k) for k in ("scores","total","median","zeros","best","answers","cpu","behavior")},flush=True)
    pairs = {role:audit.compare(results["carry"],z) for role,z in results.items() if role!="carry"}
    assert all(q["matched_first"]==24 for q in pairs.values())
    gates = gate(results)
    print(pairs,gates)
    _write(M.ROOT/"summary.json",dict(results=results,protocol=_hash(M.PLAN),audit=_hash(Path(__file__)),
                                       pairs=pairs,gates=gates))


if __name__=="__main__":
    with M.context():
        if sys.argv[1]=="report":
            report()
        else:
            assert sys.argv[1]=="witness"
            scores = [_read(T.path("carry",i))["returns"] for i in range(24)]
            W.verify(int(np.argmax(scores)))

"""Reconstruct every recall, credit assignment and streak denominator."""
from pathlib import Path
from statistics import median
import numpy as np

from . import tt622_continual_recall as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def check_reads(role):
    bank = C.library()
    reads = changed = no_memory = 0
    for i in range(24):
        z = _read(C.T.path(role,i))
        memory = C.Memory(role,z["start"])
        paid = 0
        for point in z["points"]:
            logs = {a["t"]:a for a in point["windows"]}
            for credit in point["credit"]:
                onset = credit["onset"]
                ids = credit["eligibility"]
                if not paid:
                    assert onset is None and ids is None
                if ids is not None:
                    w = logs[onset]
                    assert w["memory"]==digest_json(memory.state()) and onset+10<=credit["t"]
                    entries,examples = bank.read(*[np.array(w[k]) for k in ("x","q","ref")])
                    assert entries==w["entries"] and ids==w["ids"]==[str(int(bank.leg[j])) for j in entries]
                    target,weights = memory.read(examples,ids)
                    assert weights==w["weights"] and target.tolist()==w["target"]
                    reads += 1
                    changed += max(weights)>min(weights)
                elif paid:
                    no_memory += 1
                paid += int(credit["legal"])
                memory.update(ids,credit["legal"])
        assert paid==z["returns"] and memory.state()==z["end"]
    return dict(reads=reads,unequal=int(changed),skipped=no_memory)


def report():
    with C.context():
        p = C.T.check()
        results = {}
        for role in ("stock",*C.ROLES):
            d = C.audit.study(role,p)
            if role!="stock":
                d.update(check_reads(role))
                assert [(x>0) for x in d["scores"]]==[(x>0) for x in results["stock"]["scores"]]
            d["paid_median"] = median(x for x in d["scores"] if x>0)
            results[role] = d
            print(role,{k:d.get(k) for k in ("scores","total","median","paid_median","best","zeros","answers",
                                              "reads","unequal","skipped","cpu","updates")},flush=True)
        pairs = {r:C.audit.compare(results["carry"],v) for r,v in results.items() if r!="carry"}
        def wins(r,s):
            return all(results[r][k]>results[s][k] for k in ("total","paid_median"))
        above = [r for r in C.ROLES if wins(r,"stock")]
        advance = "carry" in above and all(wins("carry",s) for s in ("reset","frozen"))
        print(pairs,above,advance)
        _write(C.ROOT/"summary.json",dict(protocol=_hash(C.PLAN),audit=_hash(Path(__file__)),results=results,
                                          carry_vs=pairs,above=above,advance=advance))


if __name__=="__main__":
    report()

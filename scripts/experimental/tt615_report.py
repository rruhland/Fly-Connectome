"""Reconcile the prospective transfer panel and test the registered comparisons."""
from pathlib import Path
from statistics import median

from . import tt615_fresh_transfer as T
from .tt4_transfer_trial import _read, _write, _hash


def stats(scores):
    return dict(total=sum(scores),median=median(scores),zeros=scores.count(0),n=len(scores))


def check_deck(p):
    history = _read(T.T.PLAN)["deck"]
    d = p["deck"]
    assert not set(history["fingerprints"].values()).intersection(d["fingerprints"].values())
    assert len(set(d["fingerprints"].values()))==40
    for field in ("id","seed","reply_seed"):
        a = {x[field] for x in history["assessment"] if field in x}
        b = {x[field] for x in d["assessment"] if field in x}
        assert not a.intersection(b)
    assert p["start"]==_read(T.PRIOR)["end"]


def main():
    p = T.check()
    check_deck(p)
    with T.context():
        results = {role:T.audit.study(role,p) for role in T.ROLES}
    for role,d in results.items():
        for i,file in enumerate(d["files"]):
            z = _read(T.path(role,i))
            assert z["index"]==i and z["role"]==role and z["protocol"]==_hash(T.PLAN)
        d["first12"] = stats(d["scores"][:12])
        d["last12"] = stats(d["scores"][12:])
        d["by_delivery"] = {w:stats(d["scores"][i::2]) for i,w in enumerate(("compact","lateral"))}
        assert [c["exposure"] for c in p["deck"]["assessment"]]==["compact","lateral"]*12
        print(role,d["scores"],stats(d["scores"]),d["answers"],d["first12"],d["last12"])
    a = results["carry"]
    paired = {role:T.audit.compare(a,d) for role,d in results.items() if role!="carry"}
    def beats(x,y):
        return x["total"]>y["total"] and x["median"]>y["median"]
    gates = dict(accelerated=beats(a["first12"],results["cold"]["first12"]),
                 above_both=all(beats(a,results[r]) for r in ("frozen","stock")),
                 panel=a["median"]>=30 and a["zeros"]<=1,
                 candidate100=a["best"]>=100)
    out = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),results=results,carry_vs=paired,gates=gates)
    print(paired,gates)
    _write(T.ROOT/"summary.json",out)


if __name__=="__main__":
    main()

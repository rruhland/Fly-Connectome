"""Matched history, with separate gates for the first and second offers."""
from pathlib import Path

from . import tt620_late_transfer as T
from .tt4_transfer_trial import _read, _write, _hash


def score(rows):
    n = len(rows)
    saved = [r["i"] for r in rows if r["mean"] and not r["then"]]
    lost = [r["i"] for r in rows if r["then"] and not r["mean"]]
    return dict(n=n,then=sum(r["then"] for r in rows),mean=sum(r["mean"] for r in rows),saved=saved,lost=lost)


def report():
    p = T.check()
    rows = []
    for i,c in enumerate(p["cases"]):
        f = T.ROOT/f"trial-{i:02}.json.gz"
        z = _read(f)
        old = _read(T.prior.ROOT/f"trial-{i:02}.json.gz")
        v = z["grade"]
        assert z["protocol"]==_hash(T.PLAN) and z["i"]==i
        assert old["cut"]==z["cut"] and z["packet"] and len(z["ids"])==3
        assert v["commands"][:10]==old["roles"]["then"]["commands"][:10]
        assert v["observed"][:11]==old["roles"]["then"]["observed"][:11]
        assert old["roles"]["then"]["legal"]==c["legal"]
        rows.append(dict(i=i,id=c["id"],order=c["order"],then=c["legal"],mean=bool(v["legal"]),
                         cpu=v["cpu"]+z["prefix_s"],source=_hash(f)))
    all_rows = score(rows)
    groups = [score([x for x in rows if x["order"]==i]) for i in (0,1)]
    both = len(all_rows["saved"])>=4 and len(all_rows["lost"])<=1 and all(v["mean"]>=v["then"] for v in groups)
    opening = len(groups[0]["saved"])>=3 and not groups[0]["lost"]
    result = dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),rows=rows,all=all_rows,groups=groups,
                  both=both,opening=opening,cpu=sum(x["cpu"] for x in rows))
    print(all_rows,groups,both,opening,result["cpu"])
    _write(T.ROOT/"summary.json",result)


if __name__=="__main__":
    report()

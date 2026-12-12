"""Count native hard-case gains separately from retention and landing width."""
from . import tt668_native_crossover as N
from .tt4_transfer_trial import _read,_write,_hash
import numpy as np


def summarize(rows,hard):
    assert len(set(r["arrival"] for r in rows))==len(rows)
    stats = {}
    for prep in N.ROLES:
        for role in N.VALUES:
            d = [r["results"][prep][role] for r in rows]
            paid = [r["i"] for r,v in zip(rows,d,strict=True) if v["legal"]]
            landed = [abs(v["landing"][0]) for v in d if v["legal"]]
            solved = sorted(set(paid).intersection(hard))
            stats[prep+"_"+role] = dict(paid=len(paid),solved=solved,rest=len(paid)-len(solved),
                                         width=float(np.mean(landed)) if landed else None,
                                         missed=[r["i"] for r,v in zip(rows,d,strict=True) if not v["legal"]])
    g,s = stats["guide_target"],stats["stock_target"]
    gain = len(g["solved"])-len(s["solved"])
    return dict(stats=stats,hard_gain=gain,advance=len(g["solved"])>=3 and gain>=2 and g["rest"]>=49)


def main():
    p = N.check()
    files = sorted(N.ROOT.glob("trial-*.json.gz"))
    rows = [_read(f) for f in files]
    assert [r["j"] for r in rows]==list(range(59))
    assert all(r["protocol"]==_hash(N.PLAN) for r in rows)
    assert all(v["replayed"]==(r["i"] in p["hard"]) for r in rows for results in
               r["results"].values() for v in results.values())
    assert set(p["hard"]).issubset({r["i"] for r in rows})
    result = summarize(rows,p["hard"])
    print(result)
    _write(N.ROOT/"summary.json",dict(result,protocol=_hash(N.PLAN),files={f.name:_hash(f) for f in files},
        parents=len({r["parent"] for r in rows}),cpu=sum(r["cpu"] for r in rows)))


if __name__=="__main__":
    main()

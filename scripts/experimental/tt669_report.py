"""Native outcomes by source of preparation and finish."""
import numpy as np
from . import tt669_terminal_feedback as T
from .tt4_transfer_trial import _read,_write,_hash


def analyze(rows,old):
    original = np.array([v["results"]["stock"]["original"]["legal"] for v in old],bool)
    target = np.array([v["results"]["true_start"]["at10"] for v in rows])
    stats = {}
    for role in T.MOVES:
        results = [r["results"][role] for r in rows]
        ok = np.array([v["legal"] for v in results],bool)
        at10 = np.array([r["at10"] for r in results])
        widths = [abs(r["landing"][0]) for r in results if r["legal"]]
        stats[role] = dict(legal=int(ok.sum()),gains=int((ok&~original).sum()),losses=int((~ok&original).sum()),
            missed=[r["i"] for r,s in zip(rows,ok,strict=True) if not s],
            width=float(np.mean(widths)) if widths else None,
            joint_rms=float(np.sqrt(np.mean((at10[:,:5]-target[:,:5])**2))))
    a = stats["pupil"]
    advance = (a["legal"]>=53 and a["losses"]<=3 and a["width"]<=.15 and a["legal"]>stats["prior"]["legal"])
    gap = stats["true_start"]["legal"]-stats["true_end"]["legal"]
    return dict(stats=stats,advance=advance,gap=gap,
                bottleneck="preparation" if gap>=4 else "finish" if gap<=-4 else "undetermined")


def main():
    T.check()
    files = sorted(T.ROOT.glob("case-*.json.gz"))
    rows = [_read(f) for f in files]
    old = [_read(f) for f in sorted(T.N.ROOT.glob("trial-*.json.gz"))]
    assert [r["j"] for r in rows]==list(range(59))
    assert all(r["protocol"]==_hash(T.PLAN) and r["arrival"]==v["arrival"]
               for r,v in zip(rows,old,strict=True))
    assert not {g["id"] for g in _read(T.T.PLAN)["games"]}.intersection(
        c[k] for c in _read(T.O.PLAN)["cases"] for k in ("id","parent"))
    out = analyze(rows,old)
    print(out,flush=True)
    _write(T.ROOT/"summary.json",dict(out,protocol=_hash(T.PLAN),files={f.name:_hash(f) for f in files},
                                      cpu=sum(v["cpu"] for v in rows)))


if __name__=="__main__":
    main()

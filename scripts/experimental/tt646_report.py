"""Check physical action authority before fitting the proposed region constraints."""
from pathlib import Path
import numpy as np

from . import tt646_legal_region as T
from .tt4_transfer_trial import _read, _write, _hash


def boundaries(f):
    velocity,position = f[:,2:5],f[:,5:8]
    t = -position[:,1]/np.maximum(.6,.94*velocity[:,1])
    net = position[:,2]+velocity[:,2]*t-4.905*t*t
    landing,contact = T.D.prior.landing(f)
    return contact&(net>.9325)&(np.abs(landing[:,0])<.7625)&(landing[:,1]>0)&(landing[:,1]<1.37)


def report():
    T.check()
    rows,files = [],[]
    for i in range(4):
        f = T.ROOT/f"practice-{i}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN)
        rows.extend(z["rows"])
        files.append(_hash(f))
    rows.sort(key=lambda v:v["i"])
    assert [v["i"] for v in rows]==list(range(148))
    ok = np.stack([v["legal"] for v in rows])
    f = np.array([v["feedback"] for v in rows])
    original = ok[:,0]
    assert original.sum()==125
    estimated = boundaries(f[:,0])
    balanced = .5*(estimated[original].mean()+(~estimated[~original]).mean())
    saved = ~original&ok.any(1)
    lost = original&~ok.all(1)
    groups = {}
    for name,idx in (("original",original),("saved",saved),("unsolved",~ok.any(1))):
        a = f[idx,:,0]
        groups[name] = dict(n=len(a),over70=int(sum(a[:,0]>.07)),median=float(np.median(a[:,0])),
                            best_median=float(np.median(a.min(1))))
    advance = bool(2*saved.sum()>=(~original).sum() and balanced>=.85)
    print(groups,balanced,advance)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),files=files,
        groups=groups,lost=int(sum(lost)),predicted_paid=int(sum(estimated&original)),
        predicted_fault=int(sum(~estimated&~original)),balanced=float(balanced),advance=advance,
        cpu=sum(v["cpu"] for v in rows)))


if __name__=="__main__":
    report()

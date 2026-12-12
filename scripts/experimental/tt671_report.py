"""Measure movement support separately from achievable selection."""
import numpy as np
from . import tt671_movement_pairs as T
from .tt4_transfer_trial import _read,_write,_hash


def collect():
    T.check()
    rows,files = [], sorted(T.ROOT.glob("practice-*.json.gz"))
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(T.PLAN)
        rows.extend(v["rows"])
    rows.sort(key=lambda r:r["i"])
    assert [r["i"] for r in rows]==list(range(148))
    return rows,files


def summary(grades):
    legal = grades[:,:,:,1].astype(bool)
    high = legal & (grades[:,:,:,2]>=1.)
    stats = {}
    for k,m in (("legal",legal),("high",high)):
        any_pair = m.any((1,2))
        base = m[:,0,:].any(1)
        stats[k] = dict(single=int(m[:,0,0].sum()),preparations=int(m[:,:,0].any(1).sum()),
                        finishes=int(base.sum()),all=int(any_pair.sum()),gain=int((any_pair&~base).sum()),
                        by_pair=m.sum(0).tolist(),missed=np.where(~any_pair)[0].tolist())
    a = stats["legal"]
    return dict(stats=stats,advance=a["all"]>=145 and stats["high"]["all"]>=130 and a["gain"]>=4)


def main():
    rows,files = collect()
    base,_ = T.L.H.prior.collect()
    assert [v["arrival"] for v in rows]==[v["arrival"] for v in base]
    grades = np.array([v["grades"] for v in rows])
    assert grades.shape==(148,6,9,3)
    np.testing.assert_allclose(grades[:,0,0],[v["outcomes"][0] for v in base],atol=1.e-8,rtol=0)
    for f in sorted(T.R.ROOT.glob("study-*.json.gz")):
        for r in _read(f)["rows"]:
            np.testing.assert_allclose(grades[r["i"],1,0],r["out"]["prior"]["grade"],atol=1.e-8,rtol=0)
    result = summary(grades)
    print(result)
    _write(T.ROOT/"summary.json",dict(result,protocol=_hash(T.PLAN),files={f.name:_hash(f) for f in files},
                                      cpu=sum(v["cpu"] for v in rows)))


if __name__=="__main__":
    main()

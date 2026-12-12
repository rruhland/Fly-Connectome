"""Audit coverage and robustness of the newly acquired drive targets."""
from pathlib import Path
import numpy as np
from . import tt666_active_demonstrations as T
from .tt4_transfer_trial import _read,_write,_hash


def collect():
    T.check()
    files = [T.ROOT/f"lessons-{i}.json.gz" for i in range(4)]
    rows = []
    for f in files:
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN)
        rows.extend(z["rows"])
    rows.sort(key=lambda v:v["i"])
    assert [v["i"] for v in rows]==list(range(148))
    return rows,files


def summarize(grades,fast):
    legal = grades[:,:,1].astype(bool)
    high = grades[:,:,2]>=1.
    return dict(legal=int(sum(legal[:,0])),high=int(sum(high[:,0])),robust=int(sum(legal.all(1))),
                high_all=int(sum(high.all(1))),fast=int(sum(legal[fast,0])),
                slow=int(sum(legal[~fast,0])),average_placement=float(grades[legal[:,0],0,2].mean()))


def report():
    rows,files = collect()
    for r in rows:
        z = np.array(r["grades"])
        assert T.choose(z)==r["chosen"]
        np.testing.assert_array_equal(z[0],np.array(r["outcomes"])[r["ids"]])
    fast = np.array([abs(v["k"][3]*.88)>.5 for v in rows])
    assert fast.sum()==51
    a = np.array([r["grades"] for r in rows])
    b = a[np.arange(len(a)),:,[r["chosen"] for r in rows]]
    baseline = a[:,:,0]
    lost = int(sum(baseline[:,0,1]>b[:,0,1]))
    assert not lost and np.all(b[:,:,1].sum(1)>=baseline[:,:,1].sum(1))
    base,selected = [summarize(y,fast) for y in (baseline,b)]
    raw = np.array([r["outcomes"] for r in rows])
    frontier = {str(n):dict(legal=int(raw[:,:n,1].max(1).sum()),high=int(sum(raw[:,:n,2].max(1)>=1.)))
                for n in (17,33)}
    passed = (selected["legal"]>=144 and selected["high"]>=125 and not lost
              and selected["robust"]>=base["robust"]+10 and selected["fast"]>=base["fast"]+3)
    result = dict(base=base,selected=selected,frontier=frontier,advance=passed,lost=lost,
                  changed=sum(r["chosen"]!=0 for r in rows),cpu=sum(v["cpu"] for v in rows))
    print(result)
    _write(T.ROOT/"summary.json",dict(result,protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
                                      files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

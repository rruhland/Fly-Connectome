"""Count attainable shifts and gates before centering regression."""
from pathlib import Path
import numpy as np
from . import tt647_centering as T
from .tt4_transfer_trial import _read, _write, _hash


def report():
    T.check()
    rows,files = [],[]
    for i in range(4):
        f = T.ROOT/f"practice-{i}.json.gz"
        r = _read(f)
        assert r["protocol"]==_hash(T.PLAN)
        rows.extend(r["rows"])
        files.append(_hash(f))
    assert sorted(v["i"] for v in rows)==list(range(148))
    ok = np.array([r["legal"] for r in rows])
    missed = ~ok[:,0]
    assert missed.sum()==23
    distance = np.array([r["distance"] for r in rows])[missed]
    start = distance[:,0]
    best = distance.min(1)
    saved = int(ok[missed].any(1).sum())
    d = float(np.median(start)-np.median(best))
    out = dict(controls=ok.sum(0).tolist(),saved=saved,original_median=float(np.median(start)),
               minimum_median=float(np.median(best)),median_change=float(np.median(start-best)),
               files=files,cpu=sum(r["cpu"] for r in rows),advance=saved>=12 and d>=.01)
    print(out)
    _write(T.ROOT/"summary.json",dict(out,audit=_hash(Path(__file__)),protocol=_hash(T.PLAN)))


if __name__=="__main__":
    report()

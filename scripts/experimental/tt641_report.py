"""Summarize paired nominal learning curves with no repeated-arrival inflation."""
from pathlib import Path
import numpy as np
from . import tt641_experience as T
from .tt4_transfer_trial import _read, _write, _hash


def matrix(row,key):
    v = np.asarray(row[key])
    return np.column_stack([v[2:].reshape(len(T.SEEDS),-1),np.full(len(T.SEEDS),v[1])])


def describe(rows):
    ok = np.stack([matrix(v,"ok") for v in rows])
    loss = np.stack([matrix(v,"loss") for v in rows])
    err = np.stack([matrix(v,"rmse") for v in rows])
    return dict(n=len(rows),legal=ok.sum(0).tolist(),rates=ok.mean((0,1)).tolist(),
                error=err.mean((0,1)).tolist(),cost=np.clip(loss,-5.,10.).mean((0,1)).tolist(),
                gains=((~ok[:,:,:-1])&ok[:,:,1:]).sum(0).tolist(),
                losses=(ok[:,:,:-1]&~ok[:,:,1:]).sum(0).tolist())


def report():
    p = T.check()
    rows,files = [],[]
    cpu = setup = 0.
    for part in range(4):
        f = T.ROOT/f"fold-{part}.json.gz"
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN) and all(v["i"]%4==part for v in z["rows"])
        rows.extend(z["rows"])
        cpu += z["cpu"]
        setup += z["setup"]
        files.append(_hash(f))
    assert len(rows)==len({(v["game"],v["i"]) for v in rows})==250
    groups = [describe([v for v in rows if v["game"]==g["index"]]) for g in p["games"]]
    overall = describe(rows)
    largest = max(groups,key=lambda g:g["n"])
    advance = bool((np.diff(overall["rates"])[1:]>=.02-1e-10).all() and
                   (np.diff(largest["rates"])[1:]>=0).all())
    print(overall,largest,advance,cpu,setup)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),overall=overall,
        groups=groups,files=files,cpu=cpu,setup=setup,advance=advance))


if __name__=="__main__":
    report()

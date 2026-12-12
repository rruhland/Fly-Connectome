"""Select a direct starting controller on practice games only."""
from pathlib import Path
import numpy as np

from . import tt645_independent_finish as T
from .tt4_transfer_trial import _read, _write, _hash


def rows():
    records = []
    for i in range(4):
        f = T.ROOT/f"fold-{i}.json.gz"
        d = _read(f)
        assert d["protocol"]==_hash(T.PLAN)
        records.extend(d["rows"])
    return records


def summarize(records):
    ok = np.asarray([v["ok"] for v in records])
    cost = np.clip([v["loss"] for v in records],-5,10)
    physical = np.array([v["paid"] for v in records])
    return {role:dict(legal=int(ok[:,j].sum()),rate=float(ok[:,j].mean()),cost=float(cost[:,j].mean()),
                      saved=int((ok[:,j]&~ok[:,0]).sum()),lost=int((~ok[:,j]&ok[:,0]).sum()),
                      on_real_miss=int((ok[:,j]&~physical).sum()))
            for j,role in enumerate(T.ROLES)}


def report():
    T.check()
    data = rows()
    p = [v for v in data if v["mode"]=="practice"]
    stats = summarize(p)
    chosen = min(T.ROLES[1:],key=lambda k:(-stats[k]["legal"],stats[k]["cost"]))
    q = [v for v in data if v["mode"]=="transfer"]
    assert len(p)==148 and len(q)==178
    assert not {v["arrival"] for v in q}.intersection(v["arrival"] for v in p)
    target = summarize(q)
    advance = target[chosen]["rate"]>=target["recorded"]["rate"]-.05
    direct = target[chosen]["rate"]>=.95
    print(stats,target,chosen,advance,direct,flush=True)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),
          files=[_hash(T.ROOT/f"fold-{i}.json.gz") for i in range(4)],practice=stats,transfer=target,
          chosen=chosen,advance=advance,direct=direct,cpu=sum(v["cpu"] for v in data)))


if __name__=="__main__":
    report()

"""Check nominal end-to-end practice against TT669 native branches."""
from itertools import permutations
import numpy as np
from . import tt670_joint_rehearsal as T
from .tt4_transfer_trial import _read,_write,_hash


def counts(pred,truth):
    return dict(legal=int(truth.sum()),fault=int((~truth).sum()),hits=int((pred&truth).sum()),
                detected=int((~pred&~truth).sum()))


def report():
    T.check()
    rows = []
    files = sorted(T.ROOT.glob("study-*.json.gz"))
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(T.PLAN)
        rows.extend(v["rows"])
    rows.sort(key=lambda v:v["j"])
    assert [r["j"] for r in rows]==list(range(59))
    roles = T.L.MOVES
    real = [_read(T.L.ROOT/f"case-{j:02}.json.gz")["results"] for j in range(59)]
    truth = np.array([[r[role]["legal"] for role in roles] for r in real],bool)
    costs,pred,place = np.array([[r["out"][role]["grade"] for role in roles] for r in rows]).transpose(2,0,1)
    pred = pred.astype(bool)
    err = np.array([[np.subtract(r["out"][role]["q"],s[role]["at10"][:5]) for role in roles]
                    for r,s in zip(rows,real,strict=True)])
    pairs = [bool(costs[j,i]<costs[j,k]) for j,row in enumerate(truth)
             for i,k in permutations(range(4),2) if row[i] and not row[k]]
    stats = counts(pred,truth)
    by_role = {r:counts(pred[:,i],truth[:,i]) for i,r in enumerate(roles)}
    rms = float(np.sqrt(np.mean(err**2)))
    cpu = sum(r["cpu"] for r in rows)
    ratio = _read(T.L.ROOT/"summary.json")["cpu"]/cpu
    advance = (stats["hits"]>=.9*stats["legal"] and stats["detected"]>=.75*stats["fault"]
               and sum(pairs)>=.8*len(pairs) and rms<=.015 and ratio>=5)
    out = dict(advance=advance,stats=stats,by_role=by_role,correct=sum(pairs),pairs=len(pairs),
               rms=rms,cpu=cpu,ratio=ratio)
    print(out)
    _write(T.ROOT/"summary.json",dict(out,protocol=_hash(T.PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    report()

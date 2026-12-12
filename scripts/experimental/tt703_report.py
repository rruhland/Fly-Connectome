"""Audit both points in a paired TT703 handoff and group comparisons by physical root."""
from pathlib import Path
import numpy as np
from . import tt703_teacher_setup as T
from .tt4_transfer_trial import _read,_write,_hash

A,N = T.A,T.N


def measure(v,c):
    j = c["leg"]
    a = A.receipts.pair_result(v,j)
    assert a==v["target"] and a["incoming"]==c["arrival"]
    assert (a["next_legal"] is not None)==a["powered"]
    next_id,side,bounce = None,None,None
    if a["powered"]:
        d = v["placements"]["delivered"][j+1]
        next_id = A.receipts.arrival(v["events"],d)
        side = d["near_bounce"]["velocity"][0]
        bounce = d["near_bounce"]["location"][:2]
    # The initial feed can itself have a side +1 landing but earns no return.
    land = None
    if a["legal"]:
        hit = v["placements"]["delivered"][j]["near_contact"]["time"]
        land = next(e["location"][:2] for e in v["events"]
                    if e["kind"]=="legal_return" and e["side"]==1 and e["time"]>hit)
    return dict(legal=a["legal"],offered=a["powered"],won=a["won"],paid=a["next_legal"],
                next_id=next_id,side=side,bounce=bounce,landing=land)


def stats(rows):
    got = np.array([r["paid"] is True for r in rows])
    offered = [r for r in rows if r["offered"]]
    legal = [r for r in rows if r["legal"]]
    assert all(r["offered"] or r["won"] for r in legal)
    bounce = np.array([r["bounce"] for r in offered])
    return dict(current=len(legal),winners=sum(r["won"] for r in legal),replies=len(offered),
                failures=len(offered)-int(got.sum()),next_legal=int(got.sum()),
                lateral=float(np.mean([abs(r["side"]) for r in offered])),
                distinct=len({r["next_id"] for r in offered}),
                bounce_min=bounce.min(0).tolist(),bounce_max=bounce.max(0).tolist(),
                lanes=np.bincount(np.digitize(bounce[:,0],[-.075,.075]),minlength=3).tolist(),
                width=float(np.mean([abs(r["landing"][0]) for r in legal])),
                depth=float(np.mean([r["landing"][1] for r in legal])))


def paired(rows):
    paid = np.array([[v[k]["paid"] is True for k in ("stock","coach")] for v in rows])
    root = paid.reshape(-1,4,2).sum(1)
    delta = root[:,1]-root[:,0]
    lost = sum(not v["coach"]["legal"] for v in rows[::4])
    current = sum(v["coach"]["legal"] for v in rows)
    replies = sum(v["coach"]["offered"] for v in rows)
    better,worse = int(sum(delta>0)),int(sum(delta<0))
    advance = bool(delta.sum()>=10 and lost<=1 and better-worse>=6 and replies>=.99*current)
    return dict(delta=delta.tolist(),net=int(delta.sum()),improved=better,worse=worse,current_lost=lost,
                gain=int(sum(paid[:,1]&~paid[:,0])),loss=int(sum(paid[:,0]&~paid[:,1])),advance=advance)


def report():
    p = T.check()
    rows,files = [],{}
    cpu = np.zeros(3)
    for c in p["cases"]:
        f = T.ROOT/f'prefix-{c["index"]:02}.json'
        start = _read(f)
        assert start["protocol"]==_hash(T.PLAN)
        files[f.name] = _hash(f)
        cpu[:2] += [start["cpu"],start["parity"]]
        for j,seed in enumerate(c["futures"]):
            path = T.file(c,j)
            z = _read(path)
            files[path.name] = _hash(path)
            assert z["protocol"]==_hash(T.PLAN) and not z["unresolved"] and not z["cap"]
            old = _read(N.file(c,"stock",j))
            assert z["cut"]==old["cut"]==start["cut"] and z["seed"]==old["seed"]==seed
            assert z["actual_suffix"][:len(start["commands"])]==start["commands"]
            a,b = measure(old,c),measure(z,c)
            contact = z["placements"]["delivered"][c["leg"]]["near_contact"]
            if j==0:
                ref,hit = b,contact
            else:
                assert b["legal"]==ref["legal"] and b["landing"]==ref["landing"] and contact==hit
            rows.append(dict(i=c["index"],j=j,stock=a,coach=b))
            cpu[2] += z["cpu_s"]
    assert len(rows)==128
    result = dict(paired(rows),cpu=cpu.tolist(),**{k:stats([v[k] for v in rows]) for k in ("stock","coach")})
    assert result["stock"]["failures"]==22
    _write(T.ROOT/"summary.json",dict(result,files=files,rows=rows,protocol=_hash(T.PLAN),audit=_hash(Path(__file__))))
    print(result)


if __name__=="__main__":
    report()

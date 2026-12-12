"""Complete registered TT695 cases and count every departure from exact physical identity."""
import sys
from unittest.mock import patch
from pathlib import Path
import numpy as np
from . import tt695_outbound_stance as T
from .tt4_transfer_trial import _hash,_read,_write

N,A = T.N,T.A


def complete(part):
    p = T.check()
    A.S.C.worker([part])
    for c in p["held"][part::4]:
        with patch.object(A.S.M.C.core,"draw",A.DRAW),A.S.C.NEAR.local.partner.enabled([]),patch.object(N,"HORIZON",1):
            s = A.snapshot(c)
            assert s is not None
            for i,seed in enumerate(c["futures"]):
                base = _read(N.file(c,"stock",i))
                for role in (("stock",*T.ROLES) if i==0 else T.ROLES):
                    path = T.ROOT/f'branch-{c["index"]:02}-{role}-{i}.json.gz'
                    if path.exists():
                        assert _read(path)["protocol"]==_hash(T.PLAN)
                        continue
                    source = s if role=="stock" else dict(s,pupil=T.Wait(s["pupil"],p["stances"][role]))
                    v = N.branch(c,"stock",seed,source)
                    N.verify(c,"stock",v,base)
                    assert not v["unresolved"] and v["target"]["next_legal"] is not None
                    if role=="stock":
                        assert v["actual_suffix"]==base["actual_suffix"][:len(v["actual_suffix"])]
                        assert v["events"]==base["events"][:len(v["events"])]
                    matched = T.receipt(v,c["leg"]+1)==T.receipt(base,c["leg"]+1)
                    _write(path,dict(v,stance=role,protocol=_hash(T.PLAN),prefix=s["prefix_s"],audit=_hash(Path(__file__))))
                    print(c["index"],i,role,v["target"]["next_legal"],matched,flush=True)


def delta(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max(delta(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return max(delta(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,(int,float)):
        return abs(a-b)
    assert a==b
    return 0.


def evidence(v,j):
    d = v["placements"]["delivered"][j]
    t = d["far_contact"]["time"]
    s = next(e for e in v["events"] if e["kind"]=="separation" and e.get("collider")=="rival_racket" and e["time"]>=t)
    return [d["far_contact"],s,d["near_bounce"]]


def report():
    p = T.check()
    rows,files = [],{}
    cpu,prefix = 0.,0.
    for c in p["held"]:
        j = c["leg"]+1
        for i in range(4):
            base = _read(N.file(c,"stock",i))
            offer = T.receipt(base,j)
            row = dict(game=c["index"],index=i,offer=offer,base=base["target"]["next_legal"])
            orig = base["public_suffix"]
            clocks0 = T.clocks(orig)
            for role in (("stock",*T.ROLES) if i==0 else T.ROLES):
                path = T.ROOT/f'branch-{c["index"]:02}-{role}-{i}.json.gz'
                v = _read(path)
                assert v["protocol"]==_hash(T.PLAN) and v.get("audit",_hash(Path(__file__)))==_hash(Path(__file__))
                N.verify(c,"stock",v,base)
                files[path.name] = _hash(path)
                cpu += v["cpu_s"]
                if role=="stock":
                    prefix += v["prefix"]
                    assert T.receipt(v,j)==offer
                    continue
                view = v["public_suffix"]
                tt = T.clocks(view)
                diff = [float(np.linalg.norm(np.subtract(view[t]["q"][:5],orig[u]["q"][:5])))
                        for t,u in zip(tt,clocks0,strict=True)]
                assert diff[0]==0.
                observed = T.receipt(v,j)
                row[role] = dict(legal=v["target"]["next_legal"],gap=diff[1:],
                    clock_shift=np.subtract(tt,clocks0).tolist(),same=observed==offer,actual=observed,
                    maximum=delta(evidence(v,j),evidence(base,j)))
            rows.append(row)
    assert len(rows)==36
    stats = {}
    for role in T.ROLES:
        same = [r for r in rows if r[role]["same"]]
        stats[role] = dict(legal=sum(r[role]["legal"] for r in rows),exact=len(same),
            maximum=max(r[role]["maximum"] for r in rows),
            matched_gains=sum(not r["base"] and r[role]["legal"] for r in same),
            matched_losses=sum(r["base"] and not r[role]["legal"] for r in same),
            medians=np.median([r[role]["gap"] for r in rows],0).tolist(),
            by_game=[sum(r[role]["legal"] for r in rows if r["game"]==c["index"]) for c in p["held"]])
    info = dict(stats=stats,advance=False,base=sum(r["base"] for r in rows),
                unique=len({r["offer"] for r in rows}),cpu=cpu,prefix=prefix)
    assert any(v["exact"]<36 for v in stats.values())
    print(info)
    _write(T.ROOT/"audit.json",dict(info,files=files,protocol=_hash(T.PLAN),rows=rows,audit=_hash(Path(__file__))))


if __name__=="__main__":
    report() if sys.argv[1]=="report" else complete(int(sys.argv[1]))

"""Assess isolated second-stroke coaching and independently verify the changed signed tapes."""
from pathlib import Path
from time import process_time
import sys
from . import tt704_next_coach as M
from .tt4_transfer_trial import _read,_write,_hash

T,V,S = M.T,M.V,M.S


def count(rows):
    faults = [r for r in rows if not r["stock"]]
    paid = [r for r in rows if r["stock"]]
    saved = sum(r["current"] for r in faults)
    lost = sum(not r["current"] for r in paid)
    return dict(faults=len(faults),saved=saved,controls=len(paid),lost=lost,
                saved_previous=sum(r["previous"] is True for r in faults),
                kept_previous=sum(r["previous"] is True for r in paid),
                only_current=sum(r["current"] and r["previous"] is False for r in faults),
                only_previous=sum(not r["current"] and r["previous"] is True for r in faults),
                advance=saved>=18 and lost<=1)


def report():
    p,cases = M.check()
    previous = T.ROOT/"summary.json"
    summary = _read(previous)
    assert summary["protocol"]==_hash(T.PLAN)
    follow = {(v["i"],v["j"]):v for v in summary["rows"]}
    files,rows = {},[]
    cpu = 0.
    for r in p["rows"]:
        path = M.dest(r)
        z = _read(path)
        assert z["protocol"]==_hash(M.PLAN)
        files[path.name] = _hash(path)
        i,j = r["i"],r["j"]
        leg = cases[i]["leg"]+1
        assert (z["i"],z["j"])==(i,j)
        assert z["target"]==M.A.receipts.pair_result(z,leg)
        assert z["target"]["incoming"]==r["arrival"]==follow[i,j]["stock"]["next_id"]
        assert z["stock"]==r["stock"]==follow[i,j]["stock"]["paid"]
        rows.append(dict(r,previous=follow[i,j]["coach"]["paid"],current=z["target"]["legal"]))
        cpu += z["cpu"]
    assert len(rows)==37 and len(set(r["i"] for r in rows))==15
    result = dict(count(rows),cpu=cpu)
    print(result)
    _write(M.ROOT/"summary.json",dict(result,previous=_hash(previous),audit=_hash(Path(__file__)),
                                      protocol=_hash(M.PLAN),rows=rows,files=files))


def verify(part):
    _,cases = M.check()
    summary = M.ROOT/"summary.json"
    z = _read(summary)
    assert z["protocol"]==_hash(M.PLAN) and z["audit"]==_hash(Path(__file__))
    ready = _read(S.C.NEAR.source.PLAN)["ready"]
    start = process_time()
    proofs = []
    with S.C.speed.fast_court(),V.W.court(ready) as (a,cad):
        for r in [r for r in z["rows"] if r["current"]!=r["stock"]][part::4]:
            f = M.dest(r)
            assert z["files"][f.name]==_hash(f)
            proofs.append(dict(V.proof(a,cad,cases[r["i"]],r["j"],_read(f)),file=f.name))
            print(f.name,flush=True)
    _write(M.ROOT/f"signed-{part}.json",dict(proofs=proofs,cpu=process_time()-start,summary=_hash(summary)))


def signed():
    summary = M.ROOT/"summary.json"
    files = [M.ROOT/f"signed-{i}.json" for i in range(4)]
    runs = [_read(f) for f in files]
    assert all(z["summary"]==_hash(summary) for z in runs)
    proofs = [v for z in runs for v in z["proofs"]]
    need = [M.dest(r).name for r in _read(summary)["rows"] if r["current"]!=r["stock"]]
    assert sorted(v["file"] for v in proofs)==sorted(need)
    result = dict(reissued=len(need),controls=sum(v["controls"] for v in proofs),cpu=sum(z["cpu"] for z in runs))
    print(result)
    _write(M.ROOT/"signed.json",dict(result,summary=_hash(summary),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    cmd = sys.argv[1]
    if cmd in ("signed","report"):
        globals()[cmd]()
    else:
        verify(int(cmd))

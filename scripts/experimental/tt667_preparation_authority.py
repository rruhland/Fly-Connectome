"""Can changing the earlier posture recover missing late control authority on the very same sight?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt666_report as prior
from .tt4_transfer_trial import _read, _write, _hash

T = prior.T
old = T.T.B.T
ROOT = Path("artifacts/tt667_preparation_authority")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    rows,files = prior.collect()
    result = T.ROOT/"summary.json"
    assert not _read(result)["advance"]
    paired = old.check()
    indices = {v["arrival"]:i for i,v in enumerate(paired["cases"])}
    pairs = {str(r["i"]):indices[r["arrival"]] for r in rows if r["arrival"] in indices}
    missing = [r["i"] for r in rows if not r["grades"][0][r["chosen"]][1]]
    assert len(pairs)==59 and len(missing)==5 and all(str(i) in pairs for i in missing)
    files.extend([Path(__file__),Path(T.__file__),result,T.PLAN,old.PLAN,old.ROOT/"summary.json",
                  *sorted(old.ROOT.glob("case-*.json.gz"))])
    _write(PLAN,dict(pairs=pairs,missing=missing,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Diagnostic only after failed late acquisition. Use 59 TT652 cases with two different native "
               "preparations and identical optical inputs. Warm the same training evaluator with the recorded "
               "alternative public encoder and reference history. Repeat TT666 with the identical first 17 "
               "drives and seed. Also compare the newly developed second-round candidates. Grade both "
               "acquisitions on their own starting posture only. No action selection for deployment.",
        gate="Prioritize learning the state at handoff if the guide enables at least three of the five "
             "unresolved shots, with at most two other nominal losses in these 59. Compare initial "
             "acquisition groups independently to separate adaptive changes from body effects."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def substitute(row,z):
    h = row["history"][:T.D.T.WINDOW+1]
    before = h[:-11]
    a,b = z["history"]["stock"],z["history"]["guide"]
    assert row["case"]["arrival"]==z["arrival"]
    assert len(a)==len(b)==11
    for actual,s,g in zip(h[-11:],a,b,strict=True):
        assert actual["x"]==s["x"]==g["x"]
        assert actual["q"]==s["q"] and actual["ref"]==s["ref"]
    return dict(row,history=before+b)


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    rows,_ = prior.collect()
    f = ROOT/f"lessons-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.T.Policy()
    stride = T.D.prior.limits()[0]
    T.F.compiled()
    out = []
    with T.D.E.grade_environment() as grader:
        for i,r in enumerate(T.D.prior.records("practice")):
            j = p["pairs"].get(str(i))
            if j is None or j%4!=part:
                continue
            alt = _read(old.ROOT/f"case-{j:02}.json.gz")
            start = process_time()
            v = T.practice(grader,actor,substitute(r,alt),stride,i)
            assert rows[i]["original"]==v["original"] and v["k"]==rows[i]["k"]
            out.append(dict(v,j=j,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=out))
    print(part,len(out),flush=True)


def report():
    p = check()
    stock,_ = prior.collect()
    files = [ROOT/f"lessons-{i}.json.gz" for i in range(4)]
    changed = []
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(PLAN)
        changed.extend(v["rows"])
    assert sorted(v["j"] for v in changed)==list(range(59))
    base = [stock[v["i"]] for v in changed]
    def success(listing,stage):
        if stage=="chosen":
            return np.array([v["grades"][0][v["chosen"]][1] for v in listing],dtype=bool)
        return np.array([np.any(np.array(v["outcomes"])[:stage,1]) for v in listing])
    stats = {}
    for stage in (1,17,33,"chosen"):
        x,y = [success(v,stage) for v in (base,changed)]
        stats[str(stage)] = dict(stock=int(x.sum()),guide=int(y.sum()),
            saved=[r["i"] for r,b in zip(changed,~x&y,strict=True) if b],
            lost=[r["i"] for r,b in zip(changed,x&~y,strict=True) if b])
    selected = stats["chosen"]
    assert sorted(selected["saved"]+[
        v["i"] for v,b in zip(changed,~success(base,"chosen")&~success(changed,"chosen"),strict=True) if b
    ])==p["missing"]
    advance = len(selected["saved"])>=3 and len(selected["lost"])<=2
    out = dict(stats=stats,advance=advance,cpu=sum(r["cpu"] for r in changed))
    print(out)
    _write(ROOT/"summary.json",dict(out,protocol=_hash(PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","report","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
    elif v=="report":
        report()
    else:
        run(int(v))

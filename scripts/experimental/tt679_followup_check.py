"""Calibrate the new archive on actual actions and check its coverage of separate student offers."""
from pathlib import Path
from time import process_time
import sys,os
import numpy as np
from scipy.spatial import cKDTree

from . import tt678_followup_bank as B, tt666_active_demonstrations as F
from .tt4_transfer_trial import _read,_write,_hash

D,T = B.D,F.T
ROOT = Path("artifacts/tt679_followup_check")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    B.check()
    p = _read(B.ROOT/"summary.json")
    assert p["advance"] and p["bank"]==_hash(B.BANK)
    files = [Path(__file__),Path(B.__file__),B.ROOT/"summary.json",B.BANK,B.PLAN,T.MODEL,
             Path(F.__file__),Path(D.T.fast.__file__),D.T.PLAN,
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="On all TT678 subsequent offers compare the isolated nominal model with actual referee "
               "results given the signed commands from +10. Check sensitivity separately on lateral "
               "shots. Also estimate the number of receipts and good setups attainable with the TT655 "
               "direct skill. Contrast distance to the nearest TT678 or TT476 optical vector on actual "
               "TT568 and TT571 public approaches. No teacher or label from these arms is yet used for "
               "learning. TT655 body prior may include earlier movements of these same parents. Treat "
               "this bank as training data only. No transfer claim.",
        gate="Use for student-state teaching if balanced label accuracy >=85% overall and on lateral "
             "and the nearest new sight is closer than the nearest of 960 TT476 on >=60% of the "
             "lateral cases in both TT643 panels. Always treat the native results as authoritative."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"grades-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.Policy()
    limits = D.prior.limits()
    F.F.compiled()
    rows = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(_read(B.BANK)["rows"]):
            if i%4!=part:
                continue
            start = process_time()
            k,q,ref = D.packet(r)
            h = r["history"]
            prev = np.array(h[D.T.WINDOW-1]["q"])
            D.T.fast.load_state(grader,h,D.T.WINDOW)
            path = D.T.fast.nominal.goals(ref,np.array(r["actions"]),*limits)
            loss,ok,_,scores,_ = grader.trial([path],long=True)
            place = float(scores[0,7]-abs(scores[0,6])) if ok[0] else 0.
            drive = actor.opt.predict(k[:6])[-50:]
            direct = F.grade(grader,drive[None],actor.gain,q,prev,ref,limits[0])[0]
            rows.append(dict(i=i,k=k[:6].tolist(),actual=r["case"]["paid"],lateral=abs(h[24]["x"][3])>.5,
                             grade=[float(loss[0]),bool(ok[0]),place],direct=direct.tolist(),cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(len(rows))


def labels(rows):
    y = np.array([v["actual"] for v in rows],bool)
    z,d = [np.array([v[k] for v in rows]) for k in ("grade","direct")]
    good = z[:,1].astype(bool)
    return dict(n=len(y),paid=int(y.sum()),hits=int(good[y].sum()),rejected=int((~good[~y]).sum()),
                balanced=float(.5*(good[y].mean()+(~good[~y]).mean())),replay=int(good.sum()),
                replay_high=int((z[:,2]>=1.).sum()),direct=int(d[:,1].sum()),direct_high=int((d[:,2]>=1.).sum()))


def compare(x,old,new):
    a,b = old.query(x)[0],new.query(x)[0]
    return dict(n=len(a),closer=int(sum(b<a)),fraction=float((b<a).mean()),
                prior=float(np.median(a)),new=float(np.median(b)))


def report():
    check()
    files = sorted(ROOT.glob("grades-*.json.gz"))
    rows = []
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(PLAN)
        rows.extend(v["rows"])
    rows.sort(key=lambda v:v["i"])
    assert [v["i"] for v in rows]==list(range(620))
    stats = dict(all=labels(rows),lateral=labels([v for v in rows if v["lateral"]]))
    with np.load(T.MODEL) as z:
        old = cKDTree(z["x"][:,:6])
    new = cKDTree(np.array([v["k"] for v in rows]))
    coverage = {}
    arrivals = {r["case"]["arrival"] for r in _read(B.BANK)["rows"]}
    for mode in ("practice","transfer"):
        current = list(D.prior.records(mode))
        assert arrivals.isdisjoint({r["case"]["arrival"] for r in current})
        x = np.stack([D.packet(v)[0][:6] for v in current])
        lateral = [abs(v["history"][24]["x"][3])>.5 for v in current]
        coverage[mode] = dict(all=compare(x,old,new),lateral=compare(x[lateral],old,new))
    advance = all(v["balanced"]>=.85 for v in stats.values()) and all(v["lateral"]["fraction"]>=.6 for v in coverage.values())
    result = dict(stats=stats,coverage=coverage,advance=advance,cpu=sum(v["cpu"] for v in rows))
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),files={f.name:_hash(f) for f in files}))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg in ("design","report"):
        dict(design=design,report=report)[arg]()
    else:
        run(int(arg))

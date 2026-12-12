"""Distinguish action, short observation history and residual model errors."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from . import tt648_native_finish as T
from .tt4_transfer_trial import _read, _write, _hash

D,A,S = T.D,T.A,T.S
N = D.T.fast.nominal
ROOT = Path("artifacts/tt649_forecast_gap")
PLAN = ROOT/"protocol.json"
ROLES = ("forecast","prior","stock")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = T.check()
    data = T.ROOT/"summary.json"
    assert _read(T.ROOT/"signed.json")["summary"]==_hash(data)
    files = [Path(__file__),Path(N.__file__),Path(D.T.fast.__file__),T.PLAN,data,T.ROOT/"signed.json",
             *sorted(T.ROOT.glob("*-prior.json.gz"))]
    _write(PLAN,dict(cases=p["cases"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="At each of the 24 TT648 +10 decisions, score the proposed movement and both actual native "
               "command tapes from a public 24-tick reconstruction and a complete online optical reconstruction. "
               "Compare predicted legal returns and cost ordering between policies whose actual outcomes differed. "
               "Keep the arm choice and all commands fixed. Only the training evaluator sees future commands.",
        gate="Call the suffix a main contributor only if the actual prior commands repair at least two of three "
             "forecast errors. Pursue full-history reconstruction if it halves the combined number of errors "
             "for the two actual tapes and gets at least five of six changed cost orderings correct."))


def full(coach,c,r):
    src = A.grade_record(c["origin"],c["point"])
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(src["shot"],card=src["card"])
    a.partner.reset(seed=src["card"]["seed"])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)["ready"])
    coach.begin()
    t0 = r["cut"]["t"]
    with patch.object(S.M.C.core,"draw",A.DRAW), S.C.NEAR.local.partner.enabled([]):
        for t in range(t0+11):
            q = a.joints.copy()
            _,x,_,_,_ = eye.step(t,wide,q)
            coach.engine.observe(t,eye.base.eye,q,ref.copy())
            if t>=t0-14:
                v = r["history"][t-t0+14]
                assert q.tolist()==v["q"] and ref.tolist()==v["ref"]
                assert (x.tolist() if x is not None else None)==v["x"]
            if t==t0+10:
                break
            u = np.asarray(src["actions"][t])
            if t>=t0:
                assert u.tolist()==r["actual_suffix"][t-t0]
            _,_,done,cap,_ = a.exchange(u,S.MP.FAR_COMMAND)
            assert not done and not cap
            ref = np.clip(ref+stride*u,lo,hi)
    assert coach.engine.sync()
    coach.in_rank,coach.metrics,coach.decision_tick = False,{},coach.engine.tick


def evaluate(coach,c,expected):
    start = process_time()
    r = _read(T.ROOT/f'{c["id"]}-prior.json.gz')
    b = _read(T.history.ROOT/f'{c["id"]}-stock.json.gz')
    assert b["actual_suffix"][:10]==r["actual_suffix"][:10]
    _,q,ref = D.packet(r)
    limits = D.prior.limits()
    paths = [D.achievable(np.array(r["targets"])-q[:5],q,ref,limits)]
    paths += [N.goals(ref,np.array(z["actual_suffix"][10:31]),*limits) for z in (r,b)]
    differences = np.flatnonzero(np.max(np.abs(paths[0]-paths[1]),axis=1)>1.e-9)
    row = dict(id=c["id"],prior=r["target"]["legal"],stock=b["target"]["legal"],
               difference=int(differences[0]+10) if len(differences) else None,
               contacts=[e["step"]-r["cut"]["t"] for e in r["events"] if e["kind"]=="contact"
                         and 10<=e["step"]-r["cut"]["t"]<=30])
    for mode in ("short","full"):
        if mode=="short":
            D.T.fast.load_state(coach,r["history"],D.T.WINDOW)
        else:
            full(coach,c,r)
        loss,ok,_,_,_ = coach.trial(paths,long=True)
        assert np.isfinite(loss).all()
        row[mode] = {k:dict(loss=float(a),legal=bool(y)) for k,a,y in zip(ROLES,loss,ok,strict=True)}
    assert row["short"]["forecast"]["legal"]==expected["estimated"]
    np.testing.assert_allclose(row["short"]["forecast"]["loss"],expected["loss"],atol=1.e-9,rtol=0)
    return dict(row,cpu=process_time()-start)


def run(part):
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    expected = {v["id"]:v for v in _read(T.ROOT/"summary.json")["rows"]}
    with S.C.speed.fast_court():
        N.mentor.worker([part],"teacher")
        for c in p["cases"][part::4]:
            f = ROOT/f'{c["id"]}.json'
            if not f.exists():
                _write(f,dict(evaluate(N.mentor.TEACHER,c,expected[c["id"]]),protocol=_hash(PLAN)))
            assert _read(f)["protocol"]==_hash(PLAN)
            print(c["id"],flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))

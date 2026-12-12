"""Measure controllable legal margins around a fully specified direct motor response."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt645_independent_finish as D
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt646_legal_region")
PLAN = ROOT/"protocol.json"
RADIUS = .24
N = D.N
T = D.T
ROLES = ("original","region","single","center","distance")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    D.check()
    previous = D.ROOT/"summary.json"
    s = _read(previous)
    assert s["advance"] and s["chosen"]=="prior"
    paths = [Path(__file__),Path(D.__file__),Path(D.prior.__file__),D.PLAN,previous,
             D.E.fit.MODEL,*sorted(D.ROOT.glob("fold-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="At public cue plus ten use TT645 prior, with independent joint-rate corrections on ticks 0–1 "
               "and 2–3 of the ten-tick movement. Continue the remaining predicted rates then hold. Measure "
               "each signed effect on ball-to-paddle center separation and approximate legal net and landing "
               "boundaries in a public-initialized nominal body. No future targets or commands. Fit one linear "
               "readout by soft constraints and small effort, compared with one constant phase, centering all "
               "landings, and correcting only excessive paddle-center distance. Direct feedback only at deployment.",
        gate="Require at least half of the 23 practice nominal faults to have an actual improvement among "
             "the 20 interventions. Require >=85 percent balanced classification by projected flight boundaries "
             "on the 148 unaltered motions before fitting. On TT571 require >=6 net nominal gains, <=4 lost, "
             "reduced frequency of separation >70 mm and higher nominal returns than one phase and centering. "
             "If distance alone reaches the gain and retention gate and matches or beats region, prefer it. "
             "Require live native validation before considering streaks."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    D.check()
    return p


def experiments():
    return np.vstack([np.zeros(10),np.eye(10),-np.eye(10)]).reshape(-1,2,5)


def motor(path,ref,changes,limits):
    stride,lo,hi = limits
    rates = np.diff(np.vstack([ref,path[:N]]),axis=0)/stride
    u = np.tile(rates,(len(changes),1,1))
    u[:,:4,:5] += RADIUS*np.repeat(changes,2,axis=1)
    goals = []
    for sent in np.clip(u,-.8,.8).transpose(1,0,2):
        ref = np.clip(ref+stride*sent,lo,hi)
        goals.append(ref)
    return np.stack(goals+[ref]*(21-N),axis=1)


def grade(grader,row,basis,limits,changes):
    k,q,ref = D.packet(row)
    path = D.achievable(basis.read(k,"prior"),q,ref,limits)
    paths = motor(path,ref,changes,limits)
    np.testing.assert_allclose(path,paths[0],rtol=0.,atol=1.e-12)
    T.fast.load_state(grader,row["history"],T.WINDOW)
    loss,legal,_,_,feedback = grader.trial(paths,long=True)
    assert np.isfinite(loss).all() and np.isfinite(feedback).all()
    return dict(k=k.tolist(),loss=loss.tolist(),legal=legal.tolist(),feedback=feedback.tolist())


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    basis = D.Basis()
    limits = D.prior.limits()
    saved = _read(D.ROOT/f"fold-{part}.json.gz")
    control = {v["i"]:v for v in saved["rows"] if v["mode"]=="practice"}
    rows = []
    with D.E.grade_environment() as grader:
        for i,row in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            v = grade(grader,row,basis,limits,experiments())
            assert v["legal"][0]==control[i]["ok"][1]
            rows.append(dict(v,i=i,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))

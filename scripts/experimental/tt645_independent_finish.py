"""Evaluate a direct complete finish from a single public packet on the student's own approaches."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt644_effect_learning as prior
from .tt4_transfer_trial import _read, _write, _hash

T,E = prior.T, prior.E
ROOT = Path("artifacts/tt645_independent_finish")
PLAN = ROOT/"protocol.json"
N = E.T.N
MODEL = ROOT/"basis.npz"
ROLES = ("recorded","prior","self","joint")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    prior.check()
    assert _read(T.ROOT/"summary.json")["advance"]
    x,y,group = [],[],[]
    for s in prior.records("practice"):
        h = s["history"]
        q = np.array(h[T.WINDOW]["q"][:5])
        traj = np.array([v["ref"][:5] for v in h[T.WINDOW+1:T.WINDOW+1+N]])
        assert len(traj)==N
        x.append(prior.skill_key(s))
        y.append(traj-q)
        group.append(s["case"]["parent"])
    np.savez_compressed(MODEL,x=x,y=y,group=group)
    paths = [Path(__file__),Path(prior.__file__),Path(E.__file__),Path(E.T.J.__file__),E.fit.MODEL,
             prior.PLAN,prior.ROOT/"summary.json",MODEL,T.ROOT/"summary.json"]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="At the cue plus ten in uninterrupted student games forecast one ten-reference movement from "
               "only the public packet. Apply direct actuator limits and hold the achieved reference after ten. "
               "No future command or target except in the retrospective baseline. Prior uses 960 earlier TT476 "
               "movements, self uses all TT568 actions with current release group omitted in practice, joint "
               "uses both sources together. No new examples or teacher selection. All nominal grades.",
        gate="Choose the highest TT568 predicted return count among prior, self and joint, breaking ties by "
             "lower clipped cost. If within five points of recorded baseline on TT571, test it as the starting "
             "policy for outcome-based movement learning with full control over the graded commands. Require "
             "at least 95 percent nominal on TT571 to consider a full native run without further learning."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    prior.check()
    return p


class Basis:
    def __init__(self):
        with np.load(E.fit.MODEL) as z:
            self.px,self.py = z["x"],z["y"]
        with np.load(MODEL) as z:
            self.x,self.y,self.groups = z["x"],z["y"],z["group"]
        self.expert = E.T.J.Prior(self.px,self.py)
        self.models = {}

    def read(self,k,role,omit=None):
        if role=="prior":
            return self.expert.predict(k).reshape(N,5)
        if (role,omit) not in self.models:
            take = self.groups!=omit if omit is not None else np.ones(len(self.x),dtype=bool)
            x,y = self.x[take],self.y[take]
            assert len(x)>=80
            if role=="joint":
                x,y = np.vstack([self.px,x]),np.vstack([self.py,y])
            elif role!="self":
                raise KeyError(role)
            self.models[role,omit] = E.T.J.Prior(x,y)
        return self.models[role,omit].predict(k).reshape(N,5)


def achievable(displacements,q,ref,limits):
    stride,lo,hi = limits
    out = []
    for v in displacements:
        target = np.clip(q[:5]+v,lo[:5],hi[:5])
        u = np.r_[np.clip((target-ref[:5])/stride[:5],-.8,.8),0.]
        ref = np.clip(ref+stride*u,lo,hi)
        out.append(ref)
    return np.array(out+[ref]*(21-len(out)))


def packet(row):
    v = row["history"][T.WINDOW]
    return prior.skill_key(row),np.array(v["q"]),np.array(v["ref"])


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"fold-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    basis = Basis()
    limits = prior.limits()
    rows = []
    with E.grade_environment() as grader:
        for mode in ("practice","transfer"):
            for i,row in enumerate(prior.records(mode)):
                if i%4!=part:
                    continue
                start = process_time()
                k,q,ref = packet(row)
                omit = row["case"]["parent"] if mode=="practice" else None
                paths = [T.fast.nominal.goals(ref,np.array(row["actions"]),*limits)]
                for role in ROLES[1:]:
                    paths.append(achievable(basis.read(k,role,omit),q,ref,limits))
                T.fast.load_state(grader,row["history"],T.WINDOW)
                loss,ok,_,_,feedback = grader.trial(np.array(paths),long=True)
                assert bool(ok[0])==row["grade"]["ok"][0] and np.isfinite(loss).all()
                rows.append(dict(mode=mode,i=i,arrival=row["case"]["arrival"],paid=row["case"]["paid"],
                       parent=row["case"]["parent"],ok=ok.tolist(),loss=loss.tolist(),
                       feedback=feedback.tolist(),cpu=process_time()-start))
    _write(f,dict(rows=rows,protocol=_hash(PLAN)))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    arg = ap.parse_args().mode
    design() if arg=="design" else run(int(arg))

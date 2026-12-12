"""Alternate repairing an actual policy miss with learning one-sided motor constraints."""
import os,sys
from pathlib import Path
from time import process_time
from multiprocessing import get_context
from contextlib import ExitStack
from multiprocessing.util import Finalize

import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

from . import tt679_followup_check as C
from .tt4_transfer_trial import _read,_write,_hash

D,T,F = C.D,C.T,C.F
ROOT = Path("artifacts/tt696_guided_constraints")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"policy.npz"
SEED = 696
REG = .12
ROLES = ("base","first","vector","guided")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    C.check()
    files = [Path(__file__),Path(F.__file__),Path(F.F.__file__),F.F.CPP,C.PLAN,C.B.BANK,T.MODEL,
             T.PLAN,D.T.PLAN,Path(D.E.T.J.__file__),*sorted(C.ROOT.glob("grades-*.json.gz")),
             *[D.T.path(g) for g in _read(D.T.PLAN)["games"]]]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Rehearse the current TT655-based movement on all 620 archived pupil observations. "
               "When a movement fails, first restore the most recent success if available. Otherwise "
               "probe six opposing pairs around the actual policy in the local teacher covariance. "
               "For a successful repair try three shorter steps and keep the shortest legal one. "
               "Teach only the component along the repair direction, requiring at least 90% progress "
               "from the failing action toward the legal one. Solve a soft-margin kernel problem "
               "after the batch and re-evaluate the resulting policy. Keep earlier constraints, "
               "including those from spoiled successes. Repeat three times. Compare with fitting "
               "the whole repair vector using the same examples and regularization, the first "
               "round of constraints and TT655. Decisions use public optical and arm inputs only. "
               "Teaching and grading are isolated training comparisons. Some TT678 training parents "
               "contributed to the TT655 body fit. TT568 and TT571 have separate parents.",
        gate="Stop before TT568 unless the final guided policy beats the initial 510/620 by >=20 "
             "and beats the first update. On TT568 require >=5 net gains and <=3 losses vs base and "
             "more legal than both learned controls. Only if passed repeat the same gate on TT571 "
             "prior to native testing. No new games or online qualification."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())


def feature(k):
    return np.r_[k[:6],.4*k[6:]]


def kernel(x,y):
    return np.exp(-.5*cdist(x,y,metric="sqeuclidean")/1.4**2)


def fit(gram,lessons):
    ids = np.array([v[0] for v in lessons],int)
    before = np.stack([v[1] for v in lessons])
    target = np.stack([v[2] for v in lessons])
    delta = target-before
    size = np.linalg.norm(delta,axis=1)
    assert min(size)>1.e-10
    directions = delta/size[:,None]
    threshold = np.sum(directions*before,axis=1)+.9*size
    # Dual of regularized squared hinge loss, with one multiplier per correction.
    k = gram[np.ix_(ids,ids)]
    eye = REG*np.eye(len(k))
    mat = k*(directions@directions.T)+eye
    l = np.linalg.cholesky(mat)
    weights,_ = nnls(l.T,np.linalg.solve(l,threshold),maxiter=20*len(ids))
    assert np.min(mat@weights-threshold)>-1.e-6
    result = np.zeros((2,len(gram),target.shape[1]))
    np.add.at(result[0],ids,directions*weights[:,None])
    np.add.at(result[1],ids,np.linalg.solve(k+eye,before+.9*delta))
    return result


def setup():
    global actor,stride,g
    from multiprocessing import current_process
    os.sched_setaffinity(0,{(current_process()._identity[-1]-1)%4})
    actor,stride = T.Policy(),D.prior.limits()[0]
    F.F.compiled()
    stack = ExitStack()
    g = stack.enter_context(D.E.grade_environment())
    Finalize(None,stack.close,exitpriority=1)


def trial(args):
    i,epoch,r,changes,saved = args
    start = process_time()
    k,q,ref = D.packet(r)
    h = r["history"]
    prev = np.array(h[23]["q"])
    D.T.fast.load_state(g,h,24)
    base,factors = F.prior(actor.opt,k[:6])
    def score(offsets):
        return F.grade(g,base+offsets,actor.gain,q,prev,ref,stride)
    grades = score(changes)
    rec = dict(i=i,grades=grades.tolist(),trials=len(changes))
    if epoch<3 and not grades[0,1]:
        x = changes[0]
        if saved is None:
            rng = np.random.default_rng([SEED,i,epoch])
            v = .65*rng.normal(size=(6,len(factors)))@factors
            choices = x+np.vstack([v,-v])
            y = score(choices)
            rec.update(probes=y.tolist(),trials=rec["trials"]+len(y))
            valid = np.flatnonzero(y[:,1])
            if len(valid):
                idx = valid[np.argmin(np.linalg.norm(choices[valid]-x,axis=1))]
                saved = choices[idx]
                rec["probe"] = int(idx)
        else:
            rec["restoration"] = True
        if saved is not None and np.linalg.norm(saved-x)>1.e-10:
            choices = x+np.array([.35,.60,.85])[:,None]*(saved-x)
            y = score(choices)
            idx = np.flatnonzero(np.r_[y[:,1],1.])[0]
            chosen = choices[idx] if idx<3 else saved
            rec.update(line=y.tolist(),trials=rec["trials"]+3,target=chosen.tolist())
    return dict(rec,cpu=process_time()-start)


def summary(y):
    ok = y[:,:,1].astype(bool)
    return dict(legal=ok.sum(0).tolist(),high=((y[:,:,2]>=1.)&ok).sum(0).tolist(),
                gain=(ok&~ok[:,:1]).sum(0).tolist(),loss=(~ok&ok[:,:1]).sum(0).tolist())


def evaluate(pool,rows,x,models):
    k = np.stack([feature(D.packet(r)[0]) for r in rows])
    changes = np.einsum("ij,rjl->irl",kernel(k,x),models)
    jobs = [(i,3,r,changes[i],None) for i,r in enumerate(rows)]
    return pool.map(trial,jobs,chunksize=4)


def write(name,rows):
    f = ROOT/f"{name}.json.gz"
    _write(f,dict(rows=rows,protocol=_hash(PLAN)))
    return dict(file=f.name,digest=_hash(f),cpu=sum(v["cpu"] for v in rows),trials=sum(v["trials"] for v in rows))


def run():
    check()
    rows = _read(C.B.BANK)["rows"]
    prior = {v["i"]:v for f in sorted(C.ROOT.glob("grades-*.json.gz")) for v in _read(f)["rows"]}
    x = np.stack([feature(D.packet(r)[0]) for r in rows])
    gram = kernel(x,x)
    lessons,stages,panels = [],[],{}
    current = np.zeros((len(rows),50))
    zero = current.copy()
    saved = [None]*len(rows)
    with get_context("spawn").Pool(4,initializer=setup) as pool:
        for epoch in range(3):
            out = pool.map(trial,[(i,epoch,r,current[i:i+1],saved[i]) for i,r in enumerate(rows)],chunksize=3)
            start = process_time()
            for i,v in enumerate(out):
                assert v["i"]==i
                if not epoch:
                    np.testing.assert_allclose(v["grades"][0],prior[i]["direct"],rtol=0,atol=1.e-7)
                if v["grades"][0][1]:
                    saved[i] = current[i].copy()
                elif "target" in v:
                    saved[i] = np.array(v["target"])
                    lessons.append((i,current[i].copy(),saved[i]))
            full,vector = fit(gram,lessons)
            if not epoch:
                first = full.copy()
            current = gram@full
            update = process_time()-start
            stage = dict(write(f"round-{epoch}",out),fit=update,lessons=len(lessons),
                        wins=sum(int(v["grades"][0][1]) for v in out),
                        restore=sum("restoration" in v for v in out),covered=sum(v is not None for v in saved))
            stages.append(stage)
            print(stage,flush=True)
        models = np.stack([zero,first,vector,full])
        np.savez_compressed(MODEL,x=x,models=models)
        for mode in ("train","practice","transfer"):
            test = rows if mode=="train" else list(D.prior.records(mode))
            if mode!="train":
                assert not set(r["case"]["parent"] for r in test).intersection(v["case"]["parent"] for v in rows)
            z = evaluate(pool,test,x,models)
            y = np.array([v["grades"] for v in z])
            s = summary(y)
            b,once,control,final = s["legal"]
            if mode=="train":
                assert b==510 and once==stages[1]["wins"]
                passed = final>=b+20 and final>once
            else:
                passed = final>=b+5 and s["loss"][3]<=3 and final>max(once,control)
            panels[mode] = dict(write(mode,z),stats=s,advance=passed)
            print(mode,panels[mode],flush=True)
            if not passed:
                break
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),roles=ROLES,
          stages=stages,panels=panels,advance=panels.get("transfer",{}).get("advance",False)))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()

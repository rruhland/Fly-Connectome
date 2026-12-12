"""Can active practice at two nearby sights teach a response between them?"""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os

import numpy as np
from scipy.stats import qmc

from . import tt648_native_finish as native
from .tt4_transfer_trial import _read, _write, _hash

D = native.D
ROOT = Path("artifacts/tt650_paired_inputs")
PLAN = ROOT/"protocol.json"
THRESHOLD = 2.65
SCALE = np.array([.16,.31,.12,.88,.7,1.35])
ROLES = ("prior","unchanged","mean","response","reverse")


def influence(p,k):
    d,ids = p.tree.query(k,k=80)
    z = np.column_stack([np.ones(len(ids)),p.x[ids]-k])
    w = 1./np.maximum(d,.12)**2
    g = z.T*(w/w.sum())
    a = np.linalg.solve(g@z+np.diag(np.r_[0.,np.full(len(k),.025)]),g)[0]
    np.testing.assert_allclose(a@p.y[ids],p.predict(k),atol=1.e-10,rtol=0.)
    return float(np.abs(a).sum()), k-a@p.x[ids]


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    native.check()
    p = D.Basis().expert
    files = [Path(__file__),D.PLAN,native.PLAN,D.ROOT/"summary.json",native.ROOT/"summary.json",
             Path(D.T.fast.__file__),Path(D.E.__file__),Path(D.E.T.J.__file__),D.E.fit.MODEL]
    roster = {}
    for mode in ("practice","transfer","native"):
        if mode=="native":
            paths = [native.ROOT/f'{c["id"]}-prior.json.gz' for c in _read(native.PLAN)["cases"]]
            files.extend(paths)
            records = map(_read,paths)
        else:
            records = D.prior.records(mode)
        roster[mode] = []
        for i,r in enumerate(records):
            size,rho = influence(p,D.packet(r)[0])
            roster[mode].append(dict(i=i,size=size,hard=size>THRESHOLD,residual=rho.tolist()))
    _write(PLAN,dict(roster=roster,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Exploratory prior influence split at 2.65 suggested after inspecting TT568 and TT571. "
               "For every high-influence TT568 case create two training sights by adding and subtracting the "
               "unexplained optical vector at +10. Limit predicted displacement at 110 ms to 6 cm and "
               "respect ball height above the table. Hold encoder history fixed. The training teacher tries "
               "the direct motion plus 32 simultaneous two-phase rate changes at each sight. Select the cheapest "
               "legal option or lowest cost fallback. Between the two selected rate sequences learn a linear "
               "response. Evaluate at unseen half shifts and the original observation. Compare to frozen "
               "midpoint, reversed response, original unchanged motor tape and fresh direct inference at each "
               "new sight. No center or half-shift labels in the training rule. Isolated nominal model only.",
        gate="At least 4 additional legal half shifts out of 118 compared with both the frozen midpoint and "
             "the recomputed prior and beat reversed response. At least 4 net gains over prior on 59 centers "
             "with <=4 losses to prioritize testing across bodies. Check both gates before scaling."))
    print({k:sum(r["hard"] for r in v) for k,v in roster.items()})


def shift(x,rho):
    v = rho[:6]*SCALE
    cap = .06/max(1.e-9,np.linalg.norm(v[:3]+.11*v[3:]))
    height = max(0.,x[2]-.781)/max(1.e-9,abs(v[2]))
    return v*min(1.,cap,height)


def rates(p,k,q,ref,limits):
    path = D.achievable(p.predict(k).reshape(D.N,5),q,ref,limits)
    return np.diff(np.vstack([ref,path[:D.N]]),axis=0)/limits[0]


def options(prior,i):
    delta = qmc.Sobol(10,scramble=True,seed=65000+i).random_base2(5).reshape(32,2,5)-.5
    u = np.tile(prior,(33,1,1))
    u[1:,:6,:5] += np.repeat(delta,3,axis=1)
    return np.clip(u,-.8,.8)


def lesson(coach,expert,row,case,limits):
    start = process_time()
    k,q,ref = D.packet(row)
    x = np.array(row["history"][D.T.WINDOW]["x"])
    delta = shift(x,np.array(case["residual"]))
    def read(t):
        h = row["history"][:D.T.WINDOW+1]
        h[-1] = dict(h[-1],x=(x+t*delta).tolist())
        return h,rates(expert,D.prior.skill_key(dict(history=h)),q,ref,limits)
    def grade(h,commands):
        D.T.fast.load_state(coach,h,D.T.WINDOW)
        paths = [D.T.fast.nominal.goals(ref,u,*limits) for u in commands]
        loss,legal,_,_,_ = coach.trial(paths,long=True)
        assert np.isfinite(loss).all()
        return loss,legal
    train = []
    chosen = []
    for t in (-1.,1.):
        h,base = read(t)
        cmds = options(base,case["i"])
        loss,ok = grade(h,cmds)
        j = int(np.lexsort((loss,~ok))[0])
        chosen.append(cmds[j])
        train.append(dict(legal=ok.tolist(),cost=loss.tolist(),pick=j))
    mean = (chosen[0]+chosen[1])/2
    slope = (chosen[1]-chosen[0])/2
    fixed = read(0.)[1]
    test = []
    for t in (-.5,.5,0.):
        h,base = read(t)
        loss,ok = grade(h,[base,fixed,mean,mean+t*slope,mean-t*slope])
        test.append(dict(t=t,legal=ok.tolist(),cost=loss.tolist()))
    return dict(i=case["i"],delta=delta.tolist(),parent=row["case"]["parent"],train=train,test=test,
                mean=mean.tolist(),slope=slope.tolist(),cpu=process_time()-start)


def run(part):
    os.sched_setaffinity(0,{part})
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    cases = [v for v in p["roster"]["practice"] if v["hard"]]
    expert = D.Basis().expert
    limits = D.prior.limits()
    rows = list(D.prior.records("practice"))
    with D.E.grade_environment() as grader:
        for c in cases[part::4]:
            f = ROOT/f'lesson-{c["i"]}.json.gz'
            if not f.exists():
                _write(f,dict(lesson(grader,expert,rows[c["i"]],c,limits),protocol=_hash(PLAN)))
            assert _read(f)["protocol"]==_hash(PLAN)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))

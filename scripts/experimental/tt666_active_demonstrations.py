"""Collect corrective teaching drives at learner-induced arrivals with correlated movement variation."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import numpy as np

from . import tt665_placement_learning as credit
from .tt4_transfer_trial import _read, _write, _hash

F,T,D = credit.F,credit.T,credit.D
ROOT = Path("artifacts/tt666_active_demonstrations")
PLAN = ROOT/"protocol.json"
SEED = 66671
N = 16
FINALISTS = 5
# Fixed training-only offsets from TT38's existing public-sensor uncertainty check.
OFFSET = np.array([.0018,-.0023,.0028,.023,.043,.073])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    credit.check()
    files = [Path(__file__),Path(F.__file__),Path(F.P.__file__),T.MODEL,T.PLAN,credit.PLAN,
             credit.ROOT/"summary.json",*sorted(credit.ROOT.glob("probes-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Train on the pupil's 148 TT568 approaches at cue +10. Compute the local covariance of "
               "full 10x5 feedback-drive residuals around the 80 nearby TT476 demonstrations. Try eight "
               "opposite pairs, then 16 new movements around the best four after adapting the covariance. "
               "Check the unmodified pupil and four finalists under both TT38 ball estimate perturbations. "
               "Keep winning corrective movements only if the central score is legal and total legal count "
               "does not regress across the three cases. Prefer more legal, then more setups >=1m, then "
               "lower capped trajectory cost. Preserve original on close ties. No live trials or selection.",
        gate="Require >=144/148 legal and >=125/148 high placements on the nominal sights, and at least "
             "ten more robust triples than baseline without losing any nominal success. Require a net "
             "gain of at least three on the 51 fast lateral shots. Then test whether chosen drives survive "
             "native reissue and teach arrivals omitted by release. Otherwise stop this acquisition."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def prior(bank,k):
    d,i = bank.tree.query(k,k=80)
    z = np.column_stack([np.ones(len(i)),bank.x[i]-k])
    w = 1./np.maximum(d,.12)**2
    w /= w.sum()
    a = z.T*w
    y = bank.y[i,-50:]
    coeff = np.linalg.solve(a@z+np.diag(np.r_[0.,np.full(len(k),.025)]),a@y)
    factors = (y-z@coeff)*np.sqrt(w[:,None])
    return coeff[0],factors


def propose(base,factors,rng):
    noise = rng.normal(size=(N//2,len(factors)))@factors
    return base+.68*np.vstack([noise,-noise])


def rank(loss,ok,place):
    # Place legal candidates first. A missed paddle still receives a finite cost for refinement.
    return np.where(ok,np.clip(loss,-5.,5.)-2.*np.minimum(1.27,place),10.+np.minimum(loss,50.))


def refine(base,drives,cost,factors,rng):
    elite = drives[np.argsort(cost)[:4]]
    center = elite.mean(0)
    noise = .45*rng.normal(size=(N//2,4))@(elite-center)+.36*rng.normal(size=(N//2,len(factors)))@factors
    return np.vstack([center,(center+base)/2,center+noise[:-1],center-noise[:-1]])


def grade(grader,drives,gain,q,prev,ref,stride):
    sim = grader.engine.predict
    original = sim.trajectories
    labels = []
    def observe(*a,**kw):
        z = original(*a,**kw)
        labels.append(z[1])
        return z
    with patch.object(sim,"trajectories",observe):
        loss,ok,_,_ = F.score(grader,drives.reshape(-1,10,5),gain,q,prev,ref,stride)
    s, = labels
    place = np.where(ok,s[:,7]-abs(s[:,6]),0.)
    return np.column_stack([loss,ok,place])


def choose(grades):
    loss,ok,place = grades.transpose(2,0,1)
    count = ok.sum(0)
    high = (place>=1.).sum(0)
    quality = rank(loss,ok,place).clip(-8.,13.).mean(0)
    quality[0] -= .15
    valid = (ok[0]>0)&(count>=count[0])
    valid[0] = True
    return int(np.lexsort((quality,-high,-count,-ok[0],~valid))[0])


def practice(grader,actor,row,stride,i):
    rng = np.random.default_rng(SEED+i)
    k,q,ref = D.packet(row)
    h = row["history"]
    prev = np.array(h[D.T.WINDOW-1]["q"])
    base,factors = prior(actor.opt,k[:6])
    np.testing.assert_allclose(base,actor.opt.predict(k[:6])[-50:],rtol=0,atol=1.e-10)
    D.T.fast.load_state(grader,h,D.T.WINDOW)
    def trial(y):
        return grade(grader,y,actor.gain,q,prev,ref,stride)
    first = np.vstack([base,propose(base,factors,rng)])
    a = trial(first)
    second = refine(base,first,rank(*a.T),factors,rng)
    b = trial(second)
    drives = np.vstack([first,second])
    outcomes = np.vstack([a,b])
    ids = np.r_[0,1+np.argsort(rank(*outcomes[1:].T))[:FINALISTS-1]]
    finalists = drives[ids]
    grades = [outcomes[ids]]
    # Vary the independent training model only. Keep actor input and movement fixed.
    twin = grader.engine.twin
    ball,vel = twin.ball.copy(),twin.velocity.copy()
    spin = twin.data.qvel[twin._ball_dof+3:twin._ball_dof+6]
    prior_spin = spin.copy()
    try:
        for sign in (-1.,1.):
            twin.ball[:] = ball+sign*OFFSET[:3]
            twin.velocity[:] = vel+sign*OFFSET[3:]
            spin[:] = prior_spin+[16.+17.*sign,0.,0.]
            grades.append(trial(finalists))
    finally:
        twin.ball[:],twin.velocity[:],spin[:] = ball,vel,prior_spin
    grades = np.array(grades)
    idx = choose(grades)
    return dict(i=i,parent=row["case"]["parent"],k=k[:6].tolist(),arrival=row["case"]["arrival"],
                outcomes=outcomes.tolist(),ids=ids.tolist(),grades=grades.tolist(),chosen=idx,
                original=base.tolist(),target=finalists[idx].tolist())


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"lessons-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = T.Policy()
    F.compiled()
    stride = D.prior.limits()[0]
    old = {r["i"]:r for r in _read(credit.ROOT/f"probes-{part}.json.gz")["rows"]}
    rows = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            v = practice(grader,actor,r,stride,i)
            assert bool(v["outcomes"][0][1])==old[i]["legal"][0]
            np.testing.assert_allclose(v["outcomes"][0][2],old[i]["placement"][0],atol=1.e-8,rtol=0.)
            rows.append(dict(v,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=rows))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    design() if v=="design" else run(int(v))

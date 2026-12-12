"""Fit a shared direct adjustment from paired landing effects, then test on held unassisted approaches."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os

import numpy as np

from . import tt644_effect_learning as T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = T.ROOT
FIT = ROOT/"fit.json"
MODEL = ROOT/"policy.npz"
ROLES = ("context","constant","shuffled")
RIDGE = .07


def feature(k):
    # Bounded activations with comparable total leverage for bias and context.
    return np.r_[1.,np.tanh(k)/np.sqrt(len(k))]


def equations(f,effect,residual):
    # X maps the vectorized motor coefficients to the two local flight changes.
    x = np.kron(effect,f[None])
    stabilizer = .10*np.kron(np.eye(5),f[None])
    return x.T@x+stabilizer.T@stabilizer,x.T@residual


def train(features,effects,residuals):
    n = 5*features.shape[1]
    a,b = RIDGE*np.eye(n),np.zeros(n)
    for f,m,e in zip(features,effects,residuals,strict=True):
        h,y = equations(f,m,e)
        a += h
        b += y
    return np.linalg.solve(a,b).reshape(5,-1)


def adjust(k,data,role):
    f = feature(k-data["center"])
    if role=="constant":
        f = f[:1]
    delta = data[role]@f
    return T.RADIUS*delta/max(1.,np.linalg.norm(delta))


def fit():
    T.check()
    if FIT.exists():
        raise FileExistsError(FIT)
    files = [Path(__file__),T.PLAN]
    rows = []
    for i in range(4):
        f = ROOT/f"practice-{i}.json.gz"
        files.append(f)
        z = _read(f)
        assert z["protocol"]==_hash(T.PLAN)
        rows.extend(z["samples"])
    rows.sort(key=lambda r:r["i"])
    assert [r["i"] for r in rows]==list(range(len(rows)))
    k = np.array([v["key"] for v in rows])
    center = np.median(k,axis=0)
    features = np.array([feature(x-center) for x in k])
    paid = np.array([v["case"]["paid"] for v in rows])
    position,exits,effect = map(np.stack,zip(*[T.responses(v["feedback"]) for v in rows]))
    goal = np.median(position[paid&exits],axis=0)
    # Protect paid movements, including nominal false alarms. Keep them in the
    # quadratic term so moving an already successful flight carries a penalty.
    residuals = np.clip(goal-position,-.8,.8)
    residuals[paid | ~exits] = 0.
    start = process_time()
    context = train(features,effect,residuals)
    constant = train(features[:,:1],effect,residuals)
    shuffled = train(features,np.random.default_rng(T.SEED).permutation(effect),residuals)
    np.savez_compressed(MODEL,center=center,context=context,constant=constant,shuffled=shuffled,goal=goal)
    fit_cpu = process_time()-start
    files.append(MODEL)
    meta = dict(n=len(rows),goal=goal.tolist(),paid=int(paid.sum()),no_exit=int(sum(~exits)),
                fault_no_exit=int(sum(~exits&~paid)),fit_cpu=fit_cpu,cpu=sum(z["cpu"] for z in rows),
                method="Accumulate normal equations mapping bounded public features to motor changes in units of "
                       "one practice perturbation. Approximate change of projected landing by the measured signed "
                       "contrasts on this approach. For observed successes aim for no change, for a failed departure "
                       "aim for the median of successes within 0.8 m per axis. Missing exit provides no corrective target. "
                       "Clip motor vector length at one practice radius. Shuffled permutes effect matrices by row.",
                pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(FIT,meta)
    print({k:v for k,v in meta.items() if k not in ("pins","method")},flush=True)


def check():
    p = _read(FIT)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    T.check()
    return p


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"transfer-{part}.json.gz"
    if f.exists():
        assert _read(f)["fit"]==_hash(FIT)
        return
    with np.load(MODEL) as z:
        data = dict(z)
    samples = []
    rails = T.limits()
    with T.E.grade_environment() as grader:
        for i,row in enumerate(T.records("transfer")):
            if i%4!=part:
                continue
            start = process_time()
            k = T.skill_key(row)
            changes = np.vstack([np.zeros(5),*[adjust(k,data,r) for r in ROLES]])
            v = T.observe(grader,row,changes,rails)
            samples.append(dict(v,i=i,cpu=process_time()-start,case=row["case"],change=changes.tolist()))
    _write(f,dict(fit=_hash(FIT),samples=samples))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["fit","0","1","2","3"])
    arg = ap.parse_args().mode
    fit() if arg=="fit" else run(int(arg))

"""Is the elbow setpoint causal in the same-flight body swap?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt687_crossover as C, tt670_joint_rehearsal as R
from .tt4_transfer_trial import _read,_write,_hash

L,T,D,F = C.L,C.T,C.D,C.F
ROOT = Path("artifacts/tt690_elbow_handoff")
PLAN = ROOT/"protocol.json"
AXIS = 2


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.check()
    assert _read(C.ROOT/"summary.json")["results"]==_hash(C.ROOT/"outcomes.npz")
    with np.load(C.ROOT/"outcomes.npz") as z:
        win = z["scores"][:,0,0,1,1].astype(bool)
    pairs = [v for v,b in zip(p["pairs"],win,strict=True) if b]
    assert len(pairs)==103
    files = [Path(__file__),Path(C.__file__),Path(R.__file__),C.PLAN,C.ROOT/"outcomes.npz",C.A,L.A.C.B.BANK,
             T.MODEL,T.PLAN,F.F.CPP]
    _write(PLAN,dict(pairs=pairs,control=np.random.default_rng(690).permutation(len(pairs)).tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Astra observed 27/53 lost vs 9/50 kept-group losses above vs below median elbow "
               "reference difference in TT687. For the 103 original A successes reissue the B arm "
               "preparation using bounded increments from recorded references. Preserve all other "
               "commands and compare an elbow ramp from +5 to A's reference at +10 against the "
               "original and a random permutation of A references. Apply the TT686 A drive to A's "
               "optical ball estimate. The supplied A setpoint and mixed conditions are diagnostic.",
        gate="Require >=95% identical original labels to TT687, median reference mismatch at most "
             "half the original, >=9 gains, <=3 losses against the reissued baseline and more "
             "legal than shuffled. If any fail, stop this intervention before setpoint learning."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def control(h,target,stride):
    u = np.diff(np.stack([r["ref"] for r in h[14:25]]),axis=0)/stride
    assert abs(u).max()<=.800001
    def apply(i,x,q,prev,ref):
        v = u[i].copy()
        if i>=5 and target is not None:
            v[AXIS] = np.clip((target-ref[AXIS])/stride[AXIS]/(10-i),-.8,.8)
        return v
    return apply


def trial(g,actor,mem,limits,src,dst,perm):
    h = dst["history"][:25]
    y = np.array(src["history"][24]["x"])
    k = L.V.L.key(y)
    d = actor.opt.predict(k)[-50:]+mem.delta(k)
    target = src["history"][24]["ref"][AXIS]
    shuffled = perm["history"][24]["ref"][AXIS]
    out = []
    for goal in (None,target,shuffled):
        body = R.prepare(g,h,limits,control(h,goal,limits[0]))
        twin = g.engine.twin
        twin.ball[:],twin.velocity[:] = y[:3],y[3:]
        grade = L.grade(g,actor,body,limits[0],[d])[0]
        out.append(dict(legal=bool(grade[1]),error=abs(float(body[2][AXIS]-target)),
                        q_error=abs(float(body[0][AXIS]-src["history"][24]["q"][AXIS]))))
    return out


def run():
    p = check()
    F.F.compiled()
    mem,actor,limits = C.restore(),T.Policy(),D.prior.limits()
    rows = _read(L.A.C.B.BANK)["rows"]
    with np.load(C.ROOT/"outcomes.npz") as z:
        mask = z["scores"][:,0,0,1,1].astype(bool)
        base = z["scores"][mask,1,0,1,1].astype(bool)
    out = []
    with D.E.grade_environment() as g:
        start = process_time()
        for (i,j,_),idx in zip(p["pairs"],p["control"],strict=True):
            out.append(trial(g,actor,mem,limits,rows[i],rows[j],rows[p["pairs"][idx][0]]))
        cpu = process_time()-start
    ok,e,q = [np.array([[v[k] for v in r] for r in out]) for k in ("legal","error","q_error")]
    same = float(np.mean(base==ok[:,0]))
    e,q = np.median(e,0),np.median(q,0)
    scores = C.comparison(ok)
    advance = bool(same>=.95 and e[1]<=.5*e[0] and scores["gain"][1]>=9 and scores["loss"][1]<=3
                   and scores["legal"][1]>scores["legal"][2])
    result = dict(advance=advance,same=same,median=e.tolist(),q=q.tolist(),scores=scores,cpu=cpu)
    print(result)
    _write(ROOT/"summary.json",dict(result,protocol=_hash(PLAN),rows=out))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()

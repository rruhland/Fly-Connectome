"""Acquire a complete table of preparatory and finishing actions on a shared movement basis."""
from pathlib import Path
import os,sys
from time import process_time

import numpy as np
from . import tt670_joint_rehearsal as R, tt660_flight_transfer as donors
from .tt4_transfer_trial import _read,_write,_hash

L,D,T,F = R.L,R.D,R.T,R.F
ROOT = Path("artifacts/tt671_movement_pairs")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"directions.npz"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    R.check()
    assert _read(R.ROOT/"summary.json")["advance"]
    files = [Path(__file__),R.PLAN,R.ROOT/"summary.json",L.BANK,donors.BANK,donors.ROOT/"fit.json",
             T.PLAN,T.ROOT/"summary.json",Path(D.E.T.J.__file__),Path(T.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Across all 148 TT568 approaches try six preparations crossed with nine finishes. "
               "Preparations are the recorded pupil, the TT669 prior and +/- one SD along each of "
               "the two largest shared early residual modes. Compute both five-control early drives "
               "at their proper optical clocks. For each posture try TT655 plus +/- one SD on the "
               "first four late residual modes. Estimate modes by SVD of 960 paid teacher strokes "
               "after predicting each from the other TT476 games. Keep each sign common across "
               "arrivals for subsequent reinforcement learning. Measure complete expected-reward "
               "tables in TT670, including every failure. This is a training capacity test only.",
        gate="Only learn the two decisions if the joint hindsight bound gives >=145/148 legal, "
             ">=130 legal with predicted setup >=1 m and >=4 additional legal options over stock "
             "preparation with its own best finish. Otherwise retire these movement choices. "
             "No TT571 transfer or native claim based on this bound."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def axes(errors,n):
    _,s,v = np.linalg.svd(errors-errors.mean(0),full_matrices=False)
    # Canonicalize signs to keep index semantics when LAPACK implementations differ.
    sign = np.sign(v[np.arange(n),np.argmax(abs(v[:n]),axis=1)])
    return v[:n]*(sign*s[:n]/np.sqrt(len(errors)-1))[:,None],float(sum(s[:n]**2)/sum(s**2))


def fit():
    check()
    start = process_time()
    with np.load(L.BANK) as z,np.load(donors.BANK) as f:
        x,y,group = z["x"],z["y"],f["group"]
        np.testing.assert_array_equal(y[:,50:],f["drive"][:,donors.ZERO].reshape(-1,50))
    err = np.empty_like(y)
    for g in np.unique(group):
        use = group!=g
        for i,sl in enumerate((slice(25),slice(25,50),slice(50,100))):
            head = D.E.T.J.Prior(x[use,i],y[use,sl])
            err[~use,sl] = y[~use,sl]-np.stack([head.predict(k) for k in x[~use,i]])
    a,ef = axes(err[:,:50],2)
    b,lf = axes(err[:,50:],4)
    np.savez_compressed(BANK,a=a,b=b)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),bank=_hash(BANK),early_fraction=ef,late_fraction=lf,
                                cpu=process_time()-start))


def extend(x):
    return np.concatenate([np.zeros_like(x[:1]),x,-x]).reshape(-1,10,5)


class Actions:
    def __init__(self):
        assert _read(ROOT/"fit.json")["bank"]==_hash(BANK)
        with np.load(BANK) as f,np.load(L.BANK) as z:
            self.early,self.late = extend(f["a"]),extend(f["b"])
            self.k,self.gain = z["k"],z["gain"]
            self.heads = [D.E.T.J.Prior(z["x"][:,i],v) for i,v in enumerate(np.split(z["y"],[25,50],axis=1))]

    def start(self,mode):
        assert 1<=mode<=5
        def control(i,x,q,prev,ref):
            if i%5==0:
                control.drive = self.heads[i//5].predict(L.key(x)).reshape(5,5)
            y = control.drive[i%5]+self.early[mode-1,i]
            return np.r_[np.clip(y-self.k[i]@L.B.body(q,prev,ref),-.8,.8),0.]
        return control

    def finish(self,x):
        return self.late+self.heads[2].predict(L.key(x)).reshape(10,5)


def rehearse(grader,actor,row,limits):
    h = row["history"][:D.T.WINDOW+1]
    grades,bodies = [],[]
    for mode in range(6):
        if mode:
            q,prev,ref = R.prepare(grader,h,limits,actor.start(mode))
        else:
            # Use the recorded TT553 preparation for this role only, as in TT666.
            D.T.fast.load_state(grader,h,D.T.WINDOW)
            q,prev,ref = np.array(h[-1]["q"]),np.array(h[-2]["q"]),np.array(h[-1]["ref"])
        bodies.append(L.B.body(q,prev,ref).tolist())
        grades.append(T.grade(grader,actor.finish(h[-1]["x"]),actor.gain,q,prev,ref,limits[0]).tolist())
    return dict(parent=row["case"]["parent"],arrival=row["case"]["arrival"],grades=grades,
                bodies=bodies,x=[h[R.ONSET+i]["x"] for i in L.CLOCKS],
                initial=L.B.body(h[R.ONSET]["q"],h[R.ONSET-1]["q"],h[R.ONSET]["ref"]).tolist())


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    F.compiled()
    actor = Actions()
    limits = D.prior.limits()
    out = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            item = rehearse(grader,actor,r,limits)
            out.append(dict(item,i=i,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),rows=out))
    print(len(out))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    else:
        run(int(sys.argv[1]))

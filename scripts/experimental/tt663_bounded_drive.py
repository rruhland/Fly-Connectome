"""Identify conditional motor drive from feasible action intervals after actuator saturation."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt662_correction_ceiling as C
from .tt4_transfer_trial import _read,_write,_hash

T,D,F = C.T,C.D,C.F
ROOT = Path("artifacts/tt663_bounded_drive")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"limits.npz"
ROLES = ("base","bounded","early","raw")
STEPS = 16


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = C.check()
    files = [Path(__file__),C.PLAN,C.ROOT/"summary.json",T.PLAN,T.MODEL,F.PLAN,T.ROOT/"practice.json"]
    _write(PLAN,dict(games=p["games"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Keep TT655 optical readout and measured feedback. A joint at the position or speed limit "
               "supplies only a lower or upper bound on the unobserved drive. Alternate local ridge solves "
               "with projections onto all demonstrated intervals for 16 steps. Compare ordinary equality, "
               "bounded on ten or on the first five controls, and the unclipped teacher request. Check on "
               "all TT568 pupil approaches and independently the four TT662 teacher-prepared games.",
        gate="To earn a distinct transfer test require >=138/148 with <=4 losses on TT568, >=240/250 on "
             "the teacher-prepared sample, beat ordinary equality on both and no fewer returns than the "
             "unclipped target fit. Stop all if neither interval treatment meets both conditions."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    stride,lo,hi = D.prior.limits()[:,:5]
    with np.load(T.MODEL) as z:
        rate = z["values"][:,0]
        drive = z["values"][:,2]
        keys = z["x"][:,:6]
    starts,requests,seen = [],[],[]
    for g in T.check()["games"]:
        for obs,t,j,k,path in D.E.T.examples(g):
            starts.append([s["ref"][:5] for s in obs[t:t+10]])
            requests.append([s["teacher_ref"][:5] for s in obs[t:t+10]])
            seen.append(k[:6])
    np.testing.assert_array_equal(keys,seen)
    refs = np.array(starts)
    raw = (np.array(requests)-refs)/stride
    lower,upper = np.maximum(-.8,(lo-refs)/stride),np.minimum(.8,(hi-refs)/stride)
    np.testing.assert_allclose(np.clip(raw,lower,upper),rate,rtol=0,atol=1.e-12)
    left,right = rate<=lower+1.e-10,rate>=upper-1.e-10
    assert not np.any(left&right)
    np.savez_compressed(MODEL,low=np.where(left,-np.inf,drive),high=np.where(right,np.inf,drive),
                        raw=drive+raw-rate)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),n=rate.size,
           clipped=int((left|right).sum()),by_joint=(left|right).mean((0,1)).tolist()))


def project(z,w,y,lo,hi):
    # Block minimization over conditional means and feasible imputed labels.
    a = z.T*(w/w.sum())
    op = np.linalg.solve(a@z+np.diag(np.r_[0.,np.full(z.shape[1]-1,.025)]),a)
    hat = z@op
    targets = y.copy()
    for _ in range(STEPS):
        targets = np.clip(hat@targets,lo,hi)
    return op[0]@y,op[0]@targets,op[0]


class Reader:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(MODEL)
        self.base = T.Policy()
        with np.load(MODEL) as z:
            self.lower,self.upper,self.raw = (z[k].reshape(-1,50) for k in ("low","high","raw"))

    def read(self,k):
        bank = self.base.opt
        d,i = bank.tree.query(k,k=80)
        z = np.column_stack([np.ones(len(i)),bank.x[i]-k])
        w = 1./np.maximum(d,.12)**2
        y = bank.y[i,-50:]
        base,fit,g = project(z,w,y,self.lower[i],self.upper[i])
        np.testing.assert_allclose(base,bank.predict(k)[-50:],rtol=0.,atol=1.e-10)
        return np.array([base,fit,np.r_[fit[:25],base[25:]],g@self.raw[i]]).reshape(4,10,5)


def inputs(part,p):
    for i,r in enumerate(D.prior.records("practice")):
        if i%4==part:
            yield "pupil",i,r["history"],D.T.WINDOW,D.packet(r)[0]
    for g in p["games"]:
        for obs,t,j,k,path in D.E.T.examples(g):
            if j%4==part:
                yield "teacher",[g["index"],j],obs,t,k


def run(part):
    os.sched_setaffinity(0,{part})
    p = check()
    f = ROOT/f"part-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    reader = Reader()
    F.compiled()
    stride = D.prior.limits()[0]
    rows = []
    with D.E.grade_environment() as grader:
        for mode,i,h,t,k in inputs(part,p):
            start = process_time()
            q,prev,ref = map(np.array,(h[t]["q"],h[t-1]["q"],h[t]["ref"]))
            moves = reader.read(k[:6])
            query = process_time()-start
            D.T.fast.load_state(grader,h,t)
            loss,legal,_,_ = F.score(grader,moves,reader.base.gain,q,prev,ref,stride)
            rows.append(dict(mode=mode,i=i,legal=legal.tolist(),loss=loss.tolist(),
                             query=query,cpu=process_time()-start))
    _write(f,dict(protocol=_hash(PLAN),fit=_hash(ROOT/"fit.json"),rows=rows))
    print(part,len(rows),flush=True)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","0","1","2","3"])
    v = ap.parse_args().mode
    if v=="design":
        design()
        fit()
    else:
        run(int(v))

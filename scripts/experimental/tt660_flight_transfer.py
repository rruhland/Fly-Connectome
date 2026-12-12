"""Cross feedback movements between independent arrivals and measure compatibility under time alignment."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os

import numpy as np

from . import tt656_feedback_rollout as F
from .tt4_transfer_trial import _read, _write, _hash

T,D = F.T,F.T.D
ROOT = Path("artifacts/tt660_flight_transfer")
PLAN = ROOT/"protocol.json"
BANK = ROOT/"flights.npz"
ROLES = ("baseline","snapshot","path","aligned","wrong_clock","history","shuffle","affine","history_fit")
SHIFTS = np.arange(-3,4)
ZERO = 3
SCALE = np.array([.16,.31,.12,.88,.7,1.35])
CENTER = np.array([0.,-1.,.95,0.,-3.7,0.])
SEED = 66018


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    F.check()
    paths = [Path(__file__),Path(F.__file__),F.PLAN,T.PLAN,T.MODEL,T.ROOT/"practice.json",
             F.ROOT/"summary.json",*sorted(T.ROOT.glob("practice-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Every TT568 approach receives a TT476 paid feedback drive, without access to its outcome. "
               "Compare nearest standardized optical packet, nearest short path from current position and "
               "velocity, and that same path similarity allowing the donor clock to vary by +/-3 steps. "
               "Use a wrong-clock control restoring the selected donor to its original clock. Also include "
               "a history metric adding optical positions three and six ticks before each packet and a "
               "permuted history control. Test local affine drive estimates over 80 distinct aligned donors "
               "versus original TT655. Same posture, observation and feedback matrix in every comparison. "
               "Stratify by |vx| above 0.50 m/s after observing different exposure in the two sources. "
               "Extra top-five options are for capacity bounds only. All labels nominal, training only.",
        gate="To prioritize alignment require >=8 more legal transplants than the wrong clock and >=5 more "
             "than the fixed-clock short path. To prioritize history require >=5 over aligned and shuffled. "
             "Only evaluate an aligned fit on TT571 if >=5 net over baseline and <=4 losses, with its "
             "corresponding mechanism above threshold. Do not tune on the second cohort."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def signal(obs,t):
    x = np.array(obs[t]["x"])
    past = np.stack([obs[t-j]["x"][:3] for j in (3,6)])
    return x,past


def fit():
    p = T.check()
    start = process_time()
    stride = D.prior.limits()[0]
    with np.load(T.MODEL) as z:
        gain = z["gain"]
        k,drives = z["x"][:,:6],z["values"][:,2]
    flights,history,act,group = [],[],[],[]
    for g in p["games"]:
        for obs,t,j,key,path in D.E.T.examples(g):
            h = [signal(obs,t+d) for d in SHIFTS]
            flights.append([v[0] for v in h])
            history.append([v[1] for v in h])
            clock = range(t-3,t+13)
            s = np.stack([T.B.body(obs[i]["q"],obs[i-1]["q"],obs[i]["ref"]) for i in clock])
            ref = np.stack([v["ref"][:5] for v in obs[t-3:t+14]])
            drive = np.diff(ref,axis=0)/stride[:5]+s@gain.T
            act.append(np.stack([drive[j:j+10] for j in range(7)]))
            group.append(g["index"])
    x = np.array(flights)
    np.testing.assert_array_equal((x[:,ZERO]-CENTER)/SCALE,k)
    np.testing.assert_allclose(np.array(act)[:,ZERO],drives,atol=1.e-12,rtol=0)
    np.savez_compressed(BANK,x=x,past=history,drive=act,group=group,gain=gain)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(BANK),cpu=process_time()-start,
                                fast=int(sum(abs(x[:,ZERO,3])>.5)),total=len(x)))


def path_key(x):
    # Relative future displacements over the same short interval cancel common gravity.
    pos,vel = x[...,:3],x[...,3:]
    return np.concatenate([pos/.07,(pos+.10*vel)/.05],axis=-1)


def aligned(dist):
    cols = np.argmin(dist,axis=1)
    rows = np.argsort(dist[np.arange(len(cols)),cols],kind="stable")
    return rows,cols[rows]


def affine(keys,query,y):
    z = np.column_stack([np.ones(len(keys)),keys-query])
    d = np.linalg.norm(z[:,1:],axis=1)
    w = 1./np.maximum(d,.12)**2
    a = z.T*(w/w.sum())
    reg = np.diag(np.r_[0.,np.full(len(query),.025)])
    return np.linalg.solve(a@z+reg,a@y.reshape(len(keys),-1))[0].reshape(10,5)


class Library:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(BANK)
        with np.load(BANK) as z:
            self.x,self.past,self.drive,self.gain = (z[k] for k in ("x","past","drive","gain"))
        self.baseline = T.Policy().opt
        self.paths = path_key(self.x)
        self.perm = np.random.default_rng(SEED).permutation(len(self.x))

    def read(self,x,past):
        k = (x-CENTER)/SCALE
        d = np.sum((self.paths-path_key(x))**2,axis=2)
        h = np.sum(((self.past-past)/.14)**2,axis=(2,3))
        i = int(np.argmin(np.linalg.norm((self.x[:,ZERO]-x)/SCALE,axis=1)))
        j = int(np.argmin(d[:,ZERO]))
        a,t = aligned(d)
        b,u = aligned(d+h)
        s,v = aligned(d+h[self.perm])
        query = [(i,ZERO),(j,ZERO),(a[0],t[0]),(a[0],ZERO),(b[0],u[0]),(s[0],v[0])]
        base = self.baseline.predict(k).reshape(3,10,5)[2]
        moves = [base]+[self.drive[r,c] for r,c in query]
        for rows,cols in ((a,t),(b,u)):
            idx = rows[:80],cols[:80]
            moves.append(affine((self.x[idx]-CENTER)/SCALE,k,self.drive[idx]))
        moves.extend(self.drive[a[1:5],t[1:5]])
        return np.array(moves),dict(donors=[[int(r),int(c-ZERO)] for r,c in query],
              path_dist=float(d[j,ZERO]),aligned_dist=float(d[a[0],t[0]]),speed=float(x[3]))


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    f = ROOT/f"practice-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    actor = Library()
    F.compiled()
    stride = D.prior.limits()[0]
    old = {v["i"]:v for v in _read(T.ROOT/f"practice-{part}.json.gz")["rows"]}
    rows = []
    with D.E.grade_environment() as grader:
        for i,row in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            _,q,ref = D.packet(row)
            prev = np.array(row["history"][D.T.WINDOW-1]["q"])
            moves,info = actor.read(*signal(row["history"],D.T.WINDOW))
            D.T.fast.load_state(grader,row["history"],D.T.WINDOW)
            loss,ok,_,_ = F.score(grader,moves,actor.gain,q,prev,ref,stride)
            assert bool(ok[0])==old[i]["legal"][3]
            rows.append(dict(info,i=i,parent=row["case"]["parent"],legal=ok.tolist(),loss=loss.tolist(),
                             cpu=process_time()-start))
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

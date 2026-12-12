"""Index direct feedback skills by an optical prediction of crossing location and time."""
import os,sys
from pathlib import Path
from time import process_time
import numpy as np
from . import tt673_optical_trigger as H
from .tt4_transfer_trial import _read,_write,_hash

D,T,L,F = H.D,H.T,H.L,H.F
ROOT = Path("artifacts/tt674_crossing_skill")
PLAN = ROOT/"protocol.json"
ROLES = ("current","crossing","direction")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    H.check()
    assert not _read(H.ROOT/"practice.json")["advance"]
    files = [Path(__file__),Path(H.__file__),Path(L.__file__),H.PLAN,H.ROOT/"practice.json",
             H.MODEL,L.T.MODEL,Path(D.E.T.J.__file__),Path(F.__file__),T.PLAN,T.ROOT/"summary.json"]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="At the unchanged +10 optical decision compare TT655 to indexing the same 960 teacher drives "
               "by the estimated location and time of passing depth -1.53 m under a short free-flight "
               "projection. A second readout also includes the three incoming velocity components at "
               "that crossing. Use identical local linear regression, live arm feedback and nominal "
               "grading. No activation delay, donor time shift, target racket pose or deployed search. "
               "Grade every TT568 arrival once, separating |vx|>0.5 and >8 remaining controls.",
        gate="On practice require >=5 net gains, <=4 losses, >=2 net gains on the 51 lateral cases "
             "and >=83 good setups. Of passing arms take highest legal then highest good. On TT571 "
             "require >=5 net over current, <=5 losses and >=95% legal before any native pilot."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def keys(k):
    x = k*H.P.M.donors.SCALE+H.P.M.donors.CENTER
    assert np.all(x[...,4]<-.85)
    t = (-1.53-x[...,1])/x[...,4]
    a = np.stack([(x[...,0]+x[...,3]*t)/.16,(x[...,2]+x[...,5]*t-4.905*t*t-1.)/.06,
                  (t-.1)/.05],axis=-1)
    v = np.stack([x[...,3]/.88,(x[...,4]+3.7)/.70,(x[...,5]-9.81*t)/1.35],axis=-1)
    return dict(current=k,crossing=a,direction=np.concatenate([a,v],axis=-1))


class Actor:
    def __init__(self):
        with np.load(L.T.MODEL) as z:
            self.gain = z["gain"]
            self.heads = {r:D.E.T.J.Prior(v,z["values"][:,2]) for r,v in keys(z["x"][:,:6]).items()}

    def predict(self,x,roles):
        features = keys(L.key(x))
        return np.stack([self.heads[r].predict(features[r]).reshape(10,5) for r in roles])


def summarize(rows,mode,roles):
    grade = np.array([r["grades"] for r in rows])
    ok = grade[:,:,1].astype(bool)
    high = grade[:,:,2]>=1.
    lateral = np.array([r["lateral"] for r in rows])
    slow = np.array([r["slow"] for r in rows])
    stats,eligible = {},[]
    for j,r in enumerate(roles):
        new,old = ok[:,j],ok[:,0]
        m = dict(legal=int(new.sum()),gains=int((new&~old).sum()),losses=int((old&~new).sum()),
                 high=int(high[:,j].sum()),lateral=int(new[lateral].sum()),slow=int(new[slow].sum()))
        stats[r] = m
        if m["legal"]>=int(old.sum())+5:
            if mode=="practice":
                passed = m["losses"]<=4 and m["high"]>=83 and m["lateral"]>=stats["current"]["lateral"]+2
            else:
                passed = m["losses"]<=5 and m["legal"]>=.95*len(rows)
            if passed:
                eligible.append(r)
    selected = max(eligible,key=lambda r:(stats[r]["legal"],stats[r]["high"])) if eligible else None
    return dict(stats=stats,selected=selected,advance=bool(selected),lateral=int(lateral.sum()),slow=int(slow.sum()))


def run(mode):
    os.sched_setaffinity(0,{0})
    check()
    if mode=="transfer":
        s = _read(ROOT/"practice.json")["selected"]
        assert s
        roles = ("current",s)
    else:
        roles = ROLES
    F.compiled()
    actor = Actor()
    stride = D.prior.limits()[0]
    rows = []
    with D.E.grade_environment() as grader:
        for i,r in enumerate(D.prior.records(mode)):
            h = r["history"]
            start = process_time()
            x = h[D.T.WINDOW]["x"]
            _,q,ref = D.packet(r)
            prev = np.array(h[D.T.WINDOW-1]["q"])
            D.T.fast.load_state(grader,h,D.T.WINDOW)
            grades = T.grade(grader,actor.predict(x,roles),actor.gain,q,prev,ref,stride)
            rows.append(dict(i=i,arrival=r["case"]["arrival"],parent=r["case"]["parent"],grades=grades.tolist(),
                             lateral=abs(x[3])>.5,slow=bool(H.slow(h)),cpu=process_time()-start))
    if mode=="practice":
        prior,_ = H.P.old.collect()
        np.testing.assert_allclose([r["grades"][0] for r in rows],[r["grades"][0][0] for r in prior],
                                   atol=1.e-8,rtol=0)
    result = summarize(rows,mode,roles)
    print(result,flush=True)
    _write(ROOT/f"{mode}.json",dict(result,rows=rows,cpu=sum(r["cpu"] for r in rows),protocol=_hash(PLAN)))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run(sys.argv[1])

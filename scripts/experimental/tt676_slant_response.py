"""Acquire a shared sideways-speed compensation from differences on practiced movements."""
import os,sys
from pathlib import Path
from unittest.mock import patch
from time import process_time
import numpy as np

from . import tt675_angle_practice as Q
from .tt4_transfer_trial import _read,_write,_hash

A,D,F,T,L = Q.A,Q.D,Q.F,Q.T,Q.L
ROOT = Path("artifacts/tt676_slant_response")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"response.json"
STEP = .16
ROLES = ("same","learned","reversed")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    base = Q.check()
    result = _read(Q.ROOT/"summary.json")
    assert not result["advance"] and result["stats"]["same"]["legal"]==314
    with np.load(A.BANK) as z:
        groups = z["group"][base["selected"]]
    ids = sorted(set(groups.tolist()),key=lambda j:(-int(sum(groups==j)),j))
    train = ids[::2]
    hold = ids[1::2]
    files = [Path(__file__),Q.PLAN,Q.ROOT/"summary.json",Path(Q.__file__),Path(F.__file__),
             *sorted(Q.ROOT.glob("test-*.json.gz"))]
    _write(PLAN,dict(train=train,hold=hold,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Keep the TT675 altered incoming angles with preserved crossing. On four training releases "
               "measure the signed change of modeled outgoing width, depth and height at the TT38 opportunity "
               "when applying +/-0.16 to each joint drive during controls 0-2 and 3-5 of the ten-control "
               "finish. Estimate one shared adjustment per signed velocity difference by ridge regression "
               "with simultaneous protection of depth and height. Failed perturbations add a constraint "
               "against movement in the associated dimension. Test the exact compensation with proper "
               "and reversed signs on four different TT675 releases. These remain synthetic training "
               "angles with known source movements, not policy tests.",
        gate="Require >=85% legal, >=40% of all altered shots yielding setup >=1m, >=25 percentage point "
             "gain in good setups over unchanged, and >20 points over reversed on omitted games. Then "
             "test a direct policy factoring out incoming lateral velocity on real historical observations. "
             "Otherwise stop this shared adjustment."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def movement(w):
    v = np.asarray(w).reshape(-1,2,5)
    return np.concatenate([np.repeat(v,3,axis=1),np.zeros((len(v),4,5))],axis=1)


def score(grader,drives,gain,q,prev,ref,stride):
    sim = grader.engine.predict
    original = sim.trajectories
    labels = []
    def observe(*a,**kw):
        z = original(*a,**kw)
        labels.append(z[1])
        return z
    with patch.object(sim,"trajectories",observe):
        loss,ok,_,_ = F.score(grader,drives,gain,q,prev,ref,stride)
    a, = labels
    xyz = np.where(ok[:,None],a[:,6:9],0.)
    return np.column_stack([loss,ok,xyz[:,1]-abs(xyz[:,0]),xyz])


def run(part,phase):
    os.sched_setaffinity(0,{part})
    p = check()
    f = ROOT/f"{phase}-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    if phase=="hold":
        w = np.array(_read(MODEL)["weight"])
    F.compiled()
    stride = D.prior.limits()[0]
    with np.load(L.T.MODEL) as z,np.load(A.BANK) as b:
        gain,y,group = z["gain"],z["values"][:,2],b["group"]
    allrows = [v for n in range(4) for v in _read(Q.ROOT/f"test-{n}.json.gz")["rows"]]
    use = {i:r for i,r in enumerate(sorted((r for r in allrows if r["group"] in p[phase]),key=lambda r:r["i"]))}
    use = {r["i"]:r for i,r in use.items() if i%4==part}
    results = []
    counter = 0
    with D.E.grade_environment() as grader:
        for g in _read(L.T.PLAN)["games"]:
            n = int(sum(group==g["index"]))
            base,counter = counter,counter+n
            if g["index"] not in p[phase]:
                continue
            for j,(obs,t,*_) in enumerate(D.E.T.examples(g)):
                i = base+j
                if i not in use:
                    continue
                r = use[i]
                assert r["group"]==g["index"]
                start = process_time()
                D.T.fast.load_state(grader,obs,t)
                twin = grader.engine.twin
                q,prev,ref = np.array(obs[t]["q"]),np.array(obs[t-1]["q"]),np.array(obs[t]["ref"])
                out = []
                for v,dv in zip(r["results"]["cases"],(-Q.SPEED,Q.SPEED),strict=True):
                    twin.ball[:],twin.velocity[:] = v["x"][:3],v["x"][3:]
                    if phase=="train":
                        delta = np.vstack([np.zeros(10),STEP*np.eye(10),-STEP*np.eye(10)])
                    else:
                        delta = np.stack([np.zeros(10),w*dv,-w*dv])
                    scores = score(grader,y[i]+movement(delta),gain,q,prev,ref,stride)
                    np.testing.assert_allclose(scores[0,:3],v["same"],rtol=0,atol=1.e-8)
                    out.append(scores.tolist())
                results.append(dict(i=i,g=r["group"],scores=out,cpu=process_time()-start))
    assert len(results)==len(use)
    _write(f,dict(protocol=_hash(PLAN),model=_hash(MODEL) if phase=="hold" else None,rows=results))
    print(len(results),flush=True)


def read(phase):
    p = check()
    files = [ROOT/f"{phase}-{i}.json.gz" for i in range(4)]
    rows = []
    for f in files:
        v = _read(f)
        assert v["protocol"]==_hash(PLAN) and (phase=="train" or v["model"]==_hash(MODEL))
        rows.extend(v["rows"])
    with np.load(A.BANK) as z:
        group = z["group"]
    assert sorted(r["i"] for r in rows)==[i for i in _read(Q.PLAN)["selected"] if group[i] in p[phase]]
    return np.array([r["scores"] for r in rows]),sum(r["cpu"] for r in rows),{f.name:_hash(f) for f in files}


def learn(scores):
    x,y = [],[]
    for row in scores:
        for v,dv in zip(row,(-Q.SPEED,Q.SPEED),strict=True):
            if not v[0,1]:
                continue
            plus,minus = v[1:11],v[11:]
            ok = (plus[:,1]*minus[:,1]).astype(bool)
            jac = (plus[:,3:]-minus[:,3:]).T/(2*STEP)
            jac[:,~ok] = 0.
            x.append(jac*dv)
            y.append([-v[0,3],0.,0.])
            if not ok.all():
                x.append(np.eye(10)[~ok]*dv)
                y.append(np.zeros(sum(~ok)))
    a,b = np.vstack(x),np.concatenate(y)
    delta = np.linalg.solve(a.T@a+.10*len(scores)*2*np.eye(10),a.T@b)
    return delta*min(1.,.38/max(1.e-9,Q.SPEED*abs(delta).max()))


def fit():
    s,cpu,files = read("train")
    w = learn(s)
    print(w,flush=True)
    _write(MODEL,dict(protocol=_hash(PLAN),files=files,weight=w.tolist(),cpu=cpu,n=2*len(s)))


def report():
    s,cpu,files = read("hold")
    m = _read(MODEL)
    assert m["protocol"]==_hash(PLAN) and all(_hash(ROOT/k)==v for k,v in m["files"].items())
    stats = {}
    for i,role in enumerate(ROLES):
        a = s[:,:,i].reshape(-1,6)
        stats[role] = dict(legal=int(a[:,1].sum()),high=int((a[:,2]>=1.).sum()),
                           width=float(abs(a[a[:,1]>0,3]).mean()))
    a,b,c = stats.values()
    n = 2*len(s)
    advance = (b["legal"]>=.85*n and b["high"]>=.4*n and b["high"]-a["high"]>=.25*n
               and b["high"]-c["high"]>.20*n)
    result = dict(stats=stats,n=n,advance=advance,train_cpu=m["cpu"],cpu=cpu)
    print(result)
    _write(ROOT/"summary.json",dict(result,files=files,protocol=_hash(PLAN),model=_hash(MODEL)))


if __name__=="__main__":
    arg = sys.argv[1]
    if arg in ("train","hold"):
        run(int(sys.argv[2]),arg)
    else:
        dict(design=design,fit=fit,report=report)[arg]()

"""Use reached postures as hindsight goals for a five-control joint skill."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from scipy.spatial import cKDTree

from . import tt690_elbow_handoff as E, tt691_scheduled_tracking as S
from .tt4_transfer_trial import _read,_write,_hash

H,T,B,D,F = S.H,S.T,S.B,S.D,S.F
ROOT = Path("artifacts/tt692_reaching")
PLAN = ROOT/"protocol.json"
ROLES = ("unchanged","copy","ramp","observed","expanded")
SCALE = np.array([.8,.035,.12,.08,.025,.12])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = E.check()
    S.check()
    assert _read(S.ROOT/"fit.json")["model"]==_hash(S.MODEL)
    files = [Path(__file__),Path(H.__file__),Path(E.__file__),Path(E.R.__file__),E.PLAN,E.ROOT/"summary.json",
             S.PLAN,S.MODEL,H.PLAN,T.PLAN,T.MODEL,E.C.A,E.L.A.C.B.BANK]
    _write(PLAN,dict(pairs=p["pairs"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Train a time-conditioned inverse skill. For each motor and horizon one through five "
             "fit local affine first actions from state and attained final pose, increment and reference. "
             "Real data are the 960 TT476 preparations and 43 TT573 training sources, irrespective of "
             "outcome. Also practice sixteen random movement variations per teacher preparation using "
             "the TT689 learned response refit in TT691. No planning or simulation at execution. On "
             "TT690 pairs, keep B commands to +5 then pursue A's complete handoff state with the "
             "observed skill or one with added model practice. Compare B unchanged, copying A's last "
             "five actions or approaching A's reference at a constant rate. The original desired "
             "posture and finish come from A, supplied only in this diagnostic. Retain all 103.",
        gate="For acquiring targets from optical inputs require at least ten gains, <=4 losses against "
             "unchanged and more legal than a ramp. Require >=30% lower handoff angle RMS and >=15% "
             "lower last increment RMS than unchanged. Prefer highest legal count, then lowest angle "
             "error. Report copy separately. No unassisted or live claims."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def achieved(states,goal):
    q,dq,e = np.split(np.asarray(states),3,axis=-1)
    g,dg,lag = np.split(np.asarray(goal),3,axis=-1)
    return np.stack([q,dq,e,g-q,dg,(g+lag)-(q+e)],axis=-1)/SCALE


def corpus():
    p = T.check()
    train,_ = H.traces(dict(use=p["use"],held=[]))
    earlier = []
    for g in p["games"]:
        for h,t,_,_,_ in D.E.T.examples(g):
            earlier.append([B.body(h[i]["q"],h[i-1]["q"],h[i]["ref"]) for i in range(t-5,t+1)])
    assert len(earlier)==960
    recent = np.stack([s[t:t+6] for s in train for t in range(len(s)-5)])
    return np.stack(earlier),recent


def practice(earlier,limits,model):
    stride,lo,hi = [x[:5] for x in limits]
    rng = np.random.default_rng(692)
    # Perturb a trajectory smoothly in two segments plus smaller clock-level exploration.
    baseline = H.reference(earlier)/stride
    slow = rng.normal(size=(len(earlier),16,2,5))*.38
    fast = rng.normal(size=(len(earlier),16,5,5))*.18
    u = np.clip(baseline[:,None]+slow[:,:,[0,0,0,1,1]]+fast,-.8,.8).reshape(-1,5,5)
    s = np.repeat(earlier[:,0],16,axis=0)
    path = [s]
    for cmd in u.transpose(1,0,2):
        ref = s[:,:5]+s[:,10:]
        step = np.clip(ref+stride*cmd,lo,hi)-ref
        s = H.step(s,step,model)
        path.append(s)
    return np.stack(path,axis=1)


class Inverse:
    def __init__(self,paths,stride):
        self.tree = []
        self.actions = H.reference(paths)/stride[:5]
        assert np.max(abs(self.actions))<=.80001
        for j in range(5):
            keys = achieved(paths[:,j],paths[:,-1])
            self.tree.append([cKDTree(keys[:,i]) for i in range(5)])

    def issue(self,j,state,goal):
        keys = achieved(state,goal)
        out = []
        for i,tree in enumerate(self.tree[j]):
            d,n = tree.query(keys[i],k=80)
            x = np.column_stack([np.ones(len(n)),tree.data[n]-keys[i]])
            w = 1./np.maximum(d,.12)**2
            z = x.T*(w/w.sum())
            a = np.linalg.solve(z@x+np.diag([0.]+[.004]*6),z@self.actions[n,j,i])
            out.append(a[0])
        return np.r_[np.clip(out,-.8,.8),0.]


def controller(h,src,limits,role,policies,target):
    stride = limits[0]
    stock = E.control(h,None,stride)
    copy = E.control(src,None,stride)
    def action(i,x,q,prev,ref):
        if i<5 or role=="unchanged":
            return stock(i,x,q,prev,ref)
        if role=="copy":
            return copy(i,x,q,prev,ref)
        if role=="ramp":
            return np.r_[np.clip((target[:5]+target[10:]-ref[:5])/(10-i)/stride[:5],-.8,.8),0.]
        return policies[role].issue(i-5,B.body(q,prev,ref),target)
    return action


def trial(g,src,dst,mem,actor,limits,policies):
    a,h = src["history"][:25],dst["history"][:25]
    y = np.array(a[-1]["x"])
    k = E.L.V.L.key(y)
    d = actor.opt.predict(k)[-50:]+mem.delta(k)
    target = B.body(a[-1]["q"],a[-2]["q"],a[-1]["ref"])
    out = []
    for role in ROLES:
        control = controller(h,a,limits,role,policies,target)
        body = E.R.prepare(g,h,limits,control)
        twin = g.engine.twin
        twin.ball[:],twin.velocity[:] = y[:3],y[3:]
        grade = E.L.grade(g,actor,body,limits[0],[d])[0]
        out.append(dict(legal=bool(grade[1]),mse=np.mean((B.body(*body)-target).reshape(3,5)**2,1).tolist()))
    return out


def run():
    p = check()
    F.F.compiled()
    actor,limits,mem = T.Policy(),D.prior.limits(),E.C.restore()
    rows = _read(E.L.A.C.B.BANK)["rows"]
    start = process_time()
    earlier,recent = corpus()
    with np.load(S.MODEL) as z:
        imagined = practice(earlier,limits,(z["a"],z["b"],z["readout"]))
    policies = dict(observed=Inverse(np.vstack([earlier,recent]),limits[0]),
                    expanded=Inverse(np.vstack([earlier,recent,imagined]),limits[0]))
    fit = process_time()-start
    with D.E.grade_environment() as g:
        start = process_time()
        out = [trial(g,rows[i],rows[j],mem,actor,limits,policies) for i,j,_ in p["pairs"]]
        cpu = process_time()-start
    ok = np.array([[v["legal"] for v in r] for r in out])
    np.testing.assert_array_equal(ok[:,0],[r[0]["legal"] for r in _read(E.ROOT/"summary.json")["rows"]])
    scores = E.C.comparison(ok)
    rms = np.sqrt(np.mean([[v["mse"] for v in r] for r in out],axis=0))
    selected = [i for i in (3,4) if scores["gain"][i]>=10 and scores["loss"][i]<=4
                and scores["legal"][i]>scores["legal"][2] and rms[i,0]<=.70*rms[0,0]
                and rms[i,1]<=.85*rms[0,1]]
    best = min(selected,key=lambda i:(-scores["legal"][i],rms[i,0])) if selected else None
    result = dict(fit=fit,cpu=cpu,observed=len(earlier)+len(recent),synthetic=len(imagined),
                  scores=scores,rms=rms.tolist(),selected=ROLES[best] if best is not None else None)
    print(result)
    _write(ROOT/"summary.json",dict(result,roles=ROLES,protocol=_hash(PLAN),rows=out))


if __name__=="__main__":
    design() if sys.argv[1]=="design" else run()

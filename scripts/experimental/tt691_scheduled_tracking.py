"""Compile time-dependent encoder feedback from a learned motor response along a paid stroke."""
import os,sys
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import solve_discrete_are

from . import tt689_motor_identification as H, tt685_effect_reflex as E
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path("artifacts/tt691_scheduled_tracking")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"fit.npz"
T,F,D,B = E.T,E.F,E.D,H.B
ROLES = ("original","anchored","nonlinear")


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    H.check()
    E.check()
    assert _read(H.ROOT/"summary.json")["advance"]
    files = [Path(__file__),Path(H.__file__),Path(E.__file__),Path(E.R.__file__),H.PLAN,
             H.ROOT/"summary.json",E.PLAN,T.PLAN,T.MODEL,E.M.BANK,E.M.L.BANK,
             *sorted(E.ROOT.glob("practice-*.json.gz"))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="Reproduce the TT685 posture change on 133 successful original TT655 finishes. "
               "Use the exact earlier successful joint sequence as a reference trajectory. Refit "
               "TT689 on the 43 TT655 training games excluding both assessment panels. Estimate "
               "local effects of state and command with symmetric motor model probes along the "
               "reference sequence. Compile ten feedback matrices offline by finite horizon "
               "linear quadratic regulation with the TT653 terminal cost to go. Compare unaltered "
               "TT655 and the same fixed gain anchored at achieved, actuator-limited reference rates "
               "as for the new controller. All commands from current encoders and fixed matrices. "
               "Reconstruct the closed loop in the evaluator by replaying issued prefixes. The "
               "reference trajectory is supplied for this training diagnostic only.",
        gate="Require nonlinear to reduce mean capped departure error by 15% vs TT685 unchanged, "
             "beat anchored on error and legal count, gain at least four net legal vs unchanged, "
             "and cut RMS encoder tracking error after four commands by >=10%. If passed, remove the "
             "exact reference trajectory and test direct prediction. No live play or new games."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())


def fit():
    check()
    use = T.check()["use"]
    start = process_time()
    p = dict(use=use,held=[])
    train,_ = H.traces(p)
    model = H.learn(train,"motor")
    w = B.learn(B.data(p)[0])
    np.savez_compressed(MODEL,a=model[0],b=model[1],readout=model[2],w=w)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),examples=len(use),
                                transitions=sum(len(s)-1 for s in train),cpu=process_time()-start))


def terminal(w,stride):
    a,b = B.dynamics(w)
    b = b*stride[:5]
    q,r = np.diag(1/B.SCALE**2),4.*np.eye(5)
    return q,r,solve_discrete_are(a,b,q,r)


def response(states,rates,model,stride):
    # One finite perturbation pair per input axis, evaluated only during training.
    size = np.r_[.35*B.SCALE,np.full(5,.22)]
    center = np.c_[states,rates]
    change = np.diag(size)
    z = center[:,None]+np.vstack([change,-change])
    z = z.reshape(-1,20)
    y = H.step(z[:,:15],z[:,15:]*stride[:5],model).reshape(len(states),40,15)
    coeff = ((y[:,:20]-y[:,20:])/(2*size[None,:,None])).transpose(0,2,1)
    return coeff[:,:,:15],coeff[:,:,15:]


def gains(ab,weights):
    q,r,p = weights
    out = []
    for a,b in reversed(list(zip(*ab,strict=True))):
        k = np.linalg.solve(r+b.T@p@b,b.T@p@a)
        p = q+a.T@p@(a-b@k)
        out.append(k)
    return np.stack(out[::-1])


def donor(g,row,actor,limits):
    k,q,ref = D.packet(row)
    h = row["history"][:25]
    prev = np.array(h[-2]["q"])
    d = actor.opt.predict(k[:6])[-50:].reshape(10,5)
    D.T.fast.load_state(g,h,24)
    _,ok,trace,feedback = F.F.score(g,d[None],actor.gain,q,prev,ref,limits[0],traces=True)
    if not ok[0]:
        return None
    record = trace[0,:10]
    assert np.isfinite(record).all() and feedback[0,1]
    positions = np.vstack([prev[:5],q[:5],record[1:,6:11]])
    targets = np.vstack([ref[:5],record[:,11:16]])
    s = np.c_[positions[1:],np.diff(positions,axis=0),targets[:-1]-positions[1:]]
    rates = np.diff(targets,axis=0)/limits[0][:5]
    assert np.max(abs(rates))<=.800001
    return d,s,rates,feedback[0,2:5]


def track(g,body,limits,ds,ks):
    q,prev,ref = body
    stride,lo,hi = limits
    paths = np.tile(ref,(len(ds),21,1))
    now,last = np.tile(q[:5],(len(ds),1)),np.tile(prev[:5],(len(ds),1))
    for i in range(10):
        before = paths[:,i-1] if i else paths[:,0]
        state = np.c_[now,now-last,before[:,:5]-now]
        rate = ds[:,i]-np.einsum('ijk,ik->ij',ks[:,i],state)
        u = np.c_[np.clip(rate,-.8,.8),np.zeros(len(ds))]
        paths[:,i:] = np.clip(before+stride*u,lo,hi)[:,None]
        if i<9:
            _,_,h,_,_ = g.trial(paths,traces=True)
            next_q = h[:,i+1,6:11]
            last,now = now,np.where(np.isfinite(next_q),next_q,now)
    _,ok,h,_,f = g.trial(paths,long=True,traces=True)
    return ok,h,f


def trial(g,row,actor,early,limits,model,weights):
    packet = donor(g,row,actor,limits)
    if packet is None:
        return None
    d,s,u,v = packet
    kk = gains(response(s,u,model,limits[0]),weights)
    fixed = np.tile(actor.gain,(10,1,1))
    ds = np.stack([d,u+s@actor.gain.T,u+np.einsum("ijk,ik->ij",kk,s)])
    ks = np.stack([fixed,fixed,kk])
    body = E.R.prepare(g,row["history"][:25],limits,early.start(1))
    ok,h,f = track(g,body,limits,ds,ks)
    gap = h[:,4,6:11]-s[4,:5]
    assert np.isfinite(gap).all()
    return dict(legal=ok.tolist(),mse=(gap**2).mean(1).tolist(),
                error=[E.err(v,b[2:5] if b[1] else None) for b in f])


def run(part):
    os.sched_setaffinity(0,{part})
    check()
    assert _read(ROOT/"fit.json")["model"]==_hash(MODEL)
    limits = D.prior.limits()
    with np.load(MODEL) as z:
        model = z["a"],z["b"],z["readout"]
        weights = terminal(z["w"],limits[0])
        actor = T.Policy()
        np.testing.assert_allclose(B.compile_gain(z["w"],limits[0][:5]),actor.gain,rtol=1.e-9)
    early = E.M.Actions()
    F.F.compiled()
    rows = []
    with D.E.grade_environment() as g:
        for i,row in enumerate(D.prior.records("practice")):
            if i%4!=part:
                continue
            start = process_time()
            v = trial(g,row,actor,early,limits,model,weights)
            rows.append(dict(i=i,result=v,cpu=process_time()-start))
    _write(ROOT/f"cases-{part}.json.gz",dict(model=_hash(MODEL),protocol=_hash(PLAN),rows=rows))
    print(part,len(rows))


def report():
    check()
    prior,meta = E.collect("practice")
    rows,files = [],{}
    for f in sorted(ROOT.glob("cases-*.json.gz")):
        v = _read(f)
        assert v["protocol"]==_hash(PLAN) and v["model"]==_hash(MODEL)
        rows.extend(v["rows"])
        files[f.name] = _hash(f)
    rows.sort(key=lambda r:r["i"])
    assert [r["i"] for r in rows]==list(range(148))
    kept = []
    for v,e in zip(rows,prior,strict=True):
        r = v["result"]
        a,b = e["results"][:2]
        assert (r is not None)==a["legal"]
        if r is not None:
            assert r["legal"][0]==b["legal"]
            np.testing.assert_allclose(r["error"][0],E.err(a["v"],b["v"]),atol=1.e-7,rtol=0)
            kept.append(r)
    ok,err,mse = [np.array([r[k] for r in kept]) for k in ("legal","error","mse")]
    rms = np.sqrt(mse.mean(0))
    rate,cost = ok.sum(0),err.mean(0)
    passed = bool(cost[2]<=.85*cost[0] and cost[2]<cost[1] and rate[2]>rate[1] and
                  rate[2]>=rate[0]+4 and rms[2]<=.9*rms[0])
    out = dict(legal=rate.tolist(),error=cost.tolist(),rms=rms.tolist(),advance=passed,
               cpu=sum(v["cpu"] for v in rows),gain=(ok&~ok[:,:1]).sum(0).tolist(),
               loss=(~ok&ok[:,:1]).sum(0).tolist())
    print(out)
    _write(ROOT/"summary.json",dict(out,model=_hash(MODEL),protocol=_hash(PLAN),files=files))


if __name__=="__main__":
    if sys.argv[1]=="design":
        design()
        fit()
    elif sys.argv[1]=="report":
        report()
    else:
        run(int(sys.argv[1]))

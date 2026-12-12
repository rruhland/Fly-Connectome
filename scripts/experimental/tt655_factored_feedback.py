"""Compress demonstration trajectories into an optical drive plus previously learned arm feedback."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
import os
import numpy as np

from . import tt653_body_feedback as B, tt645_report as earlier
from .tt4_transfer_trial import _read, _write, _hash

D = B.T.D
ROOT = Path("artifacts/tt655_factored_feedback")
PLAN = ROOT/"protocol.json"
MODEL = ROOT/"drives.npz"
ROLES = ("prior","rate","reference","optical","joint")
N = D.N


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = D.E.fit.check()
    D.check()
    b = B.check()
    ids = _read(B.INDEX)["rows"]
    exclude = set()
    for mode in ("practice","transfer"):
        for r in D.prior.records(mode):
            exclude.update([r["case"]["id"],r["case"]["parent"]])
    use = [i for i in b["use"] if not exclude.intersection([ids[i]["id"],ids[i]["parent"]])]
    games = [g for g in p["games"] if g["index"] not in D.E.T.HELD]
    paths = [Path(__file__),Path(B.__file__),B.PLAN,B.MODEL,D.PLAN,D.E.fit.MODEL,D.ROOT/"summary.json",
             Path(D.E.T.__file__),Path(D.E.nominal.__file__),Path("scripts/experimental/tt29_rally_rollout.cpp"),
             Path("artifacts/tt654_track_donor/summary.json"),*[Path(g["file"]) for g in games]]
    _write(PLAN,dict(use=use,games=games,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method="Can earlier experience of arm response remove dependence on matching the teacher posture? "
               "Refit TT653 without either TT643 cohort. For each of the same 960 TT645 demonstrations, "
               "compute u + K s for each control from its public body state s and bounded reference rate u. "
               "Regress this drive on six optical inputs only or the whole TT645 key. Each future rate is "
               "drive minus K times the live body state. Controls are optical-only rates, absolute references "
               "and TT645. In the nominal evaluator only, replay the causal prefix to observe each pre-command "
               "encoder vector. The actor never observes subsequent encoders, ball or reward in advance.",
        gate="On 148 TT568 approaches require optical feedback to beat optical rate and reference, gain at "
             "least 5 net vs TT645 and lose <=4. Joint version separately needs the same gain and loss bounds "
             "and must beat optical feedback. Only a passing actor advances to TT571, requiring >=5 net "
             "gains, <=4 losses and beating both optical controls again. Otherwise stop before live play."))
    print(len(use),len(games),flush=True)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def fit():
    p = check()
    start = process_time()
    train,_ = B.data(dict(use=p["use"],held=[]))
    stride = D.prior.limits()[0][:5]
    gain = B.compile_gain(B.learn(train),stride)
    keys,labels = [],[]
    for g in p["games"]:
        for obs,t,j,k,path in D.E.T.examples(g):
            states = np.array([B.body(obs[l]["q"],obs[l-1]["q"],obs[l]["ref"]) for l in range(t,t+N)])
            u = np.diff(np.vstack([obs[t]["ref"][:5],path[:N,:5]]),axis=0)/stride
            assert np.max(np.abs(u))<=.800001
            keys.append(k)
            labels.append(np.stack([u,path[:N,:5],u+states@gain.T]))
    with np.load(D.E.fit.MODEL) as base:
        np.testing.assert_array_equal(keys,base["x"])
        assert len(keys)==960
    np.savez_compressed(MODEL,x=keys,values=labels,gain=gain)
    _write(ROOT/"fit.json",dict(protocol=_hash(PLAN),model=_hash(MODEL),cpu=process_time()-start,
                                lessons=len(train),transitions=sum(len(r) for _,r in train)))


class Policy:
    def __init__(self):
        meta = _read(ROOT/"fit.json")
        assert meta["protocol"]==_hash(PLAN) and meta["model"]==_hash(MODEL)
        with np.load(MODEL) as z:
            self.opt = D.E.T.J.Prior(z["x"][:,:6],z["values"])
            self.joint = D.E.T.J.Prior(z["x"],z["values"][:,2])
            self.gain = z["gain"]
        self.prior = D.Basis().expert

    def read(self,k,q):
        rate,target,drive = self.opt.predict(k[:6]).reshape(3,N,5)
        return dict(prior=self.prior.predict(k).reshape(N,5)+q[:5],rate=rate,reference=target,
                    optical=drive,joint=self.joint.predict(k).reshape(N,5))

    def act(self,mode,value,q,prev,ref,limits):
        stride,lo,hi = limits
        if mode in ("prior","reference"):
            u = (np.clip(value,lo[:5],hi[:5])-ref[:5])/stride[:5]
        elif mode=="rate":
            u = value
        elif mode in ("optical","joint"):
            u = value-self.gain@B.body(q,prev,ref)
        else:
            raise ValueError(mode)
        return np.r_[np.clip(u,-.8,.8),0.]


def evaluate(row,grader,policy,limits):
    k,q,ref = D.packet(row)
    stride,lo,hi = limits
    prev = np.array(row["history"][D.T.WINDOW-1]["q"])
    values = policy.read(k,q)
    D.T.fast.load_state(grader,row["history"],D.T.WINDOW)
    paths = np.tile(ref,(len(ROLES),21,1))
    # Only the offline grader reissues these prefixes. The live policy is one matrix product.
    measured = np.tile(q[:5],(2,1))
    last = np.tile(prev[:5],(2,1))
    for j in range(N):
        for i,role in enumerate(ROLES):
            before = paths[i,j-1] if j else ref
            a,b = (measured[i-3],last[i-3]) if i>=3 else (q,prev)
            u = policy.act(role,values[role][j],a,b,before,limits)
            paths[i,j:] = np.clip(before+stride*u,lo,hi)
        if j+1<N:
            _,_,trace,_,_ = grader.trial(paths[3:],traces=True)
            next_q = trace[:,j+1,6:11]
            valid = np.isfinite(next_q).all(1)
            if j:
                np.testing.assert_allclose(trace[valid,j,6:11],measured[valid],rtol=0,atol=1.e-10)
            last,measured = measured,np.where(valid[:,None],next_q,measured)
    loss,ok,trace,_,_ = grader.trial(paths,long=True,traces=True)
    assert np.isfinite(loss).all()
    for i,role in enumerate(ROLES[3:],3):
        for j in range(1,N):
            y = trace[i,j,6:11]
            if not np.isfinite(y).all():
                break
            last = q if j==1 else trace[i,j-1,6:11]
            before = paths[i,j-1]
            u = policy.act(role,values[role][j],y,last,before,limits)
            np.testing.assert_allclose(paths[i,j],np.clip(before+stride*u,lo,hi),rtol=0,atol=1.e-10)
    return dict(legal=ok.tolist(),loss=loss.tolist())


def run(mode,part):
    os.sched_setaffinity(0,{part})
    check()
    if mode=="transfer":
        assert _read(ROOT/"practice.json")["selected"]
    f = ROOT/f"{mode}-{part}.json.gz"
    if f.exists():
        assert _read(f)["protocol"]==_hash(PLAN)
        return
    policy = Policy()
    limits = D.prior.limits()
    old = {v["i"]:v for v in earlier.rows() if v["mode"]==mode}
    out = []
    with D.E.grade_environment() as grader:
        for i,row in enumerate(D.prior.records(mode)):
            if i%4!=part:
                continue
            start = process_time()
            v = evaluate(row,grader,policy,limits)
            assert old[i]["arrival"]==row["case"]["arrival"] and old[i]["ok"][1]==v["legal"][0]
            np.testing.assert_allclose(old[i]["loss"][1],v["loss"][0],atol=1.e-8,rtol=0.)
            out.append(dict(v,i=i,cpu=process_time()-start))
    _write(f,dict(rows=out,protocol=_hash(PLAN),fit=_hash(ROOT/"fit.json")))
    print(part,len(out))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","practice","transfer"])
    ap.add_argument("part",nargs="?",type=int)
    args = ap.parse_args()
    if args.mode=="design":
        design()
        fit()
    else:
        run(args.mode,args.part)

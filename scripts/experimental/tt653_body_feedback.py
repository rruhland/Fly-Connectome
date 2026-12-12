"""Identify the differential arm response from earlier interventions and compile a tracking reflex."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import solve_discrete_are

from . import tt652_same_ball as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt653_body_feedback")
PLAN = ROOT/"protocol.json"
DATA = Path("artifacts/tt573_new_motor_effects/expanded")
INDEX = DATA/"independent-coverage.json"
PRIOR = Path("artifacts/tt545_blade_skill/effector.json")
MODEL = ROOT/"model.json"
SCALE = np.repeat([.045,.018,.18],5)


def source(i,j):
    return DATA/f"acq-{i:03}-{j:02}.json.gz"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = T.check()
    exclude = {c[k] for c in p["cases"] for k in ("id","parent")}
    ids = _read(INDEX)["rows"]
    use = [i for i,v in enumerate(ids) if not exclude.intersection([v["parent"],v["id"]])]
    parents = sorted({ids[i]["parent"] for i in use},key=lambda x:digest_json([653,x]))
    held = parents[::4]
    files = [Path(__file__),T.PLAN,INDEX,PRIOR,T.D.prior.CAL]
    files.extend(source(i,j) for i in use for j in range(13))
    _write(PLAN,dict(use=use,held=held,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method="On release-disjoint TT573 interventions relative to the ordinary tape fit delta encoder change "
               "from differences of joint angles, their backward increments, commanded reference error and "
               "achieved bounded reference change. Train before optical exit on both successes and faults. "
               "Test five-control open-loop prediction of differences with actual reference increments against "
               "TT545 and constant position difference. Compile a single feedback matrix offline using linear "
               "quadratic regulation. At deployment it multiplies past and current public body error only.",
        gate="Require at least 25 percent less RMS final joint difference error than persistence and no more "
             "than TT545 on held parents. Then test native transfer on TT652. No fit from those test cases."))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p["pins"].items())
    return p


def body(q,prev,ref):
    q = np.asarray(q)[:5]
    return np.r_[q,q-np.asarray(prev)[:5],np.asarray(ref)[:5]-q]


def data(p):
    train,held = [],[]
    ids = _read(INDEX)
    for i in p["use"]:
        records = [_read(source(i,j)) for j in range(13)]
        row = ids["rows"][i]
        states = []
        for j,r in enumerate(records):
            assert r["protocol"]==ids["protocol"] and r["case"]==row["id"] and r["intent_index"]==j
            assert r["cut"]==records[0]["cut"]
            trace = []
            prev = r["cut"]["prev"]
            for z in r["public_suffix"][:22]:
                if z["x"] is None or z["x"][4]>=-.85:
                    break
                trace.append(body(z["q"],prev,z["ref"]))
                prev = z["q"]
            states.append(np.array(trace))
        group = held if row["parent"] in p["held"] else train
        for seq in states[1:]:
            n = min(len(seq),len(states[0]))
            if n>=6:
                diff = seq[:n]-states[0][:n]
                dr = np.diff(diff[:,:5]+diff[:,10:],axis=0)
                group.append((diff,dr))
    return train,held


def learn(train):
    x = np.vstack([np.c_[d[:-1],r] for d,r in train])
    y = np.vstack([d[1:,5:10] for d,r in train])
    scale = np.maximum(np.std(x,axis=0),1.e-6)
    z = x/scale
    return np.linalg.solve(z.T@z+.001*len(x)*np.eye(20),z.T@y)/scale[:,None]


def dynamics(w):
    # s = (q, backward increment, ref - q). Input is change of reference.
    m = np.eye(15)
    a = np.vstack([m[:5]+w[:15].T,w[:15].T,m[10:]-w[:15].T])
    b = np.vstack([w[15:].T,w[15:].T,np.eye(5)-w[15:].T])
    return a,b


def measure(held,w):
    a,b = dynamics(w)
    errors = []
    for d,r in held:
        s = d[:-5]
        for j in range(5):
            s = s@a.T+r[j:j+len(s)]@b.T
        errors.append(np.stack([s[:,:5]-d[5:,:5],d[:-5,:5]-d[5:,:5]]))
    e = np.concatenate(errors,axis=1)
    return dict(samples=e.shape[1],rms=np.sqrt((e**2).mean((1,2))).tolist())


def compile_gain(w,stride):
    a,b = dynamics(w)
    b = b*stride[:5]
    q = np.diag(1./SCALE**2)
    r = np.eye(5)/.5**2
    p = solve_discrete_are(a,b,q,r)
    k = np.linalg.solve(r+b.T@p@b,b.T@p@a)
    assert max(abs(np.linalg.eigvals(a-b@k)))<1
    return k


def fit():
    p = check()
    start = process_time()
    train,held = data(p)
    stride = T.D.prior.limits()[0]
    old = np.array(_read(PRIOR)["weights"])[1:]/np.r_[np.repeat([.9,.035,.12],5),stride[:5]][:,None]
    w = learn(train)
    stats,control = measure(held,w),measure(held,old)
    a,b = stats["rms"]
    advance = a<=.75*b and a<=control["rms"][0]
    k = compile_gain(w,stride)
    print(len(train),len(held),stats,control,advance)
    _write(MODEL,dict(protocol=_hash(PLAN),w=w.tolist(),gain=k.tolist(),train=len(train),held=len(held),
                      transitions=sum(len(r) for _,r in train),stats=stats,control=control,
                      advance=advance,cpu=process_time()-start))


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("mode",choices=["design","fit"])
    design() if ap.parse_args().mode=="design" else fit()

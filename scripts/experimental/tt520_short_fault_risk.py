"""Check whether ordinary early camera/body cues actually identify a short return on another course."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import rankdata

from . import tt516_practice_corpus as data
from . import tt519_fresh_replication as held
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt520_short_fault_risk")
PLAN=ROOT/"protocol.json"


def examples(rows):
    result=[]
    for r in rows:
        for o in r["receipt"]:
            c=o["cut"]
            if c is None:continue
            if o["contact_audit"] is not None and c["t"]>=o["contact_audit"]*60:
                raise ValueError("Risk cue arrived after contact")
            t=c["t"];u=np.asarray(r["actions"][t])
            prev=np.asarray(r["actions"][max(0,t-4):t] or [u]).mean(axis=0)
            q=np.asarray(c["q"])[:5];dq=(q-np.asarray(c["previous_q"])[:5])/max(1,t-c["previous_tick"])
            rich=np.r_[c["key"],c["x"],q,dq,(np.asarray(c["ref"])[:5]-q),u[:5],prev[:5],c["age"]]
            result.append(dict(origin=r["id"],kind=o["kind"],key=np.asarray(c["key"]).tolist(),rich=rich.tolist()))
    return result


def seal():
    ROOT.mkdir(exist_ok=True)
    natural=[r for r in _read(data.CORPUS)["rows"] if r['source']!='family']
    if len(natural)!=46:raise ValueError("Require the complete natural practice census")
    train=examples(natural)
    spec=dict(train=digest_json(train),roster=_hash(held.PLAN),code=_hash(Path(__file__)),
              input_provider=_hash(Path(data.__file__)),study="Use all 46 natural stock practice origins, omitting "
              "the separate generated families. Only current public camera/body, the stock command available at "
              "that same clock and its past commands are predictor inputs. Fit a 4D multinomial logistic model "
              "and a nonlinear nearest-neighbor short-fault predictor with 8,20,50 examples selected by "
              "leave-origin-out Brier on training. Score once on all 24 TT519 incumbent streaks. Compare early "
              "hazard ranking and Brier to training prevalence. Retrospective analysis; no policy action selected "
              "using held labels. Other faults are negatives for identifying own-half faults.")
    if PLAN.exists() and _read(PLAN)!=spec:raise ValueError("Changed risk study")
    _write(PLAN,spec)
    return train


def capture(core):
    seal(); data.worker([core])
    for i in range(24):
        src=held.ROOT/f"streak-{i:02d}-incumbent.json.gz";dest=ROOT/f"observed-{i:02d}.json"
        if dest.exists():
            if _read(dest)["tape"]!=_hash(src):raise ValueError("Changed signed tape")
            continue
        r=_read(src); observed=[]
        for n,p in enumerate(r["points"]):
            base=held.stock.base
            with patch.object(base.source,"far",base.local.partner):
                g=base.local.court.native(p["card"],p["shot"],"phased",forced=p["actions"])
            g["record"]["terminal"]=p["terminal"]
            if any(digest_json(g["record"][k])!=digest_json(p[k]) for k in ("events","actions","placements")):
                raise ValueError("Archived physical baseline did not replay")
            rows=data.stock_rows(g["record"]["public_demonstration"],data.M.WORLD[0][1][2:])
            v=data.pack(g["record"],rows,p["card"],i,p["shot"],sparse=True)
            observed.extend(examples([v]))
        _write(dest,dict(tape=_hash(src),protocol=_hash(PLAN),examples=observed));print(i,len(observed),flush=True)


def array(rows,k):return np.asarray([r[k] for r in rows])


def neighbor(X,y,Q,k):
    scale=np.std(X,axis=0);active=scale>1e-7
    d=cdist(Q[:,active]/scale[active],X[:,active]/scale[active],"sqeuclidean")
    closest=np.argsort(d,axis=1)[:,:k]
    dist=np.take_along_axis(d,closest,axis=1)
    w=np.exp(-dist/np.maximum(dist[:,-1:],1e-7))
    return ((w*y[closest]).sum(axis=1)+5*y.mean())/(w.sum(axis=1)+5)


def metrics(y,p):
    n=len(y);rank=rankdata(p)
    count=int(y.sum())
    auc=float((rank[y].sum()-count*(count+1)/2)/(count*(n-count))) if 0<count<n else None
    at_risk=np.argsort(-p,kind="stable")[:int(np.ceil(n*.20))]
    return dict(n=n,short=count,brier=float(np.mean((p-y)**2)),auc=auc,
                top_fifth_receives=len(at_risk),top_fifth_short=int(y[at_risk].sum()))


def grade():
    train=seal()
    held_rows=[e for i in range(24) for e in _read(ROOT/f"observed-{i:02d}.json")["examples"]]
    if set(array(train,"origin")) & set(array(held_rows,"origin")): raise ValueError("Repeated training origin")
    X=array(train,"rich");Q=array(held_rows,"rich"); Y=array(train,"kind")
    y=Y=="short"; truth=array(held_rows,"kind")=="short"; ids=array(train,"origin")
    costs={}
    for k in (8,20,50):
        probs=np.empty(len(train))
        for group in np.unique(ids):
            t=ids!=group;probs[~t]=neighbor(X[t],y[t],X[~t],k)
        costs[k]=metrics(y,probs)
    chosen=min(costs,key=lambda k:costs[k]["brier"])
    coef=data.fit_labels(array(train,"key"),np.array([data.KINDS.index(v) for v in Y]),ids)
    geo=softmax(np.c_[np.ones(len(Q)),array(held_rows,"key")]@coef,axis=1)[:,data.KINDS.index("short")]
    test={name:metrics(truth,prediction) for name,prediction in
          (("prevalence",np.full(len(Q),y.mean())),("geometry",geo),("local",neighbor(X,y,Q,chosen)))}
    test["prevalence"]["top_fifth_short"]=None  # Constant estimates do not rank individual balls.
    _write(ROOT/"results.json",dict(practice=costs,chosen=chosen,evaluation=test,protocol=_hash(PLAN)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["capture","grade"])
    p.add_argument("--core",type=int,default=0);args=p.parse_args()
    if args.action=="capture":capture(args.core)
    else:grade()

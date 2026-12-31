"""CL1985. A public, causal forecast through earlier physical activations."""
import gzip
import json
from pathlib import Path
from hashlib import sha256
from time import process_time

import numpy as np

from . import echo_rate_sources as prior
from .echo_rate_sources import law,ROOT,PLAN,desk

OUT=ROOT/"results.json.gz"


def pretrain(paths,auto=True):
    models={}
    counts={}
    for name,source in (("table",prior.table(paths)),("large",prior.steps()),
                        ("small",prior.smaller(prior.SMALL[0])),("p32",prior.smaller(prior.SMALL[1]))):
        models[name],counts[name]=prior.fit(source,auto)
    models["public"]=.5*models["large"]+.25*(models["small"]+models["p32"])
    models["mixed"]=.5*(models["public"]+models["table"])
    models["cold"]=np.zeros_like(models["mixed"])
    return models,counts


def stream(model,tape):
    t,sent,q,u=tape
    model.begin(q[0],np.zeros(3),t[0])
    pred=[]
    for k,(r,s) in enumerate(zip(u,sent,strict=True)):
        y=model.forecast(r,s,t[k]+1./30.)
        pred.append(y)
        model.measure(q[k+1],t[k+1])
    return np.array(pred)


def grade(errors,selector):
    v=np.abs(errors[selector])
    ef=errors[selector]@desk.LEVER*desk.TICK
    return dict(n=len(v),mae=float(v.mean()),joint=v.mean(0).tolist(),lift=float(abs(ef).mean()),
                within=int(np.sum(v.max(1)<=2.)),p95=float(np.percentile(v,95)))


def score(target,pred):
    y=np.vstack([q[1:] for _,_,q,_ in target])
    x=np.vstack(pred)
    du=np.vstack([np.diff(u,axis=0,prepend=np.zeros((1,3))) for *_,u in target])
    ids=np.concatenate([np.full(len(u),i+41) for i,(*_,u) in enumerate(target)])
    idx=np.concatenate([np.arange(len(u)) for *_,u in target])
    held=~np.any(du,axis=1)
    assert len(target)==18 and len(y)==413-len(target) and idx.max()>5
    sels=dict(all=idx>=0,first=idx<5,first8=(idx<5)&(ids>=51),late=idx>=5,
              held=held,active=~held,changed=(ids>=51),onset=idx==0)
    return {k:grade(x-y,j) for k,j in sels.items()}


def run():
    t0=process_time()
    paths={Path(__file__),PLAN,Path(prior.__file__),Path(law.__file__),Path(desk.__file__),
           Path(desk.desk.__file__),Path(desk.desk.fit.__file__),Path(desk.desk.fit.prior.__file__),
           Path("scripts/continual/opening_replay.py")}
    target=list(prior.target())
    reports={}
    runs={"hold":[q[:-1] for _,_,q,_ in target],
          "coast":[q[:-1]+np.diff(q[:-1],axis=0,prepend=q[:1]) for _,_,q,_ in target]}
    models={}
    for auto in (True,False):
        bank,counts=pretrain(paths,auto)
        for k,p in bank.items():
            name=k if auto else "response_"+k
            models[name]=p.tolist()
            for mode in ("fixed","reset","carry"):
                model=law.Memory(p,mode=mode,autoregressive=auto)
                runs[name+"_"+mode]=[stream(model,tape) for tape in target]
    for name,trials in runs.items():
        reports[name]=r=score(target,trials)
        if not name.startswith("response_") or name.endswith("_carry"):
            print(name,np.round([r[v]["mae"] for v in ("first","first8","held","all")]+
                                [r["first"]["lift"]],3),r["first"]["within"],flush=True)
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    pins.update(desk.desk.inputs()[3])
    data=dict(scores=reports,predictions={k:[a.tolist() for a in r] for k,r in runs.items()},
              acquired=models,counts=counts,cpu=process_time()-t0,pins=pins,external=prior.LOCKS)
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    run()

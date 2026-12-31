"""CL1975. Receipt and motion comparison with fixed trial times and setups."""
from pathlib import Path
from time import process_time
from hashlib import sha256
import json
import gzip
import numpy as np

from . import field_budget_train as study
from .field_budget_train import ROOT,GROUPS,c,d,model,train,motor,audit

OUT = ROOT/"test.json.gz"
SEED = 197531


def evaluate(drops,weights,group):
    with study.use(group):
        _,(dense,u,active,*_)=train.play(drops,weights,trace=True)
    world=c.Court(drops.params)
    actual=world.advance(u)
    np.testing.assert_array_equal(dense[:,:,-1,c.Q],actual[:,:,c.Q])
    after=world.advance(np.repeat(u[:,-1:],15,axis=1))
    rows=audit.measured(dense,u,active,after)
    du=np.diff(u[:,:,1:4],axis=1,prepend=np.zeros((len(u),1,3)))
    accel=np.diff(du,axis=1,prepend=np.zeros((len(u),1,3)))
    neg,pos,dv=model.bounds(group)
    assert abs(u).max()<=34. and (du>=-neg).all() and (du<=pos).all()
    assert (abs(accel[active])<=dv).all()
    for j,row in enumerate(rows):
        signed=du[j]
        positive=(signed>0)&(np.cumsum(signed<0,axis=0)==0)
        rates=signed[active[j]]
        row.update(low=signed.min(0).tolist(),high=signed.max(0).tolist(),
                   new_sign=positive.any(0).tolist(),new_position=(u[j,:,1:4]>0).any(0).tolist(),
                   first_rate=rates[0].tolist() if len(rates) else None,
                   exceed=bool(np.any(np.abs(signed)>8.)),at_limit=np.max(np.abs(u[j]),axis=0).tolist(),
                   acceleration=abs(accel[j,active[j]]).max(0).tolist() if len(rates) else None)
    return rows


def summarize(rows):
    return dict(audit.summary(rows),positive=sum(any(r["new_sign"]) for r in rows),
                dip=sum(any(r["new_position"]) for r in rows),past8=sum(r["exceed"] for r in rows),
                positive_joints=np.sum([r["new_sign"] for r in rows],axis=0).tolist(),
                low=np.min([r["low"] for r in rows],axis=0).tolist(),
                high=np.max([r["high"] for r in rows],axis=0).tolist())


def directional():
    from . import directional_response as data
    tapes,*_=data.desk.inputs()
    result=[]
    for j,t in enumerate(tapes[10:]):
        du=t.u
        result.append(dict(attempt=51+j,reads=len(du),negative=du.min(0).tolist(),positive=du.max(0).tolist(),
                           opening=((du>0)&(np.cumsum(du<0,axis=0)==0)).any(0).tolist(),
                           excursion=np.abs(du.cumsum(0)).max(0).tolist()))
    return result,[Path(data.__file__),Path(data.desk.__file__)]


def gates(a,b):
    return dict(pairs=a["runs"][1]>b["runs"][1],opening=a["runs"][0]>=b["runs"][0],
                measured=a["measured"][2]<=b["measured"][2])


def run():
    t0=process_time()
    trials,batch={},{}
    w0=np.load(audit.MOTORS["desk"])["weights"]
    for i,condition in enumerate(("desk","soft","broad","quick")):
        n=384 if not i else 128
        drops=d.draw(np.random.default_rng(SEED+i),n,60,condition)
        rows={};table={}
        for name in ("prior",*GROUPS,"pulse_same"):
            group="same" if name in ("prior","pulse_same") else name
            w=w0 if name=="prior" else np.load(study.path(name.split("_")[0]))["weights"]
            rows[name]=evaluate(drops,w,group)
            table[name]=s=summarize(rows[name])
            print(condition,name,s["runs"],s["strict"],s["powers"],s["peak"],s["positive"],s["past8"],
                  np.round(s["measured"],2),round(s["coast"],2),flush=True)
        trials[condition],batch[condition]=rows,table
    reference,sources=directional()
    inputs=[*sources,*[study.path(k) for k in GROUPS],study.PLAN,d.OLD,d.CURVES,audit.MOTORS["desk"],
            c.CPP,c.CPP.with_name("sliding_impact.inc"),c.CPP.with_name("fast_impact.cpp"),Path(__file__),
            *[Path(m.__file__) for m in (d,c,model,study,train,motor,audit)]]
    pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in inputs}
    selection={k:gates(batch["desk"][k],batch["desk"]["same"]) for k in GROUPS[1:]}
    result=dict(rows=trials,summary=batch,reference=reference,checks=selection,pins=pins,cpu=process_time()-t0)
    with OUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print(selection,result["cpu"])


if __name__=="__main__":
    run()

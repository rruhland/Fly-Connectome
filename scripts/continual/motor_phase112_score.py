"""Public A to B to A motion forecasting and comparison with equal past."""
from collections import deque
from pathlib import Path
from hashlib import sha256
from time import process_time
import gzip
import json
import sys

import numpy as np

from . import motor_phase112 as motion,echo_rate_sources as source
from .motor_phase112 import HZ,LO,HI,BASE,WIDTH,Sense,Update,Memory,update_trust,blend

ROOT=Path("artifacts/cl2112_motor_phase")
PLAN=ROOT/"PROTOCOL.md"
FIT=ROOT/"prior.json"
TAPE=ROOT/"traces.npz"
OUT=ROOT/"summary.json"
ROLES=("fixed","carry","reset","blend","cold","swapped","instant","lags","momentum")
VIEWS=("rotary","instant","lags")


def pins(paths):
    return {str(k):sha256(k.read_bytes()).hexdigest() for k in sorted(paths)}


def tapes(paths):
    root=Path("artifacts/cl2100_rally_random")
    for j in range(24):
        p=root/f"carry-{j}.json.gz"
        paths.add(p)
        for episode in json.load(gzip.open(p))["game"]["points"]:
            a=episode["obs"]
            if len(a)<2:
                continue
            t=np.arange(len(a))/60.
            q,ref=np.transpose(np.array([[r[2][1:4],r[3][1:4]] for r in a]),(1,0,2))*source.COUNTS
            yield t,None,q-q[0],ref[1:]-ref[0]


def seq(tape):
    t,_,q,refs=tape
    assert len(refs)+1==len(q)==len(t)
    return zip(t,q,np.vstack((np.zeros((1,3)),refs)),strict=True)


def mature(queue,t,q):
    while queue and t-queue[0][0]>=LO:
        then,pose,*payload=queue.popleft()
        if t-then<=HI:
            yield (q-pose)/(HZ*(t-then)),payload


def train():
    start=process_time()
    paths={Path(__file__),PLAN,Path(motion.__file__),Path(source.__file__)}
    traces=[]
    n=0
    for tape in source.table(paths):
        sensor=Sense()
        pending=deque()
        n+=1
        for t,q,ref in seq(tape):
            for y,(x,z) in mature(pending,t,q):
                traces.append((x,z,y))
            pending.append((t,q,*sensor.read(t,q,ref)))
    f,l,y=map(np.stack,zip(*traces))
    fits={}
    for name,data in zip(VIEWS,(f,f[:,:,:BASE],l),strict=True):
        w=[]
        for j in range(3):
            x=data[:,j]
            w.append(np.linalg.solve(96.*np.eye(x.shape[1])+x.T@x,x.T@y[:,j]).tolist())
        fits[name]=w
    print("trained",len(traces),n,process_time()-start,flush=True)
    with FIT.open("x") as f:
        json.dump(dict(models=fits,n=len(traces),bouts=n,pins=pins(paths),cpu=process_time()-start),
                    f,indent=2,allow_nan=False)
        f.write("\n")


def run(data,prior,check=False):
    w=np.array(prior["rotary"])
    reference=Memory(w) if check else None
    models=dict(fixed=Update(w),carry=Update(w),cold=Update(np.zeros_like(w)),
             swapped=Update(np.roll(w,1,axis=0)),instant=Update(prior["instant"]),
             lags=Update(prior["lags"]))
    trust=np.full((3,3),1./3)
    trials=[]
    for i,(label,tape) in enumerate(data):
        signals=Sense()
        models["reset"]=Update(w)
        pending=deque()
        if check:
            reference.begin()
        for j,(t,q,ref) in enumerate(seq(tape)):
            x,l=signals.read(t,q,ref)
            for y,(source_i,source_j,features,hypotheses,pred,before) in mature(pending,t,q):
                trials.append((label,source_i,source_j,pred,y,before))
                trust=update_trust(trust,hypotheses,y)
                for k,z in models.items():
                    if k!="fixed":
                        z.learn(features[k],y)
            features={k:x[:,:BASE] if k=="instant" else l if k=="lags" else x for k in models}
            result={k:z.predict(features[k]) for k,z in models.items()}
            hypotheses=np.array([result[k] for k in ("fixed","carry","reset")])
            result.update(blend=blend(hypotheses,trust),momentum=x[:,2])
            pred=np.array([result[k] for k in ROLES])
            if check:
                public=reference.read(t,q,ref)
                assert np.array_equal(public,result["blend"])
                assert np.array_equal(reference.trust,trust)
            pending.append((t,q,i,j,features,hypotheses,pred,trust))
    label,episode,ticks,prediction,actual,trusts=map(np.stack,zip(*trials))
    return dict(stage=label,episode=episode,tick=ticks,forecast=prediction,seen=actual,trust=trusts)


def stats(row):
    out={}
    step,which,forecast,target=(row[k] for k in ("stage","episode","forecast","seen"))
    residual=forecast-target[:,None,:]
    size=np.abs(residual)
    moves=abs(target)>.5
    reversal=moves&(abs(forecast[:,-1])>.5)&(forecast[:,-1]*target<0.)
    for label,pick in (("all",step==0),("first",which==0),("second_to_tenth",(which>=1)&(which<10)),
              ("later",(which>=10)&(step==0)),
              ("table_return",step==1),("table_first",which==18)):
        if not pick.any():
            continue
        def detail(x):
            if not len(x):
                return dict(n=0)
            return dict(n=len(x),mae=x.mean(axis=0).tolist(),p90=np.percentile(x,90,axis=0).tolist())
        allrows=size[pick].transpose(0,2,1)
        out[label]=dict(count=int(sum(pick)),all=detail(allrows.reshape(-1,len(ROLES))),
               moving=detail(allrows[moves[pick]]),turn=detail(allrows[reversal[pick]]),
               signed=residual[pick].mean(axis=(0,2)).tolist(),
               weights=row["trust"][pick].mean(axis=(0,2)).tolist())
    return out


def score():
    t=process_time()
    fit=json.loads(FIT.read_bytes())
    files=set(map(Path,fit["pins"]))
    assert pins(files)==fit["pins"]
    files.update({FIT,Path(source.desk.__file__),Path(source.desk.desk.__file__)})
    inherited=source.desk.desk.inputs()[3]
    b=[(0,d) for d in source.target()]
    assert len(b)==18 and sum(len(tape[0]) for _,tape in b)==413
    a=[(1,d) for d in tapes(files)]
    history=run(b+a,fit["models"],True)
    skip=run(a,fit["models"])
    ix=history["stage"]==1
    np.testing.assert_array_equal(history["seen"][ix],skip["seen"])
    np.testing.assert_array_equal(history["forecast"][ix,0],skip["forecast"][:,0])
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**history,retained=skip["forecast"])
    files.add(TAPE)
    result=stats(history)
    # Align episode indices for the identical return without desk movements.
    other=stats(dict(skip,episode=skip["episode"]+18))
    keep={k:v for k,v in other.items() if k.startswith("table")}
    delta=np.abs(history["forecast"][ix]-skip["forecast"])
    for label in ("first","later","all","table_first","table_return"):
        print(label,np.round(result[label]["all"]["mae"],3),result[label]["turn"]["n"],
                  np.round(result[label]["turn"].get("mae",[]),2),flush=True)
    cost=fit["cpu"]+process_time()-t
    print("retained",np.round(keep["table_return"]["all"]["mae"],3),"cpu",cost,flush=True)
    with OUT.open("x") as f:
        json.dump(dict(roles=ROLES,data=result,skip=keep,displacement=delta.mean(axis=(0,2)).tolist(),
            pins={**pins(files),**inherited},cpu=cost),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    {"fit":train,"score":score}[sys.argv[1]]()

"""What can we predict on the *next* drop? Independent public reissue."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json

import numpy as np
from . import drift_read136_train as app
from .drift_read136_train import motor,PROFILE,ROOT,study,delivery,fast
from .keep_motion135_screen import test

ROLES=("carry","off","opposite","fixed_plus","fixed_minus","reset","frozen")
SEED=2136720
BATCH=24
SCORE=ROOT/"results.npz"
REPORT=ROOT/"summary.json"


def verify(d,w,mode):
    s,u,m=app.run(d,w,True,mode)
    np.testing.assert_array_equal(s,app.run(d,w,False,mode))
    f=test.motor.raw
    count=0
    with fast.scope(PROFILE):
        for b,candidate in enumerate(w):
            for i,room in enumerate(u[b]):
                player=test.old.motor.Skill(candidate[:48],mode)
                memory=motor.Context()
                for j,rows in enumerate(room):
                    player.w=motor.condition(candidate,memory.read())
                    ticks=np.flatnonzero(rows[:,0])
                    stamps=iter(ticks)
                    arrived=None
                    measure=motor.Flow()
                    def read(weights,request,rate,ref,q,dq,age):
                        nonlocal arrived
                        tick=next(stamps)
                        if rows[tick,1]:
                            arrived=tick
                            measure.add(rows[tick,7],rows[tick,5])
                        assert arrived is not None
                        return f(weights,request,rate,ref,q,dq,(tick-arrived)/30.)
                    fast.source.train.observe(rows)
                    with patch.object(test.motor,"raw",read):
                        n=test.actions(rows,m[b,i,j],candidate[:72],mode,player,PROFILE)
                    assert n==len(ticks)
                    count+=n
                    test.grade(d,i,j,rows,s[b,i,j],PROFILE)
                    memory.add(measure.estimate())
    return count


def evidence(rows,tilt):
    # Only this diagnostic file reads the hidden installation angle.
    result=[]
    memory=motor.Context()
    for attempt,angle in zip(rows,tilt,strict=True):
        useful=attempt[(attempt[:,0]==1.)&(attempt[:,1]==1.)]
        f=motor.Flow()
        for x in useful:
            f.add(x[7],x[5])
        y=f.estimate()
        result.append([memory.mean,memory.n,y if y is not None else np.nan,
               np.rad2deg(angle),f.n,len(useful)])
        memory.add(y)
    return result


def compare(history):
    a,n,b,angle,views,count=history.reshape(-1,6).T
    valid=n>0
    k=valid&np.isfinite(b)
    x,y=a[k],b[k]
    return dict(all=len(a),has_flow=int(np.isfinite(b).sum()),previous=int(valid.sum()),
          paired=len(x),early_speed=np.percentile(y,[5,25,50,75,95]).tolist(),
          seen=np.percentile(views,[5,50,95]).tolist(),
          tilt_r=float(np.corrcoef(angle[k],x)[0,1]),speed_r=float(np.corrcoef(x,y)[0,1]),
          mean_error=[float(np.abs(y-z).mean()) for z in (x,0.,y.mean())],
          right=int(np.sum(np.sign(x)==np.sign(y))),positive=int(np.sum(y>0)))


def models(w):
    x=app.variants(w)
    a=np.tile(x[1],(2,1))
    a[0,:48]=motor.condition(w,1.)
    a[1,:48]=motor.condition(w,-1.)
    return np.vstack((x,a))


def main():
    t=process_time()
    files={Path(__file__),Path(test.__file__),Path(study.__file__)}
    w,decision,cpu=app.load(files)
    policies=models(w)
    checks={}
    for mode in ("carry","reset","frozen"):
        checks[mode]=verify(app.draw(SEED-1,8,3,True,True),
             policies if mode=="carry" else [policies[1]],mode)
        print(mode,checks[mode],flush=True)
    batches=[]
    history=[]
    for i in range(BATCH):
        d=app.draw(SEED+i,16,6,True)
        result,tape,_=app.run(d,policies,True)
        reset=app.run(d,policies[1],face="reset")
        frozen=app.run(d,policies[1],face="frozen")
        scores=np.concatenate([result,reset,frozen])
        np.testing.assert_array_equal(scores[:, :, :, 13],
                        np.broadcast_to(result[0,...,13],scores[...,13].shape))
        for k in (1,2,5):
            np.testing.assert_array_equal(scores[0,:,0],scores[k,:,0])
        np.testing.assert_array_equal(tape[0,:,0],tape[1,:,0])
        if i==0:
            np.testing.assert_array_equal(result[1],app.prior.run(d,w[:72])[0])
        batches.append(scores)
        # Same controls, different history. Describe just the unconditioned motor.
        history.extend(evidence(rows,p[:,108]) for rows,p in zip(tape[1],d.p,strict=True))
    data=np.concatenate(batches,axis=1)
    history=np.array(history)
    groups={}
    for key,mask in dict(all=np.ones(len(history),bool),negative=history[:,0,3]<0.,
              positive=history[:,0,3]>=0.).items():
        group=data[:,mask]
        groups[key]=dict(rows={k:study.summary(x) for k,x in zip(ROLES,group,strict=True)},
                changes={k:app.prior.earlier.compare(group[0],x)
                       for k,x in zip(ROLES[1:],group[1:],strict=True)},
                evidence=compare(history[mask]))
        print(key,[s["count"] for s in groups[key]["rows"].values()],groups[key]["evidence"],flush=True)
    with SCORE.open("xb") as f:
        np.savez_compressed(f,history=history,scores=data)
    with REPORT.open("x") as f:
        json.dump(dict(pilot=decision,checks=checks,groups=groups,
              pins=delivery.pins(files|{SCORE}),cpu=cpu+process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()

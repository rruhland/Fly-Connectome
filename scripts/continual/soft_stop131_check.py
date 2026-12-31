"""Reissue public actions separately from the physical grade and hold cost."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import face_lesson96_train as old
from .soft_stop131_train import (motor,fast,rig,base,delivery,SEED,HIGH,MIDDLE,STEPS,CHECK,parameters,
                                 draw,hold_check,run)
from .face_lesson96_train import play,c


def actions(rows,saved,w,mode,actor,profile):
    current=actor.start()
    frame=play.live.active.motor.Frame(1,"follow","side")
    base_weights=base.prior()
    count=0
    for j,row in enumerate(rows):
        active,fresh,h,v,x,dx,y,t=row[:8]
        if not active:
            assert not row[23:].any()
            continue
        count+=1
        q,dq,ref,u=row[8:20].reshape(4,1,3)
        delta=current.read(h,v,y,t,fresh,ref[0],u[0],q[0],dq[0])
        np.testing.assert_allclose(delta,row[20:23],atol=2.e-12,rtol=0.)
        e=frame.read(np.zeros(1),np.array([x]),np.array([dx]),np.array([bool(fresh)]))
        tgt=play.live.active.law.target(base_weights[84:],e,np.array([[.65,0.,0.,0.]]))
        weights=play.sample.trial.motor.modify(base_weights[36:84],[0.],base_weights[:36],
                                 ref,u,q,dq,np.array([h]),np.array([v]))
        weights[:,::12]+=delta
        before=frame.center.copy()
        raw=frame.rates(weights,ref,u,q,dq,np.array([h]),np.array([v]),tgt,np.array([True]))[0]
        z=motor.raw(w[48:],raw,u[0],ref[0],q[0],dq[0],j/30.-t)
        step=fast.projection(z,ref[0],u[0],profile)
        changed=step!=raw
        frame.center[0,changed]=before[0,changed]
        frame.last[0,changed]=0.
        np.testing.assert_array_equal(step,row[23:])
    np.testing.assert_allclose(saved,actor.save(),atol=2.e-12,rtol=0.)
    return count


def grade(d,i,j,rows,x,profile):
    u=np.zeros((STEPS,5))
    u[:,1:4]=rows[:,14:17]+rows[:,23:]
    assert np.max(abs(u))<=34 and np.max(abs(np.diff(u,axis=0)))<=profile[0]
    v=rows[rows[:,0]>0]
    assert np.max(abs(v[:,23:]-v[:,17:20]),initial=0)<=profile[1]
    trial=rig.Court(d.p[i,j],d.k[i],[0.]*3,**base.config(d,i))
    all_read=trial.advance(np.vstack([u,np.repeat(u[-1:],15,axis=0)])[None],dense=True)[0]
    np.testing.assert_array_equal(np.rint(all_read[:STEPS-1,-1,2:5]),rows[1:,8:11])
    end=int(x[14])
    assert end>0
    active=all_read[:end]
    hits=c.contacts(active)
    heights=play.lift.common_heights(active,c)
    for k,h in enumerate((.045,.025,.050),1):
        assert x[k]==play.lift.streak(hits,heights,h)
    held=all_read[end-1:end+15]
    z=held.reshape(-1,26)[21:,8]
    lo,hi=sorted([z[0],z[-1]])
    a,b=abs(np.diff(z)).sum(),abs(np.diff(held[:,-1,2:5],axis=0)).sum()
    np.testing.assert_allclose(x[19:23],[np.abs(u[end-1]-u[end-2]).max(),a*1000,b,
                                 1000*max(z.max()-hi,lo-z.min())],atol=2.e-10,rtol=0.)


def verify(d,w,profile,mode):
    s,u,m=run(d,w,profile,mode,True)
    np.testing.assert_array_equal(s,run(d,w,profile,mode))
    count=0
    with fast.scope(profile):
        for b,candidate in enumerate(w):
            for i,room in enumerate(u[b]):
                skill=old.motor.Skill(candidate[:48],mode)
                for j,rows in enumerate(room):
                    fast.source.train.observe(rows)
                    count+=actions(rows,m[b,i,j],candidate,mode,skill,profile)
                    grade(d,i,j,rows,s[b,i,j],profile)
    return count


def main():
    t=process_time()
    files={Path(__file__)}
    source=parameters(files)
    counts={}
    d=draw(SEED-3,8,2)
    candidate=source.copy()
    candidate[48:]=np.random.default_rng(SEED).normal(size=motor.N)
    for profile in (HIGH,MIDDLE):
        hold_check(d,source,profile)
        for mode in fast.MODES if profile==HIGH else ("carry",):
            key=str((profile,mode))
            counts[key]=verify(d,np.stack((source,candidate)),profile,mode)
            print(key,counts[key],flush=True)
    with CHECK.open("x") as f:
        json.dump(dict(counts=counts,check=str(Path(__file__).relative_to(Path.cwd())),
                    pins=delivery.pins(files),cpu=process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()

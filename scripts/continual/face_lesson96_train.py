"""Study the feedback, movement and outcome on the same training trajectories."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import face_lesson96_bank as fast,face_lesson96 as motor
from .face_lesson96_bank import ROOT,bank,rig,play,c,delivery,W

FIT=ROOT/"acquired.npz"
CHECK=ROOT/"checks.json"
PLAN=ROOT/"TRAIN.md"
SIZE=24
EPOCHS=320
ROOMS=8
OFFERS=4
SEED=2096100


def sources():
    return fast.sources()|{Path(__file__),Path(motor.__file__),Path(bank.es.__file__),PLAN}


def motions(rows,saved,skill,base):
    session=skill.start()
    frame=play.live.active.motor.Frame(1,"follow","side")
    steer=play.live.active.law
    skill39=play.sample.trial.motor
    mismatch=0
    for row in rows:
        active,fresh,h,v,x,dx,y,t=row[:8]
        if not active:
            assert not row[23:].any()
            continue
        q,dq,ref,u=row[8:20].reshape(4,1,3)
        change=session.read(h,v,y,t,fresh,ref[0],u[0],q[0],dq[0])
        np.testing.assert_allclose(change,row[20:23],atol=2.e-12,rtol=0.)
        evidence=frame.read(np.zeros(1),np.array([x]),np.array([dx]),np.array([bool(fresh)]))
        target=steer.target(base[84:],evidence,np.array([[.65,0.,0.,0.]]))
        weights=skill39.modify(base[36:84],[0.],base[:36],ref,u,q,dq,np.array([h]),np.array([v]))
        weights[:,::12]+=change
        step=frame.rates(weights,ref,u,q,dq,np.array([h]),np.array([v]),target,np.array([True]))[0]
        mismatch+=int(not np.array_equal(step,row[23:]))
    np.testing.assert_allclose(saved,skill.save(),atol=2.e-12,rtol=0.)
    return mismatch


def verify():
    t=process_time()
    d=fast.create(SEED-5,8,3)
    w=np.random.default_rng(SEED-7).normal(size=(2,W))
    w[0]=0.
    out={}
    for mode in fast.MODES:
        s,u,m=fast.run(d,w,mode,True)
        np.testing.assert_array_equal(s,fast.run(d,w,mode))
        mismatch=reads=0
        for a,b in enumerate(w):
            for i in range(8):
                skill=motor.Skill(b,mode)
                for j,rows in enumerate(u[a,i]):
                    mismatch+=motions(rows,m[a,i,j],skill,fast.prior())
                    reads+=int(sum(rows[:,0]))
                    actor=rig.Court(d.p[i,j],d.k[i],[0.]*3,**fast.config(d,i))
                    tape=np.zeros((1,len(rows),5))
                    tape[0,:,1:4]=rows[:,14:17]+rows[:,23:26]
                    assert np.max(abs(tape))<=34 and np.max(abs(rows[:,23:]))<=8
                    dense=actor.advance(tape,dense=True)[0]
                    np.testing.assert_array_equal(np.rint(dense[:-1,-1,2:5]),rows[1:,8:11])
                    result=s[a,i,j]
                    samples=dense[:int(result[-1])]
                    hits=c.contacts(samples)
                    heights=play.lift.common_heights(samples,c)
                    for threshold,k in ((.045,1),(.025,2),(.050,3)):
                        assert result[k]==play.lift.streak(hits,heights,threshold)
        print(mode,reads,mismatch,flush=True)
        out[mode]=dict(reads=reads,mismatch=mismatch)
        assert not mismatch
    with CHECK.open("x") as f:
        json.dump(dict(data=out,pins=delivery.pins(sources()),cpu=process_time()-t),f,indent=2)
        f.write("\n")


def fitness(y):
    value=y[...,0]
    return .23*value[:,:,0].mean(axis=1)+.77*value[:,:,1:].mean(axis=(1,2))


def train():
    t=process_time()
    d=json.loads(CHECK.read_bytes())
    pins=delivery.pins(sources())
    assert d["pins"]==pins
    es=bank.es.Population(np.zeros(W),np.random.default_rng(SEED-1),.85,SIZE)
    hist=[]
    for k in range(EPOCHS):
        d=fast.create(SEED+k,ROOMS,OFFERS,.78+.22*min(k/80.,1.))
        weights=np.vstack((es.proposals(),es.mean,np.zeros(W)))
        result=fast.run(d,weights)
        score=fitness(result)
        hist.append([*score[-2:],score[:-2].max(),es.scale,
                   *(int((row[...,1]>=h).sum()) for h in (1,2,3) for row in result[-2:])])
        es.update(score[:-2])
        if (k+1)%20==0:
            print(k+1,round(process_time()-t,2),np.sum(hist[-20:],axis=0).round(2),flush=True)
    with FIT.open("xb") as f:
        np.savez_compressed(f,w=es.mean,progress=np.array(hist),pins=json.dumps(
            delivery.pins(sources()|{CHECK})),cpu=process_time()-t)


if __name__=="__main__":
    {"verify":verify,"fit":train}[sys.argv[1]]()

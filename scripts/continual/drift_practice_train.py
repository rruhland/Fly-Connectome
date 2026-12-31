"""CL1983. Crossed hidden drift causes. Only delayed camera marks for adaptation."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import drift_practice_pilot as pilot, drift_practice_rate as motor
from .drift_practice_pilot import ROOT, c, d, audit

LEARN=ROOT/"LEARN.md"
BANK=ROOT/"practice.npz"
MODES=("static","fixed","feedback","posture")


def draw(seed,n,length=40,*,lively=True):
    rng=np.random.default_rng(seed)
    a=d.draw(rng,n,length,"desk")
    b=d.draw(rng,n,length,"desk")
    p=a.params
    cause=rng.integers(0,3,size=n)
    sign=rng.choice([0,-1,1],n,p=(.20,.32,.48))
    mix=np.array([1.,0.,.5])[cause]
    p[:,108]=np.deg2rad(rng.uniform(-.90,.90,n)+mix*sign*rng.uniform(3.,5.,n))
    spin=-(1.-mix)*sign*rng.uniform(20.,31.,n)
    if lively:
        p[:,109]=rng.uniform(.535,.754,n)
    p[:,138]+=spin
    normal=c.stationary(p[0],(0.,0.,.21),tilt=0.)[121:124]
    x,y,z=normal
    h=np.hypot(x,z)
    p[:,121:124]=np.cos(p[:,108,None])*normal+np.sin(p[:,108,None])*[-x*y/h,h,-z*y/h]
    q=p.copy()
    q[:,115:121]=b.params[:,115:121]
    q[:,138:141]=b.params[:,138:141]
    q[:,138]+=spin
    b=replace(b,params=q,delay=np.clip(a.delay+rng.integers(-4,5,n),20,52),scale=a.scale)
    return a,b,np.stack((sign,cause),axis=1)


class Side(d.Side):
    """Also observe projected horizontal travel on the same optical frames."""
    def __init__(self,drops,start,seed):
        super().__init__(drops,start)
        self.noisex=np.random.default_rng(seed).normal(0.,1.45,drops.errors.shape)
        self.xs=np.repeat(self.optics(start)[:,None],61,axis=1)

    @staticmethod
    def optics(a):
        def right(u):
            far=.49-u[...,0]-.079*(u[...,2]-.152)
            return 565.*(u[...,1]+.043)/np.maximum(.025,far)
        return right(a[...,c.BALL])-right(a[...,c.FACE])

    def evidence(self,t):
        gap,speed,active=self.read(t)
        right=np.round(self.xs[self.lanes,60-self.delay]+self.noisex[:,t])*self.scale
        return gap.copy(),np.where(self.since==0,right,np.nan),active.copy()

    def record(self,block):
        super().record(block)
        self.xs[:,:41]=self.xs[:,20:]
        self.xs[:,41:]=self.optics(block[:,[0,1,2,3,*range(5,20),21]])


def first(a,w,seed):
    _,(data,u,flags,*_)=audit.train.play(a,w,trace=True)
    camera=Side(a,c.Court(a.params).start,seed)
    records=[]
    for j,block in enumerate(data.transpose(1,0,2,3)):
        records.append(camera.evidence(j))
        camera.record(block)
    obs=tuple(np.stack(x,axis=1) for x in zip(*records))
    np.testing.assert_array_equal(obs[-1],flags)
    return motor.index(*obs),data,u,flags


def settled(p,offset):
    """Cheap practice-only equivalent of the full preparation and wait."""
    blank=p.copy()
    blank[:,111:114]=offset
    blank[:,115:118]=[0.,0.,22.]
    last=c.Court(blank).step(blank[:,110:115])
    q=p.copy()
    q[:,111:114]=offset
    q[:,121:124]=last[:,c.NORMAL]
    q[:,124:127]=last[:,c.FACE]-last[:,c.FLEX,None]*last[:,c.NORMAL]
    q[:,127]=q[:,126]
    return q


def advance(drops,w,bias,details=False):
    n,total=drops.errors.shape
    if details:
        world,p,cost=pilot.prepare(drops.params,bias)
        np.testing.assert_allclose(p,settled(drops.params,bias),atol=1.e-10,rtol=0.)
    else:
        p=settled(drops.params,bias)
        world=c.Court(p)
    a=world.start
    camera=d.Side(drops,a)
    start=np.rint(a[:,2:5])
    ref=bias.copy()
    prev=np.zeros_like(ref)
    rate=prev.copy()
    cmd=p[:,110:115].copy()
    logs=[] if details else None
    weight=np.ones(n)
    run=np.ones(n)
    score=np.zeros(n)
    for j in range(total):
        gap,speed,active=camera.read(j)
        q=np.rint(a[:,2:5])-start
        step=motor.response(w,bias,ref,rate,q,q-prev,gap,speed)
        step[~active]=0.
        score-=.00016*np.mean((step-rate)**2,axis=1)
        prev=q
        rate=step
        ref=ref+step
        cmd[:,1:4]=ref
        data=world.step(cmd,dense=True)
        if details:
            logs.append((data,cmd.copy(),active.copy()))
        a=data[:,-1]
        camera.record(data)
        ix,t=np.nonzero(data[:,:,c.CLOSING]>0)
        if len(ix):
            h=data[ix,t]
            # Simulation-only dynamic consequence used to train the direct rates.
            height=np.maximum(h[:,17],0.)**2/(2*9.81)
            near=np.clip(1.-(h[:,c.RADIUS]/.073)**2,0.,1.)
            lift=np.clip(h[:,c.LIFT]/.19,0.,1.)
            power=np.clip(h[:,c.LIFT]/.075,0.,1.)*np.clip((height-.027)/.024,0.,1.)
            value=.4*np.clip(height/.060,0.,1.25)+.31*near+.36*lift+.60*power
            first_hit=h[:,c.NUMBER]==1
            benefit=weight[ix]*value+run[ix]*power*1.05
            score[ix]+=np.where(first_hit,.15*value,np.where(h[:,c.NUMBER]<=6,benefit,0.))
            run[ix]*=np.where(first_hit,1.,.10+.90*power)
            weight[ix]*=np.where(first_hit,1.,.48+.42*power)
    score-=.0008*np.sum(np.abs(bias),axis=1)
    if not details:
        return score
    dense,u,active=(np.stack(x,axis=1) for x in zip(*logs))
    pilot.safe(u,active,p[:,110:115])
    held=world.advance(np.repeat(u[:,-1:],15,axis=1))
    dense[:,:,:,c.Q]-=world.start[:,None,None,c.Q]
    held[:,:,c.Q]-=world.start[:,None,c.Q]
    rows=audit.measured(dense,u-p[:,None,110:115],active,held)
    for i,row in enumerate(rows):
        row.update(bias=bias[i].tolist(),prepare=float(cost[i]),travel=float(abs(u[i]).max()))
    return rows


def initial():
    return np.load(audit.MOTORS["desk"])["weights"]


def bank():
    t0=process_time()
    blocks=[]
    w=initial()
    for j in range(12):
        a,b,meta=draw(198313+j,192,38)
        (signal,seen),*_=first(a,w,198331+j)
        blocks.append([b.params,b.delay,b.scale,b.errors,signal,seen,meta])
    values=dict(zip(("params","delay","scale","errors","signal","seen","label"),
                    [np.concatenate(x) for x in zip(*blocks)],strict=True))
    with BANK.open("xb") as f:
        np.savez_compressed(f,**values,cpu=process_time()-t0)
    print("practice",values["seen"].sum(),np.corrcoef(values["signal"],values["label"][:,0])[0,1],
          round(process_time()-t0,2),flush=True)


def path(mode):
    return ROOT/f"{mode}.npz"


def practice(mode,size=24,count=24,epochs=168):
    if mode not in MODES:
        raise ValueError(mode)
    t=process_time()
    rng=np.random.default_rng(198351)
    seed=np.r_[initial(),np.zeros(motor.DIM-motor.rates.DIM)]
    if mode=="posture":
        seed[-3:]=-4.
    es=audit.train.Population(seed,rng,sigma=.85,size=size)
    data=dict(np.load(BANK))
    trace=[]
    for k in range(epochs):
        j=rng.integers(0,len(data["params"]),count)
        drops=d.Drops(*(data[x][j] for x in ("params","delay","scale","errors"))).repeat(size+1)
        prior=np.vstack((es.mean,es.proposals()))
        w,offset=motor.select(np.repeat(prior,count,axis=0),np.tile(data["signal"][j],size+1),mode)
        score=advance(drops,w,offset).reshape(-1,count)
        value=.8*score.mean(1)+.2*np.quantile(score,.25,axis=1)
        trace.append([value[0],value[1:].mean(),es.scale])
        es.update(value[1:])
        if k%40==0 or k+1==epochs:
            print(mode,k,np.round(trace[-1],2),np.round(2.*es.mean[-3:],1),round(process_time()-t,2),flush=True)
    with path(mode).open("xb") as f:
        np.savez_compressed(f,weights=es.mean,history=trace,cpu=process_time()-t)


if __name__=="__main__":
    for mode in sys.argv[1:] or ("bank",*MODES):
        bank() if mode=="bank" else practice(mode)

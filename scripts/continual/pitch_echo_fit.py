"""CL2026. Compare memory vs feedforward corrections on matched drops."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import pitch_echo as policy, field_rates_train as search, edge_return_live as live

ROOT=Path("artifacts/cl2026_pitch_echo")
PLAN=ROOT/"PROTOCOL.md"
work=live.pilot.train.work
law=live.pilot.train.law
c=work.c
motor=work.motor


def simulate(data,p,rec=True,trace=False):
    n,steps=data.batch.errors.shape
    body=c.Court(data.batch.params)
    view=work.Side(data.batch,body.start,data.error)
    frame=motor.Frame(n,"follow","side")
    correction=policy.Readout(p,n,rec)
    params=live.coefficients("side")[0]
    ref=np.zeros((n,3))
    rate=ref.copy()
    prev=ref.copy()
    sample=body.start
    cmd=np.zeros((n,5))
    rows=[]
    for t in range(steps):
        gap,speed,on,offset,vx,fresh=view.read(t)
        obs=frame.read(data.tilt,offset,vx,on&fresh)
        target=law.target(params,obs,data.state)
        q=np.rint(sample[:,2:5])
        w=correction.apply(data.weights,ref,rate,q,q-prev,gap,speed,on)
        rate=frame.rates(w,ref,rate,q,q-prev,gap,speed,target,on)
        prev=q
        ref=ref+rate
        cmd[:,1:4]=ref
        dense=body.step(cmd,dense=True)
        view.record(dense)
        rows.append((dense,cmd.copy(),on.copy()))
        sample=dense[:,-1]
    dense,u,on=[np.stack(x,axis=1) for x in zip(*rows)]
    if trace:
        return dense,u,on
    return grade(dense,u,on)


def grade(dense,u,on):
    n,t=on.shape
    standard=work.prior.p.grade(dense,u,on)
    # Give feedback throughout an encounter, emphasizing margin on repeated
    # turns. Separate the moving face from the absolute height standard.
    h=(dense[:,:,:,c.CLOSING]>0.)&on[:,:,None]
    starts=h.reshape(n,-1).copy()
    starts[:,0]=True
    a=np.flatnonzero(starts)
    use=h.ravel()[a]
    valid=on[:,:,None]&(dense[:,:,:,c.LIVE]>0.)
    gap=((dense[...,c.BALL]-dense[...,c.FACE])*dense[...,c.NORMAL]).sum(axis=-1)-.026
    rel=np.maximum.reduceat(np.where(valid,gap,-1.).ravel(),a)[use]
    state=dense[h]
    i=np.nonzero(h)[0]
    z=state[:,c.NUMBER].astype(int)
    clean=(state[:,c.LIFT]>.05)&(rel>=.045)
    margin=((rel-.014)/.05).clip(0.,1.)*((state[:,c.LIFT]+.03)/.20).clip(0.,1.)
    margin*=1.-.32*(state[:,c.RADIUS]/.076)**2
    observed=np.zeros((2,n,t+2))
    observed[0,i,z]=clean
    observed[1,i,z]=margin
    consecutive=np.cumprod(observed[:,:,2:],axis=2).sum(axis=2)
    power,strict,smooth,cost=standard.T
    quality=(.45*power+.46*strict+.21*smooth+.58*consecutive[0]+.93*consecutive[1]
             +.75*(power>0)+.63*(power>1)+.42*(power>2)-1.6*cost)
    return np.column_stack([quality,power,strict,*consecutive,cost])


def sample(pool,rng,n,repeats):
    idx=rng.integers(0,len(pool.label),n)
    return pool.take(np.tile(idx,repeats))


def fit(name,cycles=120):
    path=ROOT/f"{name}.npz"
    if name not in ("memory","static") or path.exists():
        raise ValueError(name)
    start=process_time()
    data=work.pool("pilot",202650,39)
    rng=np.random.default_rng(202651)
    es=search.Population(policy.prior(),np.random.default_rng(202652),sigma=.75,size=20)
    curves=[]
    history=[]
    for j in range(cycles):
        b=sample(data,rng,14,es.n+1)
        p=np.vstack([es.mean,es.proposals()])
        values=simulate(b,np.repeat(p,14,axis=0),name=="memory").reshape(len(p),14,-1)
        marks=values[:,:,0]-.5*((values[:1,:,1]>0)&(values[:,:,1]<1))
        quality=marks.mean(1)
        history.append([*values[0].mean(0),quality.max(),es.scale])
        curves.append(p[0])
        es.update(quality[1:])
        if not (j%15) or j+1==cycles:
            print(name,j,np.round(history[-1],3),round(process_time()-start,2),flush=True)
    with path.open("xb") as f:
        np.savez_compressed(f,params=es.mean,curve=curves,metrics=history,cpu=process_time()-start)


if __name__=="__main__":
    fit(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 120)

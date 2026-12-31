"""Offline search over bounded hypothetical receipts from CL2049. No real interface."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import desk_stress49 as source, response_rate39_practice as grade
from .desk_stress49 import delivery
from .response_rate39_practice import c

ROOT=Path("artifacts/cl2057_desk_authority")
PLAN=ROOT/"PROTOCOL.md"
NPOP=24
STEPS=28
T=60


def records(files):
    paths=[source.ROOT/f"mjpg-same-{i}.json.gz" for i in range(source.N)]
    rows=[]
    for p in paths:
        d=delivery.read(p)
        rows.extend(d["rows"][h["row"]] for h in d["histories"]["carry"])
    files.update([*paths,Path(__file__),PLAN,delivery.fit.FIT,Path(source.__file__),
                 Path(grade.__file__),Path(delivery.__file__),Path(delivery.fit.__file__),
                 Path(delivery.sim.__file__),Path(delivery.sim.replay.__file__),delivery.sim.replay.SOURCE,
                 Path(c.__file__),c.CPP,c.CPP.with_name("sliding_impact.inc")])
    return rows


def bounds(cur, delta, raw):
    """Quantize target rates within displacement, rate and rate-change limits."""
    # Reserve room for future braking under the same active constraints.
    def side(x):
        return np.minimum(np.minimum(8,x),np.floor((x+4)/2).clip(4,None))
    lo=np.maximum(-side(cur+34),delta-4)
    hi=np.minimum(side(34-cur),delta+4)
    assert (hi>=lo).all()
    return np.clip(np.rint(raw),lo,hi)


def compile_rates(rates,starts,ends):
    n,w,_=rates.shape
    out=np.zeros((n,T,5))
    q=last=np.zeros((n,3))
    assert len(starts)==len(ends)==n
    for j in range(w):
        k=j+starts
        u=bounds(q,last,rates[:,j])
        last=np.where((k<ends)[:,None],u,0.)
        q=q+last
        out[np.arange(n),np.minimum(k,T-1),1:4]=q
    out[:,:,1:4]=np.where((np.arange(T)>=ends[:,None])[:,:,None],q[:,None,:],out[:,:,1:4])
    return out


def evaluate(p,arms,u,end):
    # The same movement is scored under each assumed response.
    n,b=len(u),len(arms)
    world=delivery.sim.Court(np.tile(p,(b,1)),np.repeat(arms,n,axis=0))
    horizon=int(end.max())
    trials=np.tile(u[:,:horizon],(b,1,1))
    grading=grade.Grade(n*b,horizon)
    q=np.zeros((n*b,horizon+1,5))
    stop=np.tile(end,b)
    for k in range(horizon):
        block=world.step(trials[:,k],dense=True)
        grading.add(block,k<stop)
        q[:,k+1]=block[:,-1,c.Q]
    h=grading.peaks[:,2:,:]
    value=grading.finish(trials,q)
    # Earlier directions are free. Reward repeated lifts with enough tolerance
    # at the center and discourage gratuitous measured acceleration.
    high=h[:,:4]
    v=np.clip((high[:,:,2]+.02)/.20,0.,1.)
    support=np.clip(high[:,:,1]/.060,0.,1.)
    center=np.clip(1.-(high[:,:,3]/.080)**2,0.,1.)
    smooth=np.prod(np.stack((v,support,.6+.4*center)),axis=0)
    graded=value[:,0]+.56*np.cumprod(smooth,axis=1).sum(1)+.22*center[:,0]*(v[:,0]>0.)
    y=np.column_stack([graded,value[:,1:4],grading.peaks[:,1,2],value[:,5]])
    return y.reshape(b,n,-1).transpose(1,0,2)


def reward(out):
    s=out[:,:,0]
    return .6*s.min(axis=1)+.4*s.mean(axis=1)


def explore(rows,arms,seed):
    active=[i for i,r in enumerate(rows) if r["active"]]
    n=len(active)
    p=np.array([rows[i]["params"] for i in active])
    u=np.array([rows[i]["command"] for i in active],float)
    start,end=np.asarray([[rows[i][k] for i in active] for k in ("start","end")])
    w=int((end-start).max())
    base=np.diff(u[:,:,1:4],axis=1,prepend=0.)
    v=base[np.arange(n)[:,None],(start[:,None]+np.arange(w)).clip(0,T-1)]
    initial=evaluate(p,arms,u,end)
    np.testing.assert_array_equal(initial[:,0,1],[rows[i]["combined"] for i in active])
    np.testing.assert_array_equal(initial[:,0,2],[rows[i]["combined50"] for i in active])
    prev=reward(initial)
    best=u.copy()
    values=initial.copy()
    rng=np.random.default_rng(seed)
    avg=v.copy()
    spread=np.ones_like(avg)*5.
    rank=6
    history=[]
    pop=NPOP
    for k in range(STEPS):
        # Explore at the actuator bandwidth with both shared and independent changes.
        z=rng.normal(size=(n,pop,w+4,4))
        a=sum(x*z[:,:,l:l+w] for l,x in enumerate((1.,2.,3.,2.,1.)))/np.sqrt(19.)
        d=.78*a[:,:,:,:3]+.625*a[:,:,:,3:]
        d[:,0]=0.
        noise=avg[:,None]+spread[:,None]*d
        trial=compile_rates(noise.reshape(-1,w,3),np.repeat(start,pop),np.repeat(end,pop))
        actual=evaluate(np.repeat(p,pop,axis=0),arms,trial,np.repeat(end,pop))
        scores=reward(actual).reshape(n,pop)
        leaders=np.argsort(-scores,axis=1,kind="stable")[:,:rank]
        idx=np.arange(n)
        im=scores[idx,leaders[:,0]]>prev
        which=(idx*pop+leaders[:,0])[im]
        prev[im]=scores[idx,leaders[:,0]][im]
        values[im]=actual[which]
        best[im]=trial[which]
        cohort=noise[idx[:,None],leaders]
        avg=.27*avg+.73*np.clip(cohort.mean(axis=1),-10.,10.)
        spread=np.clip(.45*spread+.55*cohort.std(axis=1),.55,7.)
        passes=values[:,:,1].min(axis=1)
        history.append([int((passes>=i).sum()) for i in [1,2,3,4]])
        if k%3==0 or k==STEPS-1:
            print(len(arms),k,history[-1],round(process_time(),2),flush=True)
    return dict(active=active,initial=initial.tolist(),final=values.tolist(),history=history,
                commands=best.astype(int).tolist())


def run(method):
    t=process_time()
    files=set()
    rows=records(files)
    laws=delivery.read(delivery.fit.FIT)["kernels"]
    assert method in ("nominal","joint")
    used=["same"] if method=="nominal" else list(source.CHOICES)
    data=explore(rows,np.asarray([laws[k] for k in used]),205700)
    delivery.store(ROOT/f"{method}.json.gz",dict(data,used=used,pins=delivery.pins(files),
                                              cpu=process_time()-t))


if __name__=="__main__":
    run(sys.argv[1])

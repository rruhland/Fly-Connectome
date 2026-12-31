"""Privileged test of residual motion, branching only after the eighth award."""
from pathlib import Path
from time import process_time
import numpy as np
from . import grip_cycle115_response as response
from .grip_cycle115_response import lab, score, c, delivery, ROOT

OUT=ROOT/"brake.json.gz"
ACTIVE=12
HOLD=15
LENGTH=ACTIVE+HOLD
N=40
ROUNDS=24


def branch(row,full):
    # Preserve the original actions up to and including the first tick when
    # eight awards are complete AND the original reference rate has stopped.
    t=row["stop"]+1
    while t<len(full[0]) and lab.powers(full[:,:t])[0]<8:
        t+=1
    assert t<=lab.HORIZON and lab.powers(full[:,:t])[0]>=8
    return t


def bounded(u0,raw):
    n=len(raw)
    if raw.shape!=(n,ACTIVE-2,3) or not np.isfinite(raw).all():
        raise ValueError("bad braking candidates")
    u=np.zeros((n,LENGTH,5))
    x=np.tile(np.asarray(u0[1:4],float),(n,1))
    v=x*0.
    def space(d):
        return np.minimum(8.,np.minimum(d,np.floor(.5*(d+4))))
    for j in range(ACTIVE):
        want=np.rint(raw[:,j]) if j<ACTIVE-2 else 0.
        v=np.clip(want,np.maximum(v-4,-space(34+x)),np.minimum(v+4,space(34-x)))
        x+=v
        u[:,j,1:4]=x
    assert not np.any(v)
    u[:,ACTIVE:]=u[:,ACTIVE-1:ACTIVE]
    return u


def summary(center):
    v=np.abs(np.diff(center))*1000
    held=center[22*ACTIVE:]
    limits=sorted([held[0],held[-1]])
    return dict(whole=float(v.sum()),held=float(v[22*ACTIVE:].sum()),
        deviation=float(np.max(abs(center-center[0]))*1000),
        excess=float(max(held.max()-limits[1],limits[0]-held.min())*1000))


def reduce(w,u0,z0,seed):
    mem=w.mem.copy()
    def probe(u):
        w.mem[:]=mem
        q=w.advance(u[None],dense=True).reshape(-1,26)
        center=np.r_[z0,q[:,8]]
        summary0=summary(center)
        rates=np.diff(u[:ACTIVE,1:4],axis=0,prepend=u0[None,1:4])
        magnitude=np.sqrt(np.mean(rates**2))
        late=abs(u[-1]-u0).sum()
        return summary0["whole"]+.9*summary0["held"]+1.5*magnitude+.085*late
    rng=np.random.default_rng(seed)
    best=np.tile(u0,(LENGTH,1))
    cost=probe(best)
    mu=np.zeros((ACTIVE-2,3))
    sigma=np.full_like(mu,6.)
    for step in range(ROUNDS):
        noise=rng.standard_normal((N,ACTIVE,4))
        bias=(noise[:,:-2]+2*noise[:,1:-1]+noise[:,2:])*.25
        raw=mu+(bias[:,:,:3]+bias[:,:,3:])*sigma
        u=bounded(u0,raw)
        values=np.array([probe(r) for r in u])
        elite=values.argsort()[:8]
        if values[elite[0]]<cost:
            cost,best=values[elite[0]],u[elite[0]].copy()
        mu=.7*raw[elite].mean(0)+.3*mu
        sigma=np.clip(.5*raw[elite].std(0)+.5*sigma,.85,8.)
    w.mem[:]=mem
    return best


def recover(x,k,model,choice,row,seed):
    u=np.zeros((lab.HORIZON,5))
    u[:,1:4]=row["command"]
    old=response.replay(x,k,model,choice,u)
    t=branch(row,old)
    w=response.start(x,k,model,choice)
    before=w.advance(u[None,:t],dense=True)
    np.testing.assert_array_equal(before,old[:,:t])
    passive=np.tile(u[t-1],(LENGTH,1))
    z0=before[0,-1,-1,8]
    best=reduce(w,u[t-1],z0,seed)
    out={}
    for key,tail in (("passive",passive),("counter",best)):
        tape=np.vstack([u[:t],tail])
        assert (np.abs(tape).max()<=34 and np.abs(np.diff(tape,axis=0)).max()<=8 and
                np.abs(np.diff(tape,axis=0,n=2)).max()<=4 and not np.any(np.diff(tape[t+ACTIVE-1:],axis=0)))
        d=response.replay(x,k,model,choice,tape)
        np.testing.assert_array_equal(before,d[:,:t])
        stop=t+ACTIVE
        stats=score.detail(d,tape,stop)
        compare=summary(np.r_[z0,d[0,t:,:,8].ravel()])
        assert abs(stats["held_travel"]-compare["held"])<1e-9
        out[key]=dict(**compare,**stats,powers=lab.powers(d),
                     hold_after_last=score.detail(d,tape,int(np.flatnonzero(
                         np.diff(tape,axis=0).any(1)).max()+2))["held_travel"])
    return dict(i=row["i"],j=row["j"],cut=t,command=best[:ACTIVE,1:4].astype(int).tolist(),**out)


def main():
    start=process_time()
    data=delivery.read(response.OUT)
    assert data["pins"]==delivery.pins(map(Path,data["pins"]))
    results={}
    for key,rows in data["rows"].items():
        group=[]
        for r in rows:
            if r["all"][0]<8:
                continue
            p,k,_,model=lab.source.source(r["i"],160)
            seed=211550+8*r["i"]+r["j"]
            group.append(recover(p[r["j"]],k,model,tuple(map(int,key)),r,seed))
        if group:
            results[key]=group
            print(key,len(group),round(process_time()-start,2),flush=True)
    delivery.store(OUT,dict(rows=results,cpu=process_time()-start,pins=delivery.pins(
        {Path(__file__),Path(response.__file__),response.PLAN,response.OUT})))


if __name__=="__main__":
    main()

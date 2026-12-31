"""CL1988. Acquire a feedback motor across synthetic variants of external recordings."""
from functools import lru_cache
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import echo_motion as motor, echo_rate_score as prior, field_rates_score as audit
from .field_rates_score import train,d,c

ROOT=Path("artifacts/cl1988_echo_motion")
PLAN=ROOT/"PROTOCOL.md"
MODES=("carry","fixed")


@lru_cache(maxsize=1)
def bank():
    return prior.json.load(prior.gzip.open(prior.OUT))["acquired"]


def model(name="large"):
    return np.array(bank()[name])


@lru_cache(maxsize=1)
def sources():
    """Response to unit steps at each sample. Only in synthetic training."""
    out=[]
    for key in ("large","small","p32"):
        m=prior.law.Memory(model(key),mode="fixed")
        m.begin([0]*3,[0]*3,0.)
        trace=[]
        for j in range(12):
            t=(j+1)/30.
            q=m.forecast([1]*3,(j+motor.PHASE)/30.,t)
            m.measure(q,t)
            trace.append(q)
        out.append(np.array(trace).T)
    return np.array(out)


def external(rng,n):
    """Interpolated step response and direction-dependent extra lags."""
    times=np.arange(1.,13.)
    proto=sources()
    select=rng.integers(0,len(proto),n)
    gain=rng.uniform(.76,1.01,size=(n,3,1))
    rate=rng.uniform(.75,1.35,(n,1,1))*rng.uniform(.82,1.25,(n,3,1))
    lag=rng.uniform(-.45,.55,(n,1,1))+rng.uniform(-.2,.65,(n,3,1))
    wave=rng.uniform(-.105,.105,(n,3,1))
    period=rng.uniform(2.6,6.,(n,3,1))
    z=proto[select]
    k=np.arange(1.,10.)

    def sample(t):
        # The simulator uses the first knot at the end of the first full
        # response interval, approximately two reads from issue.
        clock=np.maximum(0.,rate*(k+1.)-lag-t)
        y=np.array([np.interp(t,times,w,left=0.) for t,w in
                    zip(clock.reshape(-1,9),z.reshape(-1,12),strict=True)]).reshape(n,3,9)
        y+=wave*np.sin(2.*np.pi*clock/period)*np.exp(-k/4.)
        return gain*y

    base=sample(0.)
    drift=rng.uniform(-.42,.45,(n,3,1))
    positive=sample(drift)
    opening=sample(drift+rng.uniform(-.32,.5,(n,3,1)))
    return base,np.stack([positive-base,opening-base],axis=1)[:,:,:,:8]


def draws(rng,n,length=34,kind="external"):
    old=None
    for _ in range(2):
        source=kind if kind in ("desk","quick","broad","soft","lively") else "lively"
        a=d.draw(rng,n,length,source)
        p=a.params
        if old is None:
            if kind=="external":
                y,u=external(rng,n)
                p[:,31:58]=y.reshape(n,-1)
                p[:,144:192]=u.reshape(n,-1)
                p[:,109]=rng.uniform(.515,.797,n)
            elif kind=="firm_desk":
                a=d.draw(rng,n,length,"desk")
                p=a.params
                p[:,109]=rng.uniform(.658,.754,n)
            elif kind not in ("desk","quick","soft","lively","broad"):
                raise ValueError(kind)
            old=p.copy()
        else:
            p[:,:115]=old[:,:115]
            p[:,121:138]=old[:,121:138]
            p[:,141:]=old[:,141:]
        yield a


def reward(a,cmd,active,prev,total):
    """Practice scores only. Contacts may contribute through the sixth encounter."""
    effort=.00033*np.mean((cmd-prev)**2,axis=1)+.00005*np.mean(cmd**2,axis=1)
    score,weight,run=total
    score-=effort
    i,k=np.nonzero(a[:,:,c.CLOSING]>0)
    if len(i):
        h=a[i,k]
        rise=np.maximum(h[:,17],0.)**2/(2*9.81)
        near=np.clip(1.-(h[:,c.RADIUS]/.076)**2,0.,1.)
        lift=np.clip(h[:,c.LIFT]/.19,0.,1.)
        power=np.clip((rise-.026)/.023,0.,1.)*np.clip(h[:,c.LIFT]/.075,0.,1.)
        value=.43*np.clip(rise/.06,0.,1.35)+.27*near+.31*lift+.67*power
        first=h[:,c.NUMBER]==1
        scored=active[i]&(h[:,c.NUMBER]<=6)
        score[i]+=scored*np.where(first,.17*value,value*weight[i]+1.22*power*run[i])
        run[i]*=np.where(first,1.,.08+.92*power)
        weight[i]*=np.where(first,1.,.5+.4*power)


def flight(m,w,drops,details=False):
    n,total=drops.errors.shape
    world=c.Court(drops.params)
    camera=d.Side(drops,world.start)
    m.start()
    logs=[]
    scores=(np.zeros(n),np.ones(n),np.ones(n))
    desired=np.zeros((n,5))
    for t in range(total):
        height,speed,active=camera.read(t)
        u=motor.move(w,m,height,speed)
        u[~active]=0.
        prev=m.step
        desired[:,1:4]=m.ref+u
        expected=m.issue(desired[:,1:4])
        dense=world.step(desired,dense=True)
        camera.record(dense)
        err=m.measure(np.rint(dense[:,-1,2:5]))
        reward(dense,u,active,prev,scores)
        if details:
            logs.append((dense,desired.copy(),active.copy(),expected,err))
    if not details:
        return scores[0]
    dense,cmd,flag,pred,err=(np.stack(v,axis=1) for v in zip(*logs))
    held=world.advance(np.repeat(cmd[:,-1:],15,axis=1))
    rows=audit.measured(dense,cmd,flag,held)
    for i,r in enumerate(rows):
        j=r["start"]
        r.update(commands=cmd[i,:,1:4].tolist(),estimate=pred[i].tolist(),error=err[i].tolist(),
                 score=float(scores[0][i]),learning=float(np.linalg.norm(m.w[i]-m.prior)))
        assert r["travel"]<=34 and (abs(np.diff(cmd[i],axis=0))<=8).all()
        if r["active"]:
            r["early"]=float(abs(err[i,j:j+5]).mean())
    return rows


def path(mode):
    return ROOT/f"{mode}.npz"


def practice(mode,epochs=112,count=16,size=24,seed=198801):
    if mode not in MODES:
        raise ValueError(mode)
    t=process_time()
    rng=np.random.default_rng(seed)
    seed0=motor.extend(np.load(audit.MOTORS["quick"])["weights"])
    es=train.Population(seed0,rng,sigma=.76,size=size)
    trace=[]
    for k in range(epochs):
        shots=tuple(draws(rng,count))
        arms=np.repeat(np.vstack((es.mean,es.proposals())),count,axis=0)
        memory=motor.Monitor(model(),len(arms),mode)
        one,two=(flight(memory,arms,x.repeat(size+1)) for x in shots)
        scores=(.44*one+.56*two).reshape(size+1,count)
        val=.8*scores.mean(1)+.2*np.quantile(scores,.25,axis=1)
        trace.append([val[0],val[1:].mean(),es.scale])
        es.update(val[1:])
        if k%10==0 or k+1==epochs:
            print(mode,k,np.round(trace[-1],3),round(process_time()-t,2),flush=True)
    with path(mode).open("xb") as f:
        np.savez_compressed(f,weights=es.mean,history=trace,cpu=process_time()-t,seed=seed,
                            count=count,size=size)


if __name__=="__main__":
    for k in sys.argv[1:] or MODES:
        practice(k)

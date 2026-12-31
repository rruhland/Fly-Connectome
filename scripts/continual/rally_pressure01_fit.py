"""CL2101. Optical practice from prior public movements and timely departure velocity."""
from pathlib import Path
from copy import deepcopy
import numpy as np
from . import rally_pressure01_archive as stage
from .rally_pressure01_archive import ROOT,live,eye,checked,save,history
from . import rally_shift82 as inverse

PLAN=ROOT/"MOTOR.md"
WINDOWS=(8,12)
WIDTH=np.array([.087,.085,.098,.58,.78,.89,.45,.42,.36,.49,.41])
SPEED=np.array([.043,.031,.036,.047,.041])


def canonical(s,f):
    side=-1. if f[0]<0. else 1.
    q=s["q"]+np.array([.6,2.,1.25,.5,.6])*s["dq"]
    x=f*live.signs(side)[1]
    x[2]-=s["k"]/60.
    return np.r_[x,live.pose(side,q)],side


def convert(z,sign):
    ans=np.array(z)
    ans[:5]=live.pose(sign,z[:5])
    ans[5:10]*=live.signs(sign)[0]
    return ans


def trigger(s,risk,f):
    return (np.linalg.norm(risk)>.075 and .73<f[1]<1.57 and abs(f[0])<.48 and
            7.<f[2]*60.-s["k"]<39. and f[4]<-1.25)


def choose(body,maps,p,eligible=WINDOWS):
    for k in eligible:
        s=live.read(body,p,k)
        if s is None:
            continue
        risk,f=live.pulse(body,maps[k],s)
        if trigger(s,risk,f):
            x,side=canonical(s,f)
            return dict(k=k,risk=risk,f=f,x=x,side=side)
    return None


def learn(body,maps,p):
    z=eye.label(body,p["x"],p["q"])
    for k in maps:
        live.observe(body,maps[k],live.read(body,p,k),z)
    return z is not None


def ingredients(files):
    files.update([PLAN,Path(__file__),Path(inverse.__file__)])
    checked(stage.AUDIT,files)
    body=stage.prepare(files)
    keys,codes,speeds=[],[],[]
    lag=inverse.Inverse.empty()
    maps={k:eye.Map() for k in WINDOWS}
    for panel in stage.PRACTICE:
        for m,p,_,_,obs in stage.stream(panel,files):
            lag.update(p["q"],p["ref"])
            learn(body,maps,p)
            t=eye.label(body,p["x"],p["q"])
            if not m["won"] or t is None:
                continue
            v=live.outgoing(obs,t["contact"])
            if v is None or not 2.25<v[1]<5.5 or np.linalg.norm(t["error"])>.070:
                continue
            z=live.observed(t,p)
            for k in WINDOWS:
                if t["contact"]<k+6.:
                    continue
                s=live.read(body,p,k)
                key,side=canonical(s,t["f"])
                keys.append(key)
                codes.append(convert(z,side))
                speeds.append(v[1])
    return body,maps,lag,(np.array(keys),np.array(codes),np.array(speeds))


def anchor(data,x):
    keys,codes,speeds=data
    ref=[]; departure=[]; cost=[]
    for a in x:
        d=np.sum(((keys-a)/WIDTH)**2,axis=1)
        j=np.argpartition(d,15)[:15]
        w=np.exp(-1.5*d[j]/max(.5,np.median(d[j])))
        # Preserve one configuration family even where the same flight can be
        # returned from more than one posture.
        seed=codes[j[np.argmin(d[j])]]
        angle=np.linalg.norm(codes[j,:5]-seed[:5],axis=1)
        w*=np.exp(-1.8*angle**2)
        w/=w.sum()
        ref.append(w@codes[j]);departure.append(w@speeds[j]);cost.append(d.min())
    return np.asarray(ref),np.asarray(departure),np.asarray(cost)


def solve(body,limits,data,x,*,protect=True,n=23):
    """Offline finite optical fits from observed successful approaches."""
    seed,pace,support=anchor(data,x)
    arm,shift=body
    step,lo,hi=limits
    a0=np.column_stack((seed,np.full(len(x),.67),np.zeros(len(x)),np.full(len(x),.72)))
    unit=np.array([.54,.44,.50,.62,.58,.026,.023,.025,.025,.031,4.5,.10,.36,.33])
    f,q0=x[:,:6],x[:,6:]
    velocity=f[:,3:]
    accel=[0.,0.,-9.81]-.13*np.linalg.norm(velocity,axis=1,keepdims=True)*velocity
    ball=np.column_stack((f[:,0],np.full(len(f),-1.53),f[:,1]))
    cap=np.array([[.043,.042,.048,.046,.042],[.043,.027,.030,.036,.042]])
    dot=lambda a,b:(a*b).sum(1,keepdims=True)
    def objective(v):
        r=len(v)//len(x)
        def expand(a):
            return a if r==1 else np.repeat(a,r,axis=0)
        z=expand(a0)+v*unit
        q,dq,dt=z[:,:5],z[:,5:10],z[:,10:11]/60.
        t=60.*(expand(f[:,2:3])+dt)
        u=expand(velocity)+dt*expand(accel)
        p=expand(ball)+dt*(expand(velocity)+.5*dt*expand(accel))
        a,b=np.split(arm.pose(np.vstack((q,q+.01*dq))),2)
        norm=a[:,3:]*np.sign(a[:,4:5])
        center=a[:,:3]+shift
        gap=p-center
        depth=dot(gap,norm)
        tangent=gap-depth*norm
        motion=(b-a)*6000.
        drive=dot(motion[:,:3],norm)-dot(gap,motion[:,3:])*np.sign(a[:,4:5])
        out=.90*u+norm*(1.84*drive-1.77*dot(norm,u))
        duration=z[:,11:12]
        distance=-np.expm1(-.54*duration)/.54
        target=np.hstack((z[:,12:],.78+9.81*(duration-distance)/.54))
        mismatch=out-(target-p)/distance
        def debt(h):
            diff=q-h*dq-expand(q0)
            maxv=np.where(diff>0.,cap[1],cap[0])
            return np.maximum(0.,abs(diff)-maxv*np.maximum(1.,t-h-[.3,.65,.45,.25,.2]))
        bounds=np.vstack((q-3.*dq,q+1.5*dq))
        limit=bounds-np.clip(bounds,lo+.004,hi-.004)
        rim=center[:,2:3]-.76-.076*np.sqrt(np.maximum(0.,1.-norm[:,2:3]**2))
        pressure=np.minimum(0.,out[:,1:2]-np.clip(expand(pace[:,None]),3.,3.65))
        effect=np.hstack((mismatch/.15,pressure/.15)) if protect else (
               dq-expand(seed[:,5:10]))/.002
        return np.hstack(((depth-.022)/.0025,tangent/.015,effect,.76*v,
                          np.hstack(np.split(limit,2))/.009,debt(1.5)/.016,debt(3.)/.027,
                          np.maximum(0.,abs(dq)-.91*SPEED)/.0025,
                          np.minimum(0.,norm[:,1:2]-.64)/.02,
                          np.minimum(0.,rim-.031)/.012,motion[:,3:]/4.,
                          np.minimum(0.,t-7.)/.25,np.maximum(0.,t-35.)/.50))
    z=np.zeros((len(x),len(unit)))
    I=np.eye(len(unit))
    damping=np.full((len(x),1,1),3.)
    for _ in range(n):
        e=objective(z)
        probe=(z[:,None]+.0001*I).reshape(-1,len(unit))
        j=(objective(probe).reshape(len(x),len(unit),-1)-e[:,None])/.0001
        d=np.linalg.solve(j@j.transpose(0,2,1)+damping*I,j@e[:,:,None])[:,:,0]
        y=np.clip(z-d,-1.8,1.8)
        better=np.sum(objective(y)**2,axis=1)<np.sum(e*e,axis=1)
        z=np.where(better[:,None],y,z)
        damping=np.clip(damping*np.where(better,.43,4.)[:,None,None],.001,1.e7)
    return (a0+z*unit)[:,:11],np.sum(objective(z)**2,axis=1),support,pace

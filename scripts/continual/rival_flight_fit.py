"""CL2007. Predict likely miss direction from public measurements during a swing."""
from dataclasses import dataclass
import numpy as np

from . import rival_flight as action

OPT=np.array([0.,-.127,-.063])
SCALE=np.array([.033,.029,.9,.50,.55])
OPTIONS=[(0,0.),*( (k,g) for k in (0,1) for g in (.55,1.,1.55) )]


def geometry(opt,q):
    z=opt.pose(q)
    z[:,:3]+=OPT
    return z


def observations(opt,x,q,prior,ref,rates,side,f,k,stale=False):
    # One linearized crossing of a nominal blade. The rates are already
    # committed by the original actor; there is no candidate simulation.
    step=.08666666666666667
    pose=geometry(opt,(ref[:,None,:]+np.cumsum(rates[:,:10],1)*step)[:,6:10].reshape(-1,5))
    pose=pose.reshape(len(x),4,6)
    center=pose[:,2,:3]
    normal=pose[:,2,3:]
    delta=.5*(pose[:,3]-pose[:,1])
    t=10./60.
    vx=x[:,3]
    down=x[:,5]<0.
    g=9.8
    tau=np.maximum(0.,(x[:,5]+np.sqrt(x[:,5]**2+2.*g*np.maximum(x[:,2]-.78,0.)))/g)
    dt=t-np.minimum(t,tau)
    z=np.where(down,.78+.86*(g*tau-x[:,5])*dt-.5*g*dt*dt,x[:,2]+t*x[:,5]-.5*g*t*t)
    vz=np.where(down,.86*(g*tau-x[:,5])-g*dt,x[:,5]-g*t)
    b=np.c_[x[:,0]+vx*t*.9,x[:,1]+t*x[:,4]*.9,z]
    v=np.c_[.85*vx,.85*x[:,4],vz]
    if stale:
        # Estimate the same observation from the first, more distant cue only.
        remaining=f[:,2]-(k+10.)/60.
        b=f[:,:3].copy()
        b[:,2]=b[:,1]-remaining*f[:,5]-.5*g*remaining**2
        b[:,1]=-1.63-remaining*f[:,4]
        b[:,0]-=remaining*f[:,3]
        v=f[:,3:].copy()
        down=v[:,2]<0.
        x=f
    dot=lambda a,b:np.sum(a*b,axis=-1)
    gap=b-center
    rel=v/60.-delta[:,:3]
    closing=dot(rel,normal)+dot(gap,delta[:,3:])
    time=np.clip((dot(gap,normal)-.026)/np.maximum(.02,-closing),-3.,3.)
    miss=gap+time[:,None]*rel
    lateral=np.c_[side*miss[:,0],miss[:,2]]/.03
    sym=np.column_stack([side,np.ones((len(q),3)),side])
    mirror=sym[:,:3]
    speed=delta[:,:3]*60
    out=v+(-1.72*dot(v-speed,normal))[:,None]*normal
    return np.column_stack((lateral,time,mirror*normal/.18,mirror*out,side*b[:,0]/.17,
         v*mirror,delta[:,3:]*mirror/.04,speed*mirror,down.astype(float),
         (q-ref)*sym/.07,(q-prior)*sym/.07,side*.5,side*x[:,3],x[:,5]))


def features(opt,p,stale=False):
    return observations(opt,*(p[k] for k in ("x","q","prior","ref","rates","side","f","k")),
                        stale=stale)


def reward(p):
    # The smooth changes learn their effect from paired interventions in
    # practice. A failed touch can still teach the direction to move.
    a=p["approach"]
    e=p["exit"]
    side=p["side"][:,None]
    miss=a[:,:,1:4]-a[:,:,4:7]
    y=np.stack([side*miss[:,:,0],miss[:,:,2]-.013,side*(e[:,:,2]+1.55*e[:,:,5]),
               e[:,:,3]+.55*e[:,:,4]-4.79,e[:,:,4]-3.51],-1)/SCALE
    y[:,:,2:]=np.where((e[:,:,1]>0)[:,:,None],y[:,:,2:],np.nan)
    return y


def trend(p,y):
    d=[]
    for i in range(5):
        # Blades with large miss distances are poor teachers for exit speed.
        ok=np.isfinite(y[:,:,i])
        ok&=ok[:,:1]
        if i>=2:
            ok&=p["exit"][:,:,0]<.069
            ok&=p["exit"][:,:1,0]<.069
            ok&=p["exit"][:,:,3]>1.
            ok&=p["exit"][:,:1,3]>1.
        dx=p["z"][ok]
        dy=(y[:,:,i]-y[:,:1,i])[ok]
        d.append(np.linalg.solve(dx.T@dx+60*np.eye(10),dx.T@np.clip(dy,-2.,2.)))
    return np.stack(d,axis=1)


def fit(X,p,eligible):
    bank={k:p[k][eligible] for k in ("z","side","approach","exit","legal")}
    y=reward(bank)
    slopes=trend(bank,y)
    x=X[eligible]
    mean=x.mean(0)
    x=x-mean
    predictions=[]
    for i in range(5):
        present=np.isfinite(y[:,0,i])
        if i>=2:
            present&=bank["exit"][:,0,0]<.069
            present&=bank["exit"][:,0,3]>1.
        a=x[present]
        b=np.clip(y[present,0,i],-3.,3.)
        reg=np.eye(a.shape[1])*18.
        reg[:2,:2]*=.045
        reg[2,2]*=.2
        coef=np.linalg.solve(a.T@a+reg,a.T@(b-b.mean()))
        predictions.append(np.r_[coef,b.mean()-coef@mean])
    return Memory(np.stack(predictions),slopes)


@dataclass(frozen=True)
class Memory:
    weights: np.ndarray
    effect: np.ndarray

    def estimate(self,x):
        return np.clip(self.weights[:,:-1]@x+self.weights[:,-1],-3.,3.)

    def control(self,x,kind):
        err=self.estimate(x)
        weights=np.array([1.,1.,.18,.30,.16] if kind else [1.,1.,0.,0.,0.])
        slope=self.effect
        loss=slope*weights
        # Store the response inverse in the prior. Common feedback magnitude
        # declines smoothly in the central part of the striking surface.
        raw=-np.linalg.solve(.18*np.eye(10)+loss@slope.T,loss)@err
        edge=np.linalg.norm(err[:2])
        active=max(np.clip((edge-.48)/.94,0.,1.),
                   np.clip((np.linalg.norm(err[2:])-.9)/1.1,0.,1.) if kind else 0.)
        return raw*(active/max(1.,np.linalg.norm(raw)/2.1,np.abs(raw).max()/1.4))


def commands(sample,nominal,model,x,options):
    cache={kind:model.control(x,kind) for kind in {k for k,g in options}}
    z=[cache[k]*g for k,g in options]
    return action.drive(nominal,sample.k,sample.side,z)

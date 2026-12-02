"""Direct learned preparation from normal observations. No forecast or teacher imports."""
import numpy as np

DT=1/60.
LANE=5
FEATURES=31
RIDGE=.18
LIMIT=.35
SUPPORT=2.45
GATE_CLOCKS=32
SHIFT=np.array([-1.,1.,-1.,1.,-1.])


def command(reference, target, stride, low, high):
    return np.clip((np.clip(target,low,high)-reference)/stride,-.8,.8)


def robust(notes):
    return any(rec.get('chosen') and rec.get('robust')==2 for rec in notes)


def optical(x):
    return (x-np.array([0.,-.65,.95,0.,-3.8,0.]))/np.array([.48,.85,.31,1.8,2.4,2.4])


class PublicGate:
    """Episode timing depends only on two actual optical packet clocks and stock notes."""
    def __init__(self,ready):
        self.ready=np.asarray(ready)[:LANE]
        self.reset()

    def reset(self):
        self.old_joint=None
        self.velocity=None
        self.fresh=None
        self.coherent=None
        self.last_inbound=None
        self.closed=False
        self.opened=None

    def observe(self,t,eye,x,q,ref,stock,notes):
        q=np.asarray(q)[:LANE]
        before=self.old_joint;self.old_joint=q.copy()
        self.velocity=(q-before)/DT if before is not None else None
        if self.closed or before is None:
            return None
        if robust(notes) or (x is not None and x[4]>.9 and self.opened is not None):
            self.closed=True
            return None
        e=eye.latest
        if x is None or e is None or x[4]>=-.9:
            return None
        xx=np.asarray(x)[:6]
        if not np.isfinite(xx).all():
            return None
        if t%2==0 and abs(e.time-t*DT)<.002:
            before_fit=self.fresh
            self.fresh=t,xx.copy()
            if before_fit is not None and 2<=t-before_fit[0]<=4:
                self.coherent=t,xx.copy(),before_fit[1]
                self.last_inbound=t
        if self.coherent is None or t-self.last_inbound>4:
            return None
        _,last,prior=self.coherent
        if self.opened is None:
            self.opened=t
        if t-self.opened>=GATE_CLOCKS:
            self.closed=True
            return None
        dq=self.velocity
        obs=optical(xx)
        speed_change=(last[3:]-prior[3:])/np.array([.55,.55,.8])
        lag=(np.asarray(ref)[:LANE]-q)/.115
        u=stock[:LANE]/.8
        # Direct observation/context features. No future flight, action phase,
        # active goal or physics/kinematics calculations are represented.
        phi=np.r_[1.,obs,speed_change,(q-self.ready)/.55,dq/3.5,lag,u,float(e.bounced)]
        if phi.shape!=(FEATURES,) or not np.isfinite(phi).all():
            return None
        return np.clip(phi,-3.,3.)


def group_features(groups):
    """Equal release, then equal rewarded receive, then equal visit weights."""
    X=[];Y=[];Z=[];early=[];group_ids=[]
    for i,episodes in enumerate(groups.values()):
        if not episodes:
            continue
        for ep in episodes:
            n=len(ep['features'])
            w=(n*len(episodes))**-.5
            X.extend(w*np.asarray(ep['features']));Y.extend(w*np.asarray(ep['residual']))
            Z.extend(ep['features']);early.extend(ep['early']);group_ids.extend([int(i)]*n)
    x=np.asarray(X).reshape((-1,FEATURES));y=np.asarray(Y).reshape((-1,LANE))
    return x,y,np.asarray(Z).reshape((-1,FEATURES)),np.asarray(early,bool),np.asarray(group_ids,int)


def fit(groups):
    x,y,support,_,labels=group_features(groups)
    return np.linalg.solve(x.T@x+RIDGE*np.eye(FEATURES),x.T@y),support[:,:7].copy(),labels


def supported(phi,support,labels,minimum=2):
    if len(labels)<minimum:
        return False
    distance=np.linalg.norm(support-phi[:7],axis=1)
    return len(np.unique(labels[distance<=SUPPORT]))>=minimum


def residual(phi,weights,support,labels,blind=False):
    if phi is None or not supported(phi,support,labels):
        return np.zeros(LANE)
    r=np.clip(phi@weights,-LIMIT,LIMIT)
    return SHIFT*np.roll(r,1) if blind else r

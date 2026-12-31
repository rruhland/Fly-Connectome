"""Prediction before the next request, using previous public motion alone."""
from collections import deque
from math import isfinite
import numpy as np

HZ=30.
LO=.055
HI=.087
FREQ=(2.,4.,6.)
BASE=3
WIDTH=BASE+4*len(FREQ)


def axes(x):
    v=np.array(x,dtype=float,copy=True)
    if v.shape!=(3,) or not np.isfinite(v).all():
        raise ValueError("expected three finite pitch values")
    return v


class Sense:
    """Fading movement history. Angles use nominal counts relative to a free origin."""
    def __init__(self):
        self.osc=np.zeros((2,3,len(FREQ)),complex)
        self.rates=np.zeros((6,2,3))
        self.last=None
        self.poles=np.array(FREQ)*2j*np.pi-1./.115
        self.records=deque()

    def read(self,t,q,ref):
        if not isfinite(t):
            raise ValueError("invalid read time")
        q,ref=axes(q),axes(ref)
        if self.last is None:
            v=np.zeros((2,3))
        else:
            old,pose,u=self.last
            dt=t-old
            if not .003<dt<.11:
                raise ValueError("unexpected feedback interval")
            delta=np.array([ref-u,q-pose])
            v=delta/(HZ*dt)
            self.osc*=np.exp(self.poles*dt)
            self.osc+=delta[:,:,None]*np.exp(self.poles*(.5*dt))
        self.last=t,q,ref
        self.records.append((t,v))
        while len(self.records)>1 and self.records[1][0]<=t-.2:
            self.records.popleft()
        # Compare equal-width real histories, each lag as recent as that
        # point in time allowed. No interpolation toward an upcoming value.
        for k in range(6):
            earlier=t-(k+1)/HZ
            self.rates[k]=next((m for stamp,m in reversed(self.records) if stamp<=earlier+1.e-9),0.)
        common=np.column_stack(((ref-q)*.5,v.T))
        uv=self.osc.transpose(1,0,2).reshape(3,-1)*.45
        rot=np.column_stack((common,uv.real,uv.imag))
        taps=np.column_stack((common,self.rates.transpose(2,0,1).reshape(3,-1)))
        return rot,taps


class Update:
    """Independent per-axis RLS. Both sufficient statistics and output are retained."""
    def __init__(self,prior,strength=96.):
        self.w=np.array(prior,dtype=float,copy=True)
        if (self.w.ndim!=2 or self.w.shape[0]!=3 or self.w.shape[1] not in (BASE,WIDTH)
                or not np.isfinite(self.w).all() or not isfinite(strength) or strength<=0):
            raise ValueError("bad readout")
        self.p=np.broadcast_to(np.eye(self.w.shape[1])/strength,(3,self.w.shape[1],self.w.shape[1])).copy()
        self.n=0

    def predict(self,x):
        return (x*self.w).sum(axis=-1)

    def learn(self,x,y):
        e=y-self.predict(x)
        z=np.einsum("abc,ac->ab",self.p,x)
        gain=z/(1.+(x*z).sum(axis=1))[:,None]
        self.w+=gain*e[:,None]
        self.p-=gain[:,:,None]*z[:,None,:]
        self.n+=1


def update_trust(old,pred,y):
    # Share a little weight on every observation so a reliable former
    # model can become influential again after a context reversal.
    err=np.minimum(8.,abs(pred-y))
    p=old*np.exp(-.48*err)
    return .93*p/p.sum(axis=0)+.07/len(old)


def blend(pred,trust):
    return (pred*trust).sum(axis=0)


class Memory:
    """Carry recognition of actuator dynamics without being told the current task."""
    def __init__(self,prior):
        self.initial=Update(prior)
        if self.initial.w.shape!=(3,WIDTH):
            raise ValueError("need rotary trace prior")
        self.adapt=Update(prior)
        self.trust=np.full((3,3),1./3)
        self.begin()

    def begin(self):
        self.sense=Sense()
        self.recent=Update(self.initial.w)
        self.pending=deque()

    def read(self,t,q,ref):
        x,_=self.sense.read(t,q,ref)
        q=self.sense.last[1]
        while self.pending and t-self.pending[0][0]>=LO:
            then,old,context,Y=self.pending.popleft()
            if t-then<=HI:
                actual=(q-old)/(HZ*(t-then))
                self.trust=update_trust(self.trust,Y,actual)
                self.adapt.learn(context,actual)
                self.recent.learn(context,actual)
        hypotheses=np.array([model.predict(x) for model in (self.initial,self.adapt,self.recent)])
        self.pending.append((t,q,x,hypotheses))
        return blend(hypotheses,self.trust)

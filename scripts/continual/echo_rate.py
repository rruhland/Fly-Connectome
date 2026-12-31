"""CL1985. A joint step model that reads a variable-rate receipt history."""
import numpy as np

KNOTS=9
WIDTH=KNOTS+2


def cumulative(lags):
    """Linear interpolation between cumulative effects. Starts at zero."""
    pos=np.minimum(KNOTS,np.maximum(lags,0.)*30.)
    return np.maximum(0.,1.-abs(pos[...,None]-np.arange(1,KNOTS+1)))


def history(sent,increments,previous,next_read):
    """Inputs measured in seconds and encoder counts. Pre-write pulse has zero age."""
    delta=cumulative(next_read-sent)-cumulative(previous-sent)
    return increments.T@delta


class Memory:
    def __init__(self,prior,prior_count=256.,mode="carry",autoregressive=True):
        if np.shape(prior)!=(3,WIDTH) or mode not in ("carry","reset","fixed"):
            raise ValueError("unexpected response")
        self.initial=np.array(prior,dtype=float)
        self.mode=mode
        self.variance=1./prior_count
        self.autoregressive=autoregressive
        self.W=self.initial.copy()
        self.P=np.broadcast_to(np.eye(WIDTH)*self.variance,(3,WIDTH,WIDTH)).copy()
        self.pending=None

    def begin(self,q,reference,time):
        if self.pending is not None:
            raise RuntimeError("measurement missing")
        if self.mode=="reset":
            self.W=self.initial.copy()
            self.P[:]=np.eye(WIDTH)*self.variance
        self.read_time=float(time)
        self.ref=np.array(reference,dtype=float)
        self.q=np.array(q,dtype=float)
        self.last=np.zeros(3)
        self.times=[]
        self.increments=[]

    def feature(self,t):
        if self.pending is not None:
            raise RuntimeError("awaiting measurement")
        term=history(np.array(self.times),np.array(self.increments),self.read_time,t)
        y=np.column_stack((self.last,self.ref-self.q))
        if not self.autoregressive:
            y.fill(0.)
        return np.column_stack((term,y))

    def forecast(self,issued,when,horizon):
        if self.pending is not None or not self.read_time<=when<=horizon or horizon<=self.read_time:
            raise RuntimeError("unusable or out-of-order receipt")
        ref=np.array(issued,dtype=float)
        if not np.isfinite(ref).all() or ref.shape!=(3,):
            raise ValueError("unusable command")
        self.times.append(when)
        self.increments.append(ref-self.ref)
        self.ref=ref
        x=self.feature(horizon)
        self.pending=x
        return self.q+(x*self.W).sum(1)

    def measure(self,q,when):
        if self.pending is None or not when>self.read_time or when<self.times[-1]:
            raise RuntimeError("unexpected encoder reading")
        q=np.array(q,dtype=float)
        if not np.isfinite(q).all() or q.shape!=(3,):
            raise ValueError("unusable feedback")
        x=self.pending
        self.pending=None
        movement=q-self.q
        error=movement-(x*self.W).sum(1)
        if self.mode!="fixed":
            projected=np.einsum("ijk,ik->ij",self.P,x)
            amount=1.+np.sum(x*projected,axis=1)
            gain=projected/amount[:,None]
            self.W+=gain*error[:,None]
            self.P-=gain[:,:,None]*projected[:,None,:]
        self.q=q
        self.last=movement
        self.read_time=when
        while self.times and when-self.times[0]>KNOTS/30.:
            self.times.pop(0)
            self.increments.pop(0)
        return x,movement

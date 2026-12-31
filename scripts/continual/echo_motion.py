"""CL1988. Continuous body forecasts and online pitch control at 30 Hz."""
import numpy as np
from . import echo_rate as response, field_rates as rate


PHASE=.21
LAGS=np.arange(10)+1.-PHASE
EFFECT=response.cumulative(LAGS/30.)-response.cumulative((LAGS-1.)/30.)
WIDTH=rate.WIDTH+6
DIM=3*WIDTH


class Monitor:
    """One independent RLS per pitch and replica, controlled and updated in lockstep."""
    def __init__(self,prior,n,mode="carry",count=256.):
        if (np.shape(prior)!=(3,response.WIDTH) or not np.isfinite(prior).all() or
                mode not in ("carry","reset","fixed","swap","last","reverse")):
            raise ValueError("body monitor")
        self.n,self.mode=n,mode
        self.prior=np.asarray(prior,dtype=float).copy()
        self.inv=np.eye(response.WIDTH)/count
        self.w=np.broadcast_to(self.prior,(n,3,response.WIDTH)).copy()
        self.p=np.broadcast_to(self.inv,(n,3,response.WIDTH,response.WIDTH)).copy()
        self.pending=None
        self.opens=0

    def start(self):
        if self.pending is not None:
            raise RuntimeError("missing final measurement")
        if self.mode=="reset":
            self.w[:]=self.prior
            self.p[:]=self.inv
        if self.opens and self.mode=="swap":
            self.w=self.w[:,[1,0,2]].copy()
            self.p=self.p[:,[1,0,2]].copy()
        self.opens+=1
        self.moves=np.zeros((self.n,3,len(EFFECT)))
        self.q=np.zeros((self.n,3))
        self.dq=np.zeros_like(self.q)
        self.ref=np.zeros_like(self.q)
        self.step=np.zeros_like(self.q)

    def predict(self):
        """Hold trend and step sensitivity. The body is forecast unconditionally."""
        if self.pending is not None:
            raise RuntimeError("feedback required")
        w=self.w
        if self.mode=="reverse":
            w=self.prior*2.-self.w
        speed=self.dq
        gap=self.ref-self.q
        shift=0.
        impulse=0.
        velocity=0.
        # Three terms in a linear body convolution. Same readout at every read.
        for k in range(1,4):
            memory=self.moves[:,:,:-k]@EFFECT[k:]
            speed=(memory*w[:,:,:9]).sum(-1)+w[:,:,9]*speed+w[:,:,10]*(gap-shift)
            velocity=(EFFECT[k-1]*w[:,:,:9]).sum(-1)+w[:,:,9]*velocity+w[:,:,10]*(1.-impulse)
            shift=shift+speed
            impulse=impulse+velocity
            if k==1:
                initial=shift
        return initial,shift,impulse

    def issue(self,ref):
        if self.pending is not None:
            raise RuntimeError("missing encoder read")
        step=ref-self.ref
        self.moves[:,:,1:]=self.moves[:,:,:-1]
        self.moves[:,:,0]=step
        self.step=step
        self.ref=ref.copy()
        x=np.concatenate((self.moves@EFFECT,self.dq[:,:,None],(ref-self.q)[:,:,None]),axis=-1)
        self.pending=x
        self.expect=self.q+np.sum(x*self.w,axis=2)
        return self.expect

    def measure(self,q):
        x=self.pending
        if x is None:
            raise RuntimeError("missing receipt")
        self.pending=None
        e=q-self.expect
        self.dq=q-self.q
        self.q=q.copy()
        if self.mode!="fixed" and (self.mode!="last" or self.opens==1):
            u=np.einsum("...ij,...j->...i",self.p,x)
            h=u/(1.+np.sum(x*u,axis=2,keepdims=True))
            self.w+=h*e[:,:,None]
            self.p-=h[:,:,:,None]*u[:,:,None,:]
        return e


def move(w,monitor,gap,speed):
    a=monitor
    x=rate.basis(a.ref,a.step,a.q,a.dq,gap,speed)
    first,hold,progress=a.predict()
    lag=np.clip((progress-.55)/.32,-1.65,1.65)
    extra=np.stack((first/5.,(hold-first)/8.,lag,lag*x[:,:,1],lag*x[:,:,2],
                    np.broadcast_to(hold.mean(1,keepdims=True)/12.,lag.shape)),axis=-1)
    z=np.concatenate((x,np.clip(extra,-2.5,2.5)),axis=-1)
    raw=np.sum(w.reshape(-1,3,WIDTH)*z,axis=2)
    return rate.bound(raw,a.ref,a.step)


def extend(w):
    return np.pad(np.asarray(w).reshape(3,-1),((0,0),(0,WIDTH-rate.WIDTH))).ravel()

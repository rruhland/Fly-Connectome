"""CL231. Estimate the discrepancy between a shifted demonstration and its execution."""
import numpy as np
from . import path_condition as path


def interpolate(q,t):
    i = int(np.floor(t))
    assert 0<=i<len(q)-1
    return q[i] if i==t else q[i]+(q[i+1]-q[i])*(t-i)


def features(r,initial,clock,delta,limits,source):
    """Prior stroke and requested joint motion only. No new encoder outcomes."""
    stride,lo,hi = limits[:,:5]
    t = 60*r['t']
    now = t+60*clock
    assert now>0
    u = path.adapt(r,delta,clock,initial[5:],limits)
    actual = initial[5:]+np.cumsum(np.vstack((np.zeros(5),stride*u)),axis=0)
    lag = np.arange(17)
    a = path.sample(r['r'],t-lag)
    b = path.sample(actual,now-lag)
    effective = b-a
    # A missing part of the requested shift may persist after a saturated turn.
    error = (effective-delta)/.10
    vel = np.diff(a,axis=0)/.07
    run = (a[:1]-a[1:])/.1
    phase = np.sin(np.pi*(now%1.))
    base = np.vstack([delta/.1,(initial-r['initial']).reshape(2,5),
                      np.full(5,clock*10),np.full(5,phase),np.ones(5)])
    x = np.vstack([base,error,error[1:]*np.abs(vel),error[1:]*np.tanh(run),
                   .2*phase*vel[:6],.2*np.tile(error[:3].reshape(-1,1),(1,5))])
    return dict(x=x.T,source=source,target=source+delta,endpoint=source+effective[0],
                recent=source+effective[:6].mean(0),tick=now)


class Response:
    def __init__(self):
        self.xx = self.xy = self.coef = None
        self.n = 0

    def observe(self,x,error):
        if not np.isfinite(error).all():
            return
        if self.xx is None:
            self.xx = np.tile(2.*np.eye(x.shape[1]),(5,1,1))
            self.xy = np.zeros_like(x)
        self.xx += x[:,:,None]*x[:,None,:]
        self.xy += x*error[:,None]
        self.coef = None
        self.n += 1

    def predict(self,x):
        if self.coef is None:
            self.coef = np.linalg.solve(self.xx,self.xy[:,:,None])[:,:,0]
        return np.sum(x*self.coef,axis=-1)

"""CL1406. Predict next encoder changes and reversal risk from public receipts."""
import numpy as np
from .servo_profile import Profile
from .cross_axis import STEP

WINDOW = 512


def quantile(samples,weights,prob):
    order = np.argsort(samples,axis=0,kind='stable')
    sorted_w = np.take_along_axis(weights,order,axis=0)
    rank = (sorted_w.cumsum(0)<prob*sorted_w.sum(0)).sum(0)
    return np.take_along_axis(samples,order,axis=0)[rank,np.arange(3)]


def describe(values,weights,previous):
    median = quantile(values,weights,.5)
    lo = quantile(values,weights,.05)
    hi = quantile(values,weights,.95)
    # Round outward by half a count to allow for encoder quantization.
    event = (values*previous<0)&(abs(values)>=1.5)
    risk = (weights*event).sum(0)/weights.sum(0)
    return np.stack([median,lo-.5,hi+.5,risk])


class Distribution:
    def __init__(self):
        self.profile = Profile()
        self.history = np.empty((0,3,10))
        self.reset()

    def reset(self):
        self.profile.body.reset()
        self.last = self.x = self.forecast = None
        self.u = self.previous = self.velocity = np.zeros(3)

    def tick(self,u,q):
        receipt = u,q
        u,q = np.asarray(u,float)/STEP,np.asarray(q,float)/STEP
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Expected three finite angles per reading')
        delta = q-self.last if self.last is not None else np.zeros(3)
        if self.x is not None:
            record = np.column_stack([self.x,delta,delta-self.forecast])
            self.history = np.concatenate([self.history[1-WINDOW:],record[None]])
        change = u-self.u
        forecast = self.profile.body.tick(*receipt)['adaptive']/STEP
        # Recent motion, tracking error, pending write and prior forecast.
        x = np.column_stack([delta,self.velocity,.5*(self.u-q),change*.5,self.previous*.5,
                             forecast,np.sign(delta)*2,np.sign(change)])
        self.last,self.previous,self.u,self.velocity,self.x,self.forecast = q,change,u,delta,x,forecast
        out = dict(point=forecast,velocity=delta)
        if not len(self.history):
            return out
        data = np.concatenate([self.history,-self.history])
        dist = ((data[:,:,:8]-x)**2).sum(2)
        k = min(len(data),25)
        near = np.argpartition(dist,k-1,axis=0)[:k]
        weight = 1/(1+np.take_along_axis(dist,near,axis=0))
        out['local'] = describe(forecast+np.take_along_axis(data[:,:,9],near,axis=0),weight,delta)
        out['similar'] = describe(np.take_along_axis(data[:,:,8],near,axis=0),weight,delta)
        out['pooled'] = describe(forecast+data[:,:,9],np.ones_like(dist),delta)
        return out

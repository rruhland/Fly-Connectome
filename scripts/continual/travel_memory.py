"""Compare two ways a servo could respond outside its previously observed range."""
import numpy as np


class Travel:
    """Causal command and encoder history, in counts relative to a fixed reference."""
    def __init__(self,span=16.):
        if not np.isfinite(span) or span<=0:
            raise ValueError('Invalid travel hypothesis')
        self.span = float(span)
        self.taps = np.zeros((2,10))
        self.weight = np.tile([0.,.15,.3,.25,.15,.05,.05,.05,0.,0.],(2,1))
        self.P = np.broadcast_to(np.eye(10)/16.,(2,10,10)).copy()
        self.loss = np.zeros(2)
        self.forecast = np.zeros(2)

    @property
    def probability(self):
        gap = np.clip(self.loss[1]-self.loss[0],-50.,50.)
        return float(1/(1+np.exp(gap)))

    def tick(self,issued,measured):
        if not np.isfinite([issued,measured]).all():
            raise ValueError('Expected finite counts')
        error = measured-self.forecast
        k = (self.P@self.taps[:,:,None])[:,:,0]
        variance = 1+(k*self.taps).sum(axis=1)
        cost = .5*(np.log(variance)+error**2/(1.5**2*variance))
        self.loss += cost
        self.weight += k*(error/variance)[:,None]
        self.P -= k[:,:,None]*k[:,None,:]/variance[:,None,None]
        delayed = self.taps[1,2]
        target = min(delayed+self.span,max(delayed-self.span,issued))
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = issued,target
        self.forecast = (self.weight*self.taps).sum(axis=1)
        return self.probability

    def soften(self):
        # Retain estimates while allowing later evidence to challenge both the
        # inferred lag and fitted impulse coefficients.
        self.loss = .5*np.minimum(10.,self.loss-self.loss.min())
        self.P *= 2.

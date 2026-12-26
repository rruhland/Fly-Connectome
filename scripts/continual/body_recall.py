"""Online response mixtures with separate stable signatures and adapting fits."""
import numpy as np

from . import setup_match
from .cross_axis import Response,STEP


def update(w,p,u,q,weight=1.):
    model = Response(dict(mean=w,P=p),'ordinary')
    taps = np.zeros((3,8))
    scale = np.sqrt(weight)
    for delta,y in zip(np.diff(u[:-1],axis=0,prepend=np.zeros((1,3))),np.diff(q,axis=0),strict=True):
        taps[:,1:] = taps[:,:-1].copy()
        taps[:,0] = delta
        model.update(taps*scale,y*scale)
    return model.w,model.p


class Recall:
    def __init__(self,bank,covariance,mode='both'):
        if mode not in ('both','fits','association','reset','single','lock','all'):
            raise ValueError(mode)
        self.mode = mode
        self.bank = bank if mode!='single' else {'mean':bank['mean']}
        self.weights = np.ones(len(self.bank))/len(self.bank)
        self.fits = [(w.ravel().copy(),np.array(covariance,float)) for w in self.bank.values()]
        self.locked = None

    def posterior(self,u,q):
        if self.locked is not None:
            return self.locked.copy()
        error = np.array([setup_match.errors(u,q,w).mean() for w in self.bank.values()])
        count = (len(u)-1)//3
        prior = .8*self.weights+.2/len(error)
        unscaled = prior*np.exp(-(error-error.min())*count/STEP)
        return unscaled/unscaled.sum()

    def predict(self,u,q):
        p = self.posterior(u,q)
        adapted = np.stack([update(w,cov,u,q)[0] for w,cov in self.fits])
        return p@adapted,p

    def commit(self,u,q):
        # Recompute once from the start of the activation, never counting the
        # prefix twice. Keep source signatures intact for later recognition.
        p = self.posterior(u,q)
        if self.mode not in ('reset','fits'):
            self.weights = p
        if self.mode=='lock' and self.locked is None:
            self.locked = np.eye(len(p))[p.argmax()]
            p = self.locked
        if self.mode not in ('reset','association'):
            self.fits = [update(w,cov,u,q,1. if self.mode=='all' else prob)
                         for (w,cov),prob in zip(self.fits,p,strict=True)]

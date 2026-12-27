"""A finite library of hypotheses about lag. Units are encoder counts."""
import numpy as np


def window(changes):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(changes,((7,0),(0,0))),8,axis=0)[:,:,::-1]


def acquire(pairs):
    """Learn from transitions alone, no arm parameters."""
    x = np.concatenate([window(u) for u,_ in pairs])
    y = np.concatenate([np.diff(q,axis=0) for _,q in pairs])
    if x.shape[:2]!=y.shape or y.shape[1]!=3:
        raise ValueError("Mismatched commands and read counts")
    return np.stack([np.linalg.solve(a.T@a+2.*np.eye(8),a.T@b)
                     for a,b in zip(x.transpose(1,0,2),y.T,strict=True)])


def normalize(weights):
    return weights/weights.sum(-1,keepdims=True)


class Library:
    """Joint marginals conditioned on completed observations. No identity labels."""
    def __init__(self,models,role='return'):
        self.models = np.asarray(models).transpose(1,0,2)
        if self.models.shape[::2]!=(3,8) or not np.isfinite(self.models).all():
            raise ValueError("Expected response hypotheses")
        self.role = role
        self.uniform = normalize(np.ones(self.models.shape[:2]))
        self.last = self.uniform
        self.bank = []

    def start(self):
        history = np.mean(self.bank,axis=0) if self.bank else self.uniform
        if self.role=='return':
            self.p = .3*self.uniform+.4*self.last+.3*history
        elif self.role=='recent':
            self.p = .3*self.uniform+.7*self.last
        elif self.role=='running':
            self.p = self.last.copy()
        elif self.role in ('reset','fixed'):
            self.p = self.uniform.copy()
        else:
            raise ValueError("Unknown mode")
        self.p = normalize(self.p)
        self.x = np.zeros((3,8))
        self.q = None

    def step(self,q,change=None):
        q = np.asarray(q,float)
        if q.shape!=(3,) or not np.isfinite(q).all():
            raise ValueError("Expected three finite readings")
        if self.q is not None and self.role!='fixed':
            # A heavy-tailed increment likelihood softens the effect of quantization
            # and delayed recoil. Preserve small support for a response change.
            residual = q-self.q
            error = residual[:,None]-self.pred
            self.p = normalize(self.p/(1.+.25*error**2)**1.5)
            if self.role!='running':
                self.p = .997*self.p+.003*self.uniform
        self.q = q.copy()
        if change is None:
            self.last = self.p.copy()
            self.bank.append(self.last)
            return
        if np.shape(change)!=(3,) or not np.isfinite(change).all():
            raise ValueError("Expected three issued changes")
        self.x[:,1:] = self.x[:,:-1].copy()
        self.x[:,0] = change
        self.pred = np.einsum('jab,jb->ja',self.models,self.x)
        next_step = np.einsum('jab,jb->ja',self.models[:,:,1:],self.x[:,:-1])
        now = (self.pred*self.p).sum(1)
        return np.stack([now,now+(next_step*self.p).sum(1)])


class Recursive:
    """Independent recursive fit with the same empirical mean and tap covariance."""
    def __init__(self,models):
        self.w = models.mean(0)
        self.p = np.stack([np.cov(a.T) for a in models.transpose(1,0,2)])
        self.p += np.eye(8)*.0025

    def start(self):
        self.x = np.zeros((3,8))
        self.q = None

    def step(self,q,change=None):
        if self.q is not None:
            error = q-self.q-(self.x*self.w).sum(1)
            gain = np.einsum('jab,jb->ja',self.p,self.x)
            den = 1.+(gain*self.x).sum(1)
            self.w += gain*(error/den)[:,None]
            self.p -= np.einsum('ji,jk,j->jik',gain,gain,1./den)
        self.q = q.copy()
        if change is not None:
            self.x[:,1:] = self.x[:,:-1].copy()
            self.x[:,0] = change
            y = (self.w*self.x).sum(1)
            return np.stack([y,y+(self.w[:,1:]*self.x[:,:-1]).sum(1)])

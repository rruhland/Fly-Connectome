"""CL1660. Condition on the current flight and the part shared across offers."""
from dataclasses import dataclass

import numpy as np

HORIZON = 6
WIDTH = 2*HORIZON
MODES = ('still','frozen','reset','carry','axes','wrong','all','mean')


def valid(p):
    return p.dx is not None and p.gap is not None


def anchor(frames):
    """A descending observation. Only this receipt and its predecessors matter."""
    seen = []
    for i,p in enumerate(frames):
        if not valid(p):
            continue
        if p.frame>p.read+1.e-6 or seen and p.frame<=seen[-1].frame:
            raise ValueError('invalid receipt')
        if (p.read>=0 and seen and p.frame-seen[-1].frame<=85
                and p.gap<4.5 and seen[-1].gap-p.gap>=.45):
            b,a = seen[-1],seen[-2] if len(seen)>1 else seen[-1]
            def velocity(u,v):
                return (v.dx-u.dx)*33.28/max(25.,v.frame-u.frame)
            # Only the observed optical slope, position and approach geometry.
            x = np.array([1.,p.dx,p.gap-3.,(p.gap-b.gap)+2.5,velocity(a,b)*4,
                          velocity(b,p)*4,(b.gap-a.gap)+2.,(p.frame-b.frame-33.)/20])
            return i,np.clip(x,-3.,3.)
        seen.append(p)
    return None


def observation(first,p):
    if p is None or not valid(p):
        return np.full(2,np.nan)
    return np.array([p.dx-first.dx,p.gap])


def positive(a):
    v,q = np.linalg.eigh((a+a.T)/2)
    return (q*v.clip(min=0.))@q.T


@dataclass
class Prior:
    w: np.ndarray
    total: np.ndarray
    shared: np.ndarray

    def serialize(self):
        return {k:v.tolist() for k,v in vars(self).items()}

    @classmethod
    def fit(cls, groups):
        x,y = map(np.array,zip(*(a for g in groups for a in g)))
        cols = []
        for label in y.T:
            ok = np.isfinite(label)
            a = x[ok]
            cols.append(np.linalg.solve(a.T@a+np.diag([.05]+[3.]*(x.shape[1]-1)),a.T@label[ok]))
        w = np.stack(cols,axis=1)
        z = y-x@w
        counts = np.zeros((WIDTH,WIDTH))
        cross = np.zeros_like(counts)
        j = 0
        for g in groups:
            a = z[j:j+len(g)]
            j += len(g)
            obs = np.isfinite(a).astype(float)
            a = np.nan_to_num(a)
            for part,mat in ((obs,counts),(a,cross)):
                mat += np.outer(part.sum(0),part.sum(0))-part.T@part
        observed = np.isfinite(z).astype(float)
        z = np.nan_to_num(z)
        cov = positive(z.T@z/np.maximum(1,observed.T@observed))
        # Shrink the off-diagonal covariance and leave sensor noise private.
        t = .90*cov+.10*np.diag(cov.diagonal())+.01*np.eye(WIDTH)
        L = np.linalg.cholesky(t)
        inv = np.linalg.inv(L)
        eig,U = np.linalg.eigh(inv@(cross/np.maximum(counts,1))@inv.T)
        shared = L@(U*np.clip(eig,0.,.85))@U.T@L.T
        return cls(w,t,shared)


class Belief:
    """Gaussian random effect across releases plus private movement uncertainty."""
    def __init__(self,prior,mode):
        self.total = prior.total
        self.shared = prior.shared
        if mode=='reset':
            self.shared = np.zeros_like(self.total)
        if mode=='all':
            self.shared = .95*self.total
        if mode=='axes':
            mask = np.equal.outer(np.arange(WIDTH)%2,np.arange(WIDTH)%2)
            self.shared = self.shared*mask
            self.total = self.total*mask
        self.mu = np.zeros(WIDTH)
        self.cov = self.shared.copy()
        self.begin()

    def begin(self):
        # Keep the marginal for the common effect. Drop the last flight.
        self.mean = self.mu.copy()
        self.var = self.cov+self.total-self.shared
        self.cross = self.cov.copy()

    def read(self,i,value):
        if not np.isfinite(value):
            return
        v = self.var[i,i]
        if v<=0.:
            raise ValueError('nonpositive variance')
        k,m = self.cross[:,i].copy(),self.var[:,i].copy()
        err = value-self.mean[i]
        self.mu += k*(err/v)
        self.mean += m*(err/v)
        self.var -= np.outer(m,m)/v
        self.cov -= np.outer(k,k)/v
        self.cross -= np.outer(k,m)/v


class Player:
    """Compare memory policies under identical public receipts."""
    def __init__(self,prior):
        self.prior = prior
        self.states = {m:Belief(prior,m) for m in ('reset','carry','axes','all')}
        self.errors = []

    def begin(self,x,gap):
        self.base = x@self.prior.w
        self.gap = gap
        self.index = 0
        for s in self.states.values():
            s.begin()
        self.reverse = Belief(self.prior,'carry')
        carry = self.states['carry']
        self.reverse.mu = -carry.mu.copy()
        self.reverse.cov = carry.cov.copy()
        self.reverse.begin()

    def read(self,pair):
        if self.index>=WIDTH:
            raise ValueError('extra observation')
        for value in pair:
            i = self.index
            err = value-self.base[i]
            for s in (*self.states.values(),self.reverse):
                s.read(i,err)
            self.index += 1
        if self.index==WIDTH and np.isfinite(pair).all():
            self.errors.append(pair-self.base[-2:])

    def predict(self):
        if self.index>=WIDTH:
            raise ValueError('target already observed')
        base = self.base[-2:]
        answers = {m:base+s.mean[-2:] for m,s in self.states.items()}
        answers.update(still=[0.,self.gap],frozen=base,wrong=base+self.reverse.mean[-2:],
            mean=answers['reset']+(np.mean(self.errors,axis=0) if self.errors else 0.))
        return {m:np.asarray(answers[m]).tolist() for m in MODES}

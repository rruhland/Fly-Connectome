"""CL1430. Recall prior movements by evidence that the same dynamics produced them."""
import math
import numpy as np

COUNT = 360/4096
# Independent linear dynamics for shoulder, elbow and wrist. Unknown per-axis
# residual noise with two prior degrees of freedom at one encoder count.
RIDGE = .25
VAR = COUNT**2
WIDTH = 6


def empty():
    return np.zeros((3,WIDTH,WIDTH))


def row(change,previous,error,velocity,older):
    return np.stack((change,previous,error,velocity,older),axis=1)


def gram(x,y):
    v = np.column_stack((x,y))
    return v[:,:,None]*v[:,None,:]


def solve(stats):
    d = stats.shape[-1]-1
    a = stats[...,:d,:d]+np.eye(d)*RIDGE
    b = stats[...,:d,d]
    return np.linalg.solve(a,b[...,None])[...,0]


def log_evidence(stats,n):
    """Integrated Gaussian regression, omitting terms linear in sample count."""
    stats = np.asarray(stats)
    d = stats.shape[-1]-1
    logdet = np.linalg.slogdet(stats[...,:d,:d]/RIDGE+np.eye(d))[1]
    residual = stats[...,d,d]-(stats[...,:d,d]*solve(stats)).sum(axis=-1)
    if np.any(residual< -1.e-6):
        raise ValueError('Invalid residual variance')
    a = 1+np.asarray(n,dtype=float)*.5
    gamma = np.fromiter(map(math.lgamma,a.flat),float,count=a.size).reshape(a.shape)
    return gamma-.5*logdet-a*np.log1p(np.maximum(0.,residual)/(2*VAR))


def weights(past,sizes,current,count):
    """Per-movement inclusion probabilities with equal prior odds."""
    scores = log_evidence(past+current,sizes+count)-log_evidence(past,sizes)-log_evidence(current,count)
    return 1./(1+np.exp(-np.clip(scores.sum(axis=-1),-50,50)))


class Trace:
    def __init__(self):
        self.u = self.q = self.v = self.du = np.zeros(3)
        self.pending = None
        self.stats = empty()
        self.commands = np.zeros((3,2,2))
        self.count = self.writes = 0

    def tick(self,u,q):
        u,q = np.array(u,float),np.array(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Expected three finite commands and encoder readings')
        dy = q-self.q
        if self.pending is not None:
            if np.any(self.pending) or np.any(dy):
                self.stats += gram(self.pending,dy)
                self.count += 1
            if np.any(self.pending[:,:2]):
                self.commands += gram(self.pending[:,1:2],self.pending[:,0])
                self.writes += 1
        elif np.any(q):
            raise ValueError('Use relative encoder readings')
        self.pending = row(u-self.u,self.du,self.u-q,dy,self.v)
        self.du,self.v,self.q,self.u = u-self.u,dy,q,u
        return self.pending


class Archive:
    """No labels in stored records. Keep a bounded chronological history."""
    def __init__(self,limit=64):
        self.limit = limit
        self.past = []

    def begin(self):
        self.trace = Trace()
        self.history = np.array([r.stats for r in self.past]).reshape(-1,3,WIDTH,WIDTH)
        self.commands = np.array([r.commands for r in self.past]).reshape(-1,3,2,2)
        self.n = np.array([r.count for r in self.past])[:,None]
        writes = np.array([r.writes for r in self.past])[:,None]
        self.cache = [(s,n,log_evidence(s,n)) for s,n in ((self.history,self.n),(self.commands,writes))]

    def tick(self,u,q):
        now = self.trace
        x = now.tick(u,q)
        sets = []
        for (past,n,old),(current,m) in zip(self.cache,((now.stats,now.count),(now.commands,now.writes)),strict=True):
            scores = log_evidence(past+current,n+m)-old-log_evidence(current,m)
            sets.append(1./(1+np.exp(-np.clip(scores.sum(axis=-1),-50,50))))
        self.mass,self.movement = sets
        w = np.stack([*sets,np.ones(len(self.past)),np.zeros(len(self.past))])
        data = now.stats+np.einsum('ij,jabc->iabc',w,self.history)
        pred = (solve(data)*x).sum(axis=-1)
        return dict(zip(('response','command','pool','reset'),pred,strict=True))

    def finish(self):
        if self.trace.count:
            self.past.append(self.trace)
            del self.past[:-self.limit]

"""CL1431. Learn which prior movements improve the next prediction."""
import numpy as np
from . import transfer_likelihood as baseline


def strength(v):
    return np.sqrt(np.mean(np.square(v),axis=-1))


def features(dynamics,command,first,past,n,age,change):
    a = strength(first)/baseline.COUNT
    b = strength(past)/baseline.COUNT
    distance = strength(first-past)/baseline.COUNT
    align = (past*first).mean(axis=1)/(baseline.VAR*(1+a*b))
    # Continuous, bounded summaries of earlier experience and the current request.
    balance = (np.log1p(n)-np.log1p(age))/4.
    size = np.log1p(a)/3.
    power = np.log1p(strength(change)/baseline.COUNT)/3.
    x = np.column_stack([np.ones(len(n)),balance,np.broadcast_to(size,n.shape),np.log1p(b)/3.,
                         np.log1p(distance)/3.,align,np.full(len(n),power),np.full(len(n),1/(1+age))])
    e = np.stack((dynamics,command),axis=1)-.5
    return np.hstack([x,e,e[:,0:1]*x[:,1:],e[:,1:2]*x[:,1:]])


class Skill:
    """Each label concerns the marginal benefit of one earlier record."""
    def __init__(self):
        self.memory = baseline.Archive()
        self.gram = np.eye(24)
        self.rhs = np.zeros(24)
        self.openings = []

    def begin(self):
        self.memory.begin()
        self.initial = None
        self.pending = None
        self.frozen = np.linalg.solve(self.gram,self.rhs)

    def tick(self,u,q):
        m = self.memory
        if self.initial is None:
            self.initial = np.array(u,dtype=float)
        current = m.trace
        obs = np.asarray(q)-current.q
        forecast = m.tick(u,q)
        if self.pending is not None:
            key,alone,joined = self.pending
            local = np.mean(abs(obs-alone))
            candidate = np.mean(abs(obs-joined),axis=1)
            gain = (local-candidate)/(local+candidate+baseline.COUNT)
            # One exchange can generate many correlated comparisons.
            self.gram += (key.T@key)/len(key)
            self.rhs += key.T@gain/len(key)
        keys = ('learn','between','no_evidence')
        if not m.past:
            return dict(forecast,**{k:forecast['reset'] for k in keys})
        x = current.pending
        key = features(m.mass,m.movement,self.initial,np.array(self.openings),m.n[:,0],current.count,x[:,0])
        joined = (baseline.solve(m.history+current.stats)*x).sum(axis=-1)
        self.pending = key,forecast['reset'],joined
        coef = np.linalg.solve(self.gram,self.rhs)
        simple = np.linalg.solve(self.gram[:8,:8],self.rhs[:8])
        scores = np.stack([key@coef,key@self.frozen,key[:,:8]@simple])
        self.importance = np.clip(.5+5*scores,0.,1.)
        data = current.stats+np.einsum('ij,jabc->iabc',self.importance,m.history)
        estimates = (baseline.solve(data)*x).sum(axis=-1)
        return dict(forecast,**dict(zip(keys,estimates,strict=True)))

    def finish(self):
        if self.memory.trace.count:
            self.openings.append(self.initial)
            del self.openings[:-self.memory.limit]
        self.memory.finish()

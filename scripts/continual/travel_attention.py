"""CL1842. Look up two-read movement from a causal sequence of public signals."""
import numpy as np


class History:
    def __init__(self):
        self.age = self.error = self.power = 0.
        self.pos = None
        self.u = np.zeros(3)
        self.requests = np.zeros((3,3))
        self.observed = np.zeros((2,3))

    def query(self,update,q):
        if np.shape(update)!=(3,) or np.shape(q)!=(3,) or not np.isfinite([update,q]).all():
            raise ValueError('Expected finite joint change and observation')
        if self.pos is None:
            self.pos = np.asarray(q,float)
            self.u = self.pos.copy()
        v = q-self.pos
        self.error += np.abs(v-self.requests[0]).sum()
        self.power += np.abs(v).sum()+np.abs(self.requests[0]).sum()
        self.pos = np.array(q,dtype=float)
        self.u += update
        self.requests[1:] = self.requests[:-1].copy()
        self.observed[1:] = self.observed[:-1].copy()
        self.requests[0] = update
        self.observed[0] = v
        gap = self.u-self.pos
        self.age += 1
        signature = np.r_[self.requests.ravel(),self.observed.ravel(),gap*.55]
        size = max(2.,float(np.linalg.norm(signature)))
        context = [2.*self.error/(self.power+2.),1./self.age]
        return signature,size,np.array(context)


def weights(d,k=7):
    """Nearest candidates, stable at repeated states, none if no eligible value."""
    if not np.isfinite(d).any():
        return np.empty(0,int),np.empty(0)
    valid = np.flatnonzero(np.isfinite(d))
    if len(valid)>k:
        kth = np.partition(d[valid],k-1)[k-1]
        valid = valid[d[valid]<=kth+1.e-10]
    raw = (.05+np.maximum(d[valid],0.))**-2
    return valid,raw/raw.sum()


def retrieve(d,targets,scale,eligible,relative):
    distance = np.where(eligible,d,np.inf)
    ix,w = weights(distance)
    if not len(ix):
        return np.zeros(3)
    y = targets[ix]
    if relative:
        y = y*np.clip(scale[ix],.25,4.)[:,None]
    return w@y


def distance(query,other):
    return np.maximum(np.sum(query*query,axis=1)[:,None]+np.sum(other*other,axis=1)
                      -2.*(query@other.T),0.)

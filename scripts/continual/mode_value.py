"""CL659. Shared difficulty and signed and symmetric effects of motor variation."""
import numpy as np
from .effect_modes import WEIGHTS

ACTIONS = np.column_stack((np.ones(len(WEIGHTS)),WEIGHTS,WEIGHTS**2))


class Design:
    def __init__(self,keys):
        self.center = keys.mean(0)
        self.scale = np.maximum(.01,keys.std(0))

    def __call__(self,key):
        state = np.r_[1.,np.clip((key-self.center)/self.scale,-3.,3.)]
        return np.outer(ACTIONS.ravel(),state).reshape(len(ACTIONS),-1)


class Regression:
    def __init__(self,x,y):
        n,m,d = x.shape
        penalty = np.diag(np.r_[np.ones(8),np.full(d-8,8.)])
        a = x.reshape(n*m,d)
        # One unit of total weight per practice arrival, including the prior.
        self.cov = np.linalg.inv((a.T@a+penalty)/m)
        self.beta = self.cov@(a.T@(y.ravel()-.5)/m)
        self.n = 0

    def copy(self):
        r = object.__new__(Regression)
        r.cov,r.beta,r.n = self.cov.copy(),self.beta.copy(),self.n
        return r

    def read(self,x):
        return (.5+x@self.beta).clip(0.,1.)

    def write(self,x,award):
        gain = self.cov@x
        scale = 1.+x@gain
        self.beta += gain*((float(award)-.5-x@self.beta)/scale)
        self.cov -= np.outer(gain,gain)/scale
        self.n += 1


def probabilities(scores,step):
    best = np.argmax(scores)
    p = 1./(len(scores)+10.*np.sqrt(step)*(scores[best]-scores))
    p[best] += 1.-p.sum()
    return p


def choose(scores,step,u,rule):
    if rule=='greedy':
        return int(np.argmax(scores))
    if rule=='uniform':
        return int(u*len(scores))
    if rule!='square':
        raise ValueError(rule)
    return min(len(scores)-1,int(np.searchsorted(probabilities(scores,step).cumsum(),u,side='right')))


def stream(prior,x,games,reveal,mode,*,rule='greedy',draws=None):
    if mode not in ('center','frozen','reset','online'):
        raise ValueError(mode)
    model = prior.copy()
    trace = []
    for j,z in enumerate(x):
        if mode=='reset' and (j==0 or games[j]!=games[j-1]):
            model = prior.copy()
        v = model.read(z)
        i = 0 if mode=='center' else choose(v,j+1,None if draws is None else draws[j],rule)
        paid = reveal(j,i)
        trace.append((i,model.n,float(v[i]),bool(paid)))
        if mode not in ('center','frozen'):
            model.write(z[i],paid)
    return model,trace

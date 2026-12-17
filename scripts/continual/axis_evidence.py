"""CL395. Independent evidence for each joint's command sources."""
import numpy as np
from . import direction_memory as base
from .direction_memory import I,CUT,revise,model

ROLES = tuple(k for k in base.ROLES if k!='polar')
CHANGES = np.vstack([np.zeros((1,5)),.2*I,-.2*I,.4*I,-.4*I])
PRIOR = np.full((5,len(CHANGES)),.5/(len(CHANGES)-1))
PRIOR[:,0] = .5
MAPS = np.repeat(I[None],5*len(CHANGES),axis=0)
MAPS[np.arange(len(MAPS)),np.repeat(np.arange(5),len(CHANGES))] += np.tile(CHANGES,(5,1))


def sense(body,limits,initial,issued,q,simple=False):
    if issued.shape!=(CUT,5) or q.shape!=(CUT+1,5):
        raise ValueError('Expected first six commands only')
    # Compare retrospective one-step predictions against the same measured
    # trajectory. Only the prediction at the perturbed output is scored.
    refs = model.reconstruct(MAPS,issued,initial,limits)
    p = model.forecast(body,q,refs,'simple' if simple else 'learned')
    mismatch = p.reshape(5,len(CHANGES),CUT-1,5)-q[2:]
    errors = np.einsum('ijki->ij',mismatch**2)
    return -.5*errors/.012**2


def update(prior,evidence):
    logp = np.log(prior)+evidence
    p = np.exp(logp-logp.max(axis=1,keepdims=True))
    return .98*p/p.sum(1,keepdims=True)+.02*PRIOR


def matrix(p,reverse=False):
    m = I+(-1 if reverse else 1)*(p@CHANGES)
    u,s,v = np.linalg.svd(m)
    return (u*np.clip(s,.65,1.45))@v


class Store:
    def __init__(self):
        self.prob = self.before = self.recent = PRIOR
        self.n = 0

    def read(self,evidence,role='carry'):
        if role=='empty':
            return I.copy()
        p = {'current':PRIOR,'recent':self.recent,'omit':self.before}.get(role,self.prob)
        if role!='prior':
            p = update(p,evidence)
        return matrix(p,role=='reverse')

    def write(self,evidence):
        self.before = self.prob
        self.prob = update(self.prob,evidence)
        self.recent = update(PRIOR,evidence)
        self.n += 1

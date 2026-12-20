"""CL684. Predict joint commands directly with measured movement as a query."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import expanded_effects as example
from .expanded_effects import prior,bridge,job

ROOT = Path('artifacts/cl684_body_attention')
ROLES = ('rolling','untouched','only','cue','body','reverse','rotate')


def read(x,y,w):
    gram = x.T@(w[:,None]*x)
    idx = np.arange(1,len(gram))
    gram[idx,idx] += .08
    return np.linalg.solve(gram,x.T@(w[:,None]*y))


class Neighborhood:
    def __init__(self,bank,key):
        dx = (bank.keys-key)/bridge.memory.SCALE
        cost = (dx*dx).sum(axis=1)
        idx = np.argsort(cost,kind='stable')[:32]
        self.cue = np.column_stack((np.ones(len(idx)),dx[idx]))
        self.w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
        self.n = round(key[2]*60)
        self.lengths = bank.durations[idx]
        self.effects = bank.effects[idx]
        self.stride = bank.stride
        self.cache = {}

    def at(self,t):
        if t not in self.cache:
            n = self.n
            def values(j):
                if j<=n:
                    return prior.interpolate(self.effects,self.lengths,j/n)
                return self.effects[np.arange(len(self.w)),np.minimum(self.lengths+j-n,bridge.H)]
            state = values(t)
            u = values(t+1)[:,0]-state[:,0]
            state = state.copy()
            if t<=n:
                state[:,1:] *= (self.lengths/n)[:,None,None]
            z = state.reshape(len(self.w),-1)
            basic = read(self.cue,u,self.w)[0]
            models = [read(np.column_stack((self.cue,x)),u,self.w) for x in (z,np.roll(z,len(z)//2,axis=0))]
            self.cache[t] = basic,models
        return self.cache[t]


class Direct:
    def __init__(self,neighbors,role):
        self.neighbors,self.role = neighbors,role
        self.last = np.zeros(5)

    def __call__(self,t,q,ref):
        if t==0:
            self.initial,self.q = ref.copy(),q.copy()
        basic,models = self.neighbors.at(t)
        stride = self.neighbors.stride
        state = np.concatenate(((ref-self.initial)/stride,(q-ref)/stride,(q-self.q)/stride,self.last))
        if self.role=='cue':
            u = basic
        else:
            weights = models[int(self.role=='rotate')]
            u = weights[0]+state@weights[-len(state):]
            if self.role=='reverse':
                u = 2*basic-u
        self.last,self.q = np.clip(u,-.8,.8),q.copy()
        return self.last


class Bank(example.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),example.ROOT/'results.json'))

    def actors(self,key):
        bank = self.models[3]
        assert len(bank.keys)==140
        actors = [prior.Learned.actors(m,key)[1] for m in (self,bank)]
        lookup = Neighborhood(bank,key)
        return actors+[Direct(lookup,k) for k in ROLES[3:]]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Bank):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

"""Diagnose the quality of action-conditioned recall from completed predictions."""
from typing import NamedTuple

import numpy as np

from .travel_attention import History, weights


class Choice(NamedTuple):
    probe: np.ndarray
    current: np.ndarray
    recalled: np.ndarray
    prior: float

    def blend(self, fraction):
        return self.current+fraction*(self.recalled-self.current)

    def receipt(self, target):
        # L1 error is an absolute deviation in the coordinate joining the
        # two estimates. If they coincide the axis provides no evidence.
        difference = self.recalled-self.current
        ratio = np.divide(target-self.current,difference,out=np.zeros(3),where=difference!=0)
        slope = np.abs(difference)/(1.+np.abs(difference).sum())
        return np.r_[np.clip(ratio,0.,1.),slope]


def extract(state, change, measured):
    x,scale,c = state.query(change,measured)
    return np.r_[x/12.,c]


def distance(x, bank):
    z = bank-x
    return np.einsum('ij,ij->i',z,z)


def choice(x, bank, targets):
    """Input records alone. Target rows contain only already arrived feedback."""
    current = x[9:12]*24.
    d = distance(x,bank)
    ix,w = weights(d)
    if not len(ix):
        return Choice(np.zeros(7),current,np.zeros(3),0.)
    y = targets[ix]
    recall = w@y
    mass = ((.05+d[ix])**-2).sum()
    prior = mass/(mass+.30**-2)
    magnitude = np.linalg.norm(x[:-2])*12.
    relatives = np.linalg.norm(bank[ix,:-2],axis=1)*12.
    discrepancy = w@np.abs(np.log((2.+relatives)/(2.+magnitude)))
    scatter = np.sqrt(w@np.sum((y-recall)**2,axis=1))
    contrast = np.linalg.norm(recall-current)
    probe = np.r_[np.log1p(np.sqrt(d[ix[0]])*2.),prior,discrepancy,
                  np.log1p(scatter/(2.+contrast)),np.log1p(contrast/(2.+magnitude)),x[-2:]]
    return Choice(probe,current,recall,prior)


def reliance(item,bank,receipts):
    """Median minimizes weighted absolute deviation, including two prior votes."""
    if not len(bank):
        return item.prior
    d = distance(item.probe,bank)
    ix,w = weights(d,16)
    observed = receipts[ix]
    vote = np.r_[observed[:,:3].ravel(),item.prior]
    strength = np.r_[(observed[:,3:]*w[:,None]).ravel(),2./min(16,len(ix))]
    order = np.argsort(vote,kind='stable')
    index = np.searchsorted(np.cumsum(strength[order]),.5*strength.sum())
    return float(vote[order[index]])


class Store:
    """Two contiguous, growing arrays of records and their observed outcomes."""

    def __init__(self):
        self.n = 0
        self.data = np.empty((128,20+3+7+6))

    def add(self,x,item,y):
        if self.n==len(self.data):
            self.data = np.vstack((self.data,np.empty_like(self.data)))
        self.data[self.n] = np.r_[x,y,item.probe,item.receipt(y)]
        self.n += 1

    def read(self,x):
        return choice(x,self.data[:self.n,:20],self.data[:self.n,20:23])

    def fraction(self,item):
        return reliance(item,self.data[:self.n,23:30],self.data[:self.n,30:])


class Motion:
    """Resolve delayed feedback before using it. Never bridge a movement boundary."""

    def __init__(self,store):
        self.store = store
        self.pending = []
        self.state = History()

    def read(self,q,u=None):
        if len(self.pending)==2:
            start,x,item = self.pending.pop(0)
            if item is not None:
                self.store.add(x,item,q-start)
        if u is None:
            self.pending.append((None,None,None))
            return
        x = extract(self.state,u,q)
        item = self.store.read(x)
        self.pending.append((q.copy(),x,item))
        return item,self.store.fraction(item)

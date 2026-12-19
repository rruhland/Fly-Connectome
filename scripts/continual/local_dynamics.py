"""CL609. Online local residuals of a bounded follower with immediate reads."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path('artifacts/cl609_local_dynamics')


def keys(q,v,ref,u):
    gap = ref-q
    coupled = np.r_[v/.06,np.tanh((gap+u)/.09)]*.35
    return np.column_stack((np.tanh((gap+u)/.042)*2,np.tanh(gap/.07),v/.03,
                            u/.05,q*.4,np.broadcast_to(coupled,(5,10))))


class Memory:
    def __init__(self):
        self.n = self.cut = 0
        self.x = np.empty((5,256,15))
        self.y = np.empty((5,256))
        self.trees = None

    def store(self,x,y):
        if self.n==self.y.shape[1]:
            self.x = np.concatenate([self.x,np.empty_like(self.x)],axis=1)
            self.y = np.concatenate([self.y,np.empty_like(self.y)],axis=1)
        self.x[:,self.n] = x
        self.y[:,self.n] = y
        self.n += 1
        if self.n-self.cut==256:
            self.cut = self.n
            self.trees = [cKDTree(v[:self.cut],copy_data=True) for v in self.x]

    def read(self,x):
        if not self.n:
            return np.zeros(5)
        diff = self.x[:,self.cut:self.n]-x[:,None]
        cost = np.einsum('ijk,ijk->ij',diff,diff)
        values = self.y[:,self.cut:self.n]
        if self.trees is not None:
            queries = [tree.query(z,k=12) for z,tree in zip(x,self.trees)]
            cost = np.column_stack((cost,np.square([t[0] for t in queries])))
            values = np.column_stack((values,self.y[np.arange(5)[:,None],np.stack([t[1] for t in queries])]))
        if cost.shape[1]>12:
            idx = np.argpartition(cost,11,axis=1)[:,:12]
            cost,values = (np.take_along_axis(v,idx,axis=1) for v in (cost,values))
        w = np.exp(-2.*cost)/(.025+cost)
        return (w*values).sum(1)/(1.+w.sum(1))

    def step(self,q,v,ref,change,observed=None):
        x = keys(q,v,ref,change)
        base = np.clip(ref+change-q,-.045,.045)
        prediction = base+self.read(x)
        if observed is not None:
            self.store(x,observed-base)
        return np.clip(prediction,-.09,.09)

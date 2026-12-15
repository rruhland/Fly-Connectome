"""CL193. Conditional reward transfer through shared errors in earlier practice."""
import numpy as np
from scipy.linalg import solve_triangular
from .cue_memory import key

NOISE = .20


def kernel(x,y):
    return np.exp(-.5*np.sum((x[:,None]-y[None])**2,axis=2))


def practice(f,y,launch):
    x = np.stack([key(v) for v in f])
    weights = kernel(x,x)*(launch[:,None]!=launch[None,:])
    residual = y-(.5+weights@y)/(1+weights.sum(1,keepdims=True))
    moment = residual.T@residual/len(y)
    common = moment.mean(axis=0)
    explained = np.outer(common,common)/max(1.e-12,common.mean())
    return x,y,moment,explained


def choose(p):
    return np.where(p[...,-1]+.05>=p.max(axis=-1),p.shape[-1]-1,p.argmax(axis=-1))


class Player:
    def __init__(self,bank,mode):
        self.x,self.y,m,_ = bank
        self.mode = mode
        self.cov = m
        if mode=='diagonal':
            self.cov = np.diag(np.diag(m))
        if mode=='cold':
            self.cov = NOISE*np.eye(len(m))
        self.reset()

    def reset(self):
        self.events = []
        self.factor = np.empty((0,0))
        self.z = np.empty(0)

    def predict(self,x):
        if self.mode=='cold':
            base = np.full((len(x),self.y.shape[1]),.5)
        else:
            w = kernel(x,self.x)
            base = (.5+w@self.y)/(1+w.sum(1,keepdims=True))
        if not self.events:
            return base
        past,actions = zip(*self.events)
        w = kernel(x,np.stack(past))
        alpha = solve_triangular(self.factor,self.z,lower=True,trans='T')
        return base+(w*alpha)@self.cov[list(actions)]

    def update(self,x,a,won,pred):
        if self.mode=='frozen' or (self.mode=='wins' and not won) or (self.mode=='faults' and won):
            return
        n = len(self.events)
        L = np.zeros((n+1,n+1))
        L[:n,:n] = self.factor
        if n:
            past,actions = zip(*self.events)
            k = kernel(x[None],np.stack(past))[0]*self.cov[a,list(actions)]
            L[n,:n] = solve_triangular(self.factor,k,lower=True)
        L[n,n] = np.sqrt(self.cov[a,a]+NOISE-L[n]@L[n])
        self.z = np.append(self.z,(float(won)-pred)/L[n,n])
        self.factor = L
        self.events.append((x.copy(),a))

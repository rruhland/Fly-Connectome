"""CL160. Update a response map from a measured stock stroke, without replays."""
import numpy as np
from .upright import active

RADIUS = .076+.020
CENTER = np.array([.18,1.13,.29,0.,-4.,.5])
WIDTH = np.array([.10,.12,.085,1.5,1.8,2.])
BODY_CENTER = np.tile([0.,-1.55,-1.45,1.25,-.8],2)
BODY_WIDTH = np.tile([.5,.3,.3,.3,.5],2)


def key(f,q,kind):
    side = 1 if f[0]>=0 else -1
    x = (np.asarray(f)*[side,1,1,side,1,1]-CENTER)/WIDTH
    if kind=='height':
        x = x[1:2]
    elif kind=='body':
        body = (np.asarray(q)-BODY_CENTER)/BODY_WIDTH
        x = np.r_[x,body*np.tile([side,1,1,1,side],2)/2]
    return x,side


class Response:
    def __init__(self,kind):
        self.kind = kind
        self.x = self.y = None
        self.inv = np.empty((0,0))

    def kernel(self,x):
        w = np.r_[self.x,x[None]] if self.x is not None else x[None]
        k = 1+w@x
        if self.kind!='height':
            k += np.exp(-.5*np.sum((w-x)**2,axis=1))
        return k

    def write(self,f,q,gap):
        if not np.isfinite(gap).all():
            return
        x,side = key(f,q,self.kind)
        response = np.array(gap)*[side,1.]
        if self.kind=='binary':
            response = np.array([0.,2*RADIUS*float(gap[1]>RADIUS)])
        k = self.kernel(x)
        # Append one row and column to the inverse regularized Gram matrix.
        v = self.inv@k[:-1]
        u = np.r_[-v,1.]
        self.inv = np.pad(self.inv,((0,1),(0,1)))+np.outer(u,u)/(k[-1]+.25-v@k[:-1])
        self.x = x[None] if self.x is None else np.vstack((self.x,x))
        self.y = response[None] if self.y is None else np.vstack((self.y,response))

    def predict(self,f,q):
        if self.kind=='zero' or self.x is None:
            return np.zeros(2)
        x,side = key(f,q,self.kind)
        if self.kind=='nearest':
            y = self.y[np.linalg.norm(self.x-x,axis=1).argmin()]
        elif self.kind=='last':
            y = self.y[-1]
        else:
            y = self.kernel(x)[:-1]@self.inv@self.y
        return y*[side,1.]


def movement(forecast,vertical):
    if active(forecast):
        return 1
    return 2 if vertical>RADIUS else 0


class Player:
    def __init__(self,kind='both'):
        self.early,self.late = Response(kind),Response(kind)

    def prepare(self,cue,estimate,q):
        g = self.early.predict(estimate,q)
        return movement(cue,g[1]),g

    def strike(self,onset,q_at_cue):
        g = self.late.predict(onset,q_at_cue)
        return movement(onset,g[1]),g

    def learn(self,estimate,onset,q_at_cue,gap,choice):
        if choice==0:
            self.early.write(estimate,q_at_cue,gap)
            self.late.write(onset,q_at_cue,gap)

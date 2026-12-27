"""CL1807. Context tree weighting for a conditional joint event, no task inputs."""
from math import exp
import numpy as np

from .recoil_risk import observations

# Axis, peer, speed, write, distance relative to request, motion response.
ORDERS = ((5,3,1,0,2,4),(0,1,5,2,4,3),(3,4,2,1,5,0),(1,2,3,4,0,5))


class Node:
    def __init__(self):
        self.n = self.hits = 0
        self.log_odds = 0.
        self.child = {}

    def estimate(self,x,order,i=0,y=None):
        """Return the pre-update probability, even when settling a past outcome."""
        from math import log
        p = (self.hits+.5)/(self.n+1.)
        result = p
        if i<len(order):
            idx = x[order[i]]
            if idx not in self.child and y is not None:
                self.child[idx] = Node()
            q = self.child[idx].estimate(x,order,i+1,y) if idx in self.child else .5
            w = 1./(1.+exp(max(-500.,min(500.,self.log_odds))))
            result = (1.-w)*p+w*q
            if y is not None:
                self.log_odds += log(p/q if y else (1.-p)/(1.-q))
        if y is not None:
            self.n += 1
            self.hits += y
        return result


class Memory:
    def __init__(self,drop=None):
        self.trees = [(Node(),tuple(j for j in k if j!=drop)) for k in ORDERS]

    def value(self,x,y=None):
        return sum(t.estimate(x,o,y=y) for t,o in self.trees)/len(self.trees)


class Motion:
    def __init__(self):
        self.previous = self.origin = None
        self.command = np.zeros(3)
        self.sent = np.zeros(3)
        self.error = self.scale = 0.

    def observe(self,q):
        q = np.asarray(q,float)
        if q.shape!=(3,) or not np.isfinite(q).all():
            raise ValueError('Expected three observed angles in encoder counts')
        if self.previous is None:
            self.origin = self.previous = q.copy()
        v = self.delta = np.rint(q-self.previous)
        self.previous = q.copy()
        self.error += float(np.abs(v-self.sent).sum())
        self.scale += float(np.abs(v).sum()+np.abs(self.sent).sum())
        return v

    def features(self,u):
        self.sent = np.asarray(u,float).copy()
        self.command += self.sent
        response = int(self.error*3.>self.scale)
        return [(a,s,(*x,response)) for a,s,x in observations(
               self.delta,self.sent,self.command-self.previous+self.origin)]

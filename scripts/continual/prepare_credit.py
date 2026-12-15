"""CL290. Predict chosen-action awards from previous outgoing trajectories."""
from math import sqrt,hypot
import numpy as np


def project(packet):
    x,y,z,vx,vy,vz = packet
    t = (vz+sqrt(vz*vz+2*9.81*max(z-.78,0.)))/9.81
    return np.array([x+vx*t,y+vy*t,t,hypot(vx,vy)])/[.20,.20,.08,.6]


class Memory:
    def __init__(self,role):
        self.role = role
        self.history = [[],[]]

    def key(self,packet):
        if self.role=='global':
            return np.zeros(1)
        if self.role=='raw':
            return np.asarray(packet)/[.15,.35,.1,.6,.6,1.]
        return project(packet)

    def learn(self,packet,action,won,practice=False):
        if practice:
            if self.role=='cold':
                return
        elif (self.role in ('frozen','reset') or self.role=='wins' and not won
              or self.role=='faults' and won):
            return
        self.history[action].append((self.key(packet),float(won)))

    def predict(self,packet):
        key = self.key(packet)
        scores = []
        for rows in self.history:
            if not rows:
                scores.append(.5)
                continue
            x,y = zip(*rows,strict=True)
            w = np.exp(-.5*np.sum((np.array(x)-key)**2,axis=1))
            scores.append(float((.5+w@y)/(1.+w.sum())))
        return scores

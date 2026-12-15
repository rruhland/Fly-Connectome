"""CL212. Predict signed lateral departure from the original public gesture."""
import numpy as np
from . import motion_steps as dynamics
from .landing_adaptation import Aim


def face_signal(model,arm,f,q0,q1,r0,r1,u,limits):
    stride,lo,hi = limits[:,:5]
    path = [r0,r1]
    for action in u.transpose(1,0,2):
        path.append(np.clip(path[-1]+action*stride,lo,hi))
    when = np.clip(60*f[:,2]+1.5,1.,31.)
    future = dynamics.rollout(model,q0,q1,np.stack(path[:int(when.max())+3],axis=1))
    i = np.arange(len(q1))
    j = np.floor(when).astype(int)
    at = future[i,j-1]+(when-j)[:,None]*(future[i,j]-future[i,j-1])
    n = arm.pose(at)[:,3:]
    return -2*(n*f[:,3:6]).sum(1)*n[:,0]


class Heading:
    def __init__(self):
        self.xx = .5*np.eye(6)
        self.xy = np.zeros(6)

    def observe(self,x,roll,y):
        if np.isfinite(y):
            v = np.r_[x,roll]
            self.xx += np.outer(v,v)
            self.xy += np.clip(y,-1.25,1.25)*v

    def read(self,x):
        c = np.linalg.solve(self.xx,self.xy)
        before = x@c[:-1]
        return before,int(np.where(abs(before)>.4,-np.sign(before*c[-1]),0.))


def inputs(f,signal):
    return np.column_stack((np.stack(list(map(Aim.features,f))),signal))

"""CL1204. Autoregressive encoder feedback with a command-response prior."""
import numpy as np
from .cross_axis import STEP


class Feedback:
    def __init__(self,initial,kind='all'):
        if kind not in ('all','local','copy'):
            raise ValueError(kind)
        self.kind = kind
        size = 36 if kind=='local' else 60
        self.w = np.zeros(size)
        self.w[:24] = initial['mean']
        self.P = np.eye(size)*(.25/STEP)**2
        self.P[:24,:24] = initial['P']
        self.reset()

    def reset(self):
        self.last = None
        self.x = None
        self.u = np.zeros(3)
        self.commands = np.zeros((3,8))
        self.movement = np.zeros((3,4))

    def features(self):
        recent = self.movement
        if self.kind=='copy':
            recent = self.commands[:,:4]
        if self.kind!='local':
            recent = np.broadcast_to(recent.ravel(),(3,12))
        return np.concatenate([(np.eye(3)[:,:,None]*v[:,None,:]).reshape(3,-1)
                               for v in (self.commands,recent)],axis=1)

    def tick(self,u,q,update=True):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if self.last is not None:
            y = q-self.last
            if update and self.x.any():
                gain = self.P@self.x.T
                gain = np.linalg.solve(np.eye(3)+self.x@gain,gain.T).T
                self.w += gain@(y-self.x@self.w)
                self.P -= gain@(self.x@self.P)
            self.movement[:,1:] = self.movement[:,:-1].copy()
            self.movement[:,0] = y
        self.commands[:,1:] = self.commands[:,:-1].copy()
        self.commands[:,0] = u-self.u
        self.u,self.last = u.copy(),q.copy()
        self.x = self.features()
        return self.x@self.w

"""CL325. Infer how commands were delivered by predicting observed motion."""
import numpy as np
from . import joint_coupling as previous,motion_steps as forward
from .joint_coupling import WINDOW,EYE,target,issue,sensor,prior

ROLES = previous.ROLES+('shuffle',)


def fit(q,ref):
    model,shuffled = forward.Motion(),forward.Motion()
    enc = sensor.encoder(q)
    model.update(enc,ref)
    shuffled.update(enc,ref[np.random.default_rng(325).permutation(len(q))])
    return model,shuffled


def reconstruct(maps,u,initial,limits):
    stride,lo,hi = limits[:,:5]
    actions = np.clip(u@maps.transpose(0,2,1),-.8,.8)
    ref = np.empty((len(maps),len(u)+1,5))
    ref[:,0] = initial
    for i,cmd in enumerate(actions.transpose(1,0,2)):
        ref[:,i+1] = np.clip(ref[:,i]+cmd*stride,lo,hi)
    return ref


def forecast(model,observed,ref,role):
    # Each measured encoder pair predicts one next sample. No recurrent rollout.
    flat = lambda x:x.reshape(-1,5)
    before,current,goal = map(flat,(ref[:,:-2],ref[:,1:-1],ref[:,2:]))
    q = np.tile(observed[1:-1],(len(ref),1))
    if role=='simple':
        pred = q+np.clip(.5*(goal-q),-.05,.05)
    elif role=='raw':
        pred = goal
    else:
        prev = np.tile(observed[:-2],(len(ref),1))
        pred = model.step(prev,q,before,current,goal)
    return pred.reshape(len(ref),-1)


class Map:
    def __init__(self,role,lag):
        self.role = role
        self.model = lag[int(role=='shuffle')]
        self.n = 0
        self.reset()

    def reset(self):
        self.mean = EYE.flatten()
        self.cov = np.eye(25)*.12**2

    def read(self):
        m = self.mean.reshape(5,5)
        if self.role=='reverse':
            m = 2*EYE-m
        if self.role=='diagonal':
            m = np.diag(np.diag(m))
        a,s,b = np.linalg.svd(m)
        return (a*np.clip(s,.75,1.3))@b

    def update(self,observed,ref,issued,limits):
        if self.role in ('frozen','supplied') or (self.n and self.role=='first'):
            return
        if self.role=='last':
            self.reset()
        # Equal-weight spherical cubature for the current command map posterior.
        root = 5*np.linalg.cholesky(self.cov).T
        dx = np.vstack((root,-root))
        maps = (self.mean+dx).reshape(-1,5,5)
        path = reconstruct(maps,issued[:WINDOW],ref,limits)
        z = forecast(self.model,observed[:WINDOW+1],path,self.role)
        mean = z.mean(0)
        dz = z-mean
        cross = dx.T@dz/len(dx)
        system = dz.T@dz/len(dx)+np.eye(len(mean))*.012**2
        gain = np.linalg.solve(system,cross.T).T
        self.mean += gain@(observed[2:WINDOW+1].ravel()-mean)
        self.cov -= gain@cross.T
        self.cov = .5*(self.cov+self.cov.T)
        self.n += 1

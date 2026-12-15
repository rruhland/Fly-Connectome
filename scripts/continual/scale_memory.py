"""CL209. Compare transformations of self-motion through a learned one-step arm model."""
import numpy as np
from . import wrist_scale as link
from .motion_steps import SCALE

GAINS = np.asarray(link.GAINS)


def error(model,q,ref,u,limits,gain):
    """One row per independent earlier stroke. No statistics shared across rows."""
    stride,lo,hi = limits[:,:5]
    state = q.copy()
    state[...,4] = link.convert(q[...,4],gain)
    r = ref.copy()
    r[:,4] = link.convert(ref[:,4],gain)
    path = [r]
    reported = ref.copy()
    for action in u.transpose(1,0,2):
        reported = np.clip(reported+stride*action,lo,hi)
        physical = reported.copy()
        physical[:,4] = np.clip(link.convert(reported[:,4],gain),lo[4],hi[4])
        path.append(path[-1]+np.clip(physical-path[-1],-.8*stride,.8*stride))
    r = np.stack(path,axis=1)
    prev,now,before,current,goal = [x.reshape(-1,5) for x in
        (state[:,:-2],state[:,1:-1],r[:,:-2],r[:,1:-1],r[:,2:])]
    if model is None:
        pred = now+np.clip(goal-now,-SCALE,SCALE)
    else:
        pred = model.step(prev,now,before,current,goal)
    observed = link.convert(pred[:,4].reshape(len(q),-1),1./gain)
    return np.mean(abs(q[:,2:,4]-observed),axis=1)


def likelihood(model,q,ref,u,limits):
    err = np.stack([error(model,q,ref,u,limits,k) for k in GAINS],axis=1)
    return np.exp(np.maximum(-6.,(err.min(1,keepdims=True)-err)/.002))


def peak(q):
    return np.max(abs(np.diff(q[...,4],axis=-1)),axis=-1)


class Tracker:
    def __init__(self,role):
        self.role = role
        self.reset()

    def reset(self):
        self.belief = np.ones(3)/3
        self.mean = 1.

    def choice(self):
        if self.role=='average':
            return int(np.argmin(abs(self.mean-GAINS)))
        return int(self.belief.argmax())

    def observe(self,signals,won):
        if (self.role=='wins' and not won) or (self.role=='faults' and won):
            return
        if self.role=='peak':
            self.belief = np.eye(3)[int(signals['peak'])]
            return
        key = self.role if self.role in ('stock','cap') else 'varied'
        evidence = signals[key]
        if self.role=='average':
            self.mean = .5*(self.mean+evidence@GAINS/evidence.sum())
        elif self.role=='last':
            self.belief = evidence/evidence.sum()
        else:
            posterior = (.9*self.belief+.1/3)*evidence
            self.belief = posterior/posterior.sum()

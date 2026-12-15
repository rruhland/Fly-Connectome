"""CL177. Kernel values for preparation, then for a strike using current observations."""
from pathlib import Path
import numpy as np
from . import upright, cue_memory as early

ROOT = Path('artifacts/cl177_delayed_strike')
MODES = ('full','commit','no_body','no_update')
SCALE = np.array([.70,.40,.45,.60,.70]*2)


def body(state,x):
    s = np.array(state,float)
    s[[4,9]] += .737
    if x<0:
        s[[0,4,5,9]] *= -1.
    return s/SCALE


def feature(estimate,onset,state,mode):
    v = early.key(estimate)
    if mode=='commit':
        return v
    update = mode!='no_update'
    point = onset if update else estimate
    z = early.key(point)
    correction = z-v if update else np.zeros_like(v)
    if mode=='no_body':
        return np.r_[z,correction]
    return np.r_[z,correction,body(state,point[0])]


def kernel(x,y):
    return np.exp(-.5*np.sum((x[:,None]-y[None])**2,axis=-1))


def pick(weights,awards,default):
    p = (.5+weights@awards)/(1.+np.sum(weights,axis=1,keepdims=True))
    p[np.arange(len(p)),default] += .05
    return np.argmax(p,axis=1)


def default_strike(estimate,onset,mode):
    return int(upright.active(estimate if mode in ('no_update','commit') else onset))


class Skill:
    def __init__(self,estimate,onset,state,launch,awards,mode):
        self.mode = mode
        self.early = np.stack([early.key(f) for f in estimate])
        self.late = []
        self.observed = awards.astype(float).reshape(-1,3,3)
        self.prep_values = np.empty((len(estimate),3))
        allowed = launch[:,None]!=launch[None,:]
        default = np.array([default_strike(e,f,mode) for e,f in zip(estimate,onset)])
        for j in range(3):
            x = np.stack([feature(e,f,s[j],mode) for e,f,s in zip(estimate,onset,state)])
            self.late.append(x)
            action = pick(kernel(x,x)*allowed,self.observed[:,j],default)
            self.prep_values[:,j] = self.observed[np.arange(len(x)),j,action]

    def prepare(self,cue,estimate):
        return int(pick(kernel(early.key(estimate)[None],self.early),self.prep_values,
                        int(upright.active(cue)))[0])

    def strike(self,prep,estimate,onset,state):
        x = feature(estimate,onset,state,self.mode)
        return int(pick(kernel(x[None],self.late[prep]),self.observed[:,prep],
                        default_strike(estimate,onset,self.mode))[0])

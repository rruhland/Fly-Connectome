"""CL191. Reuse a practiced swing from an early public cue and joint reference."""
import numpy as np
from . import pan_drive

MODES = ('frozen','online','wins','faults','cold','global')


def width(f):
    return f[0]+.13*f[3]/min(-.5,f[4])


def side(f):
    return 1 if width(f)>=0. else -1


def key(f):
    return np.array([abs(width(f)),f[1],side(f)*f[3]])/[.07,.08,.9]


def similarity(x,y):
    return np.exp(-.5*np.sum((x-y)**2,axis=-1))


class Selector:
    def __init__(self,forecasts,mode):
        assert mode in MODES
        self.practice = np.stack([key(f) for f in forecasts])
        self.mode = mode
        self.events = []

    def choose(self,f):
        x = key(f)
        score = np.r_[.50,.35+.30*similarity(x,self.practice)]
        if self.mode=='cold':
            score[:] = .50
        total = np.ones_like(score)
        for old,action,award in self.events:
            w = 1. if self.mode=='global' else similarity(x,old)
            score[action] += w*award
            total[action] += w
        return int(np.argmax(score/total))

    def update(self,f,action,award):
        if self.mode=='frozen' or (self.mode=='wins' and not award) or (self.mode=='faults' and award):
            return
        self.events.append((key(f),action,float(award)))


def retrieve(example,f,adapt):
    cue,q,v,t = example
    q,v = q.copy(),v.copy()
    mirror = side(cue)*side(f)
    if mirror<0:
        q[0] *= -1.
        q[4] = -1.474-q[4]
        v[[0,4]] *= -1.
    if adapt:
        q[4] -= .09*(f[3]-mirror*cue[3])
        t += 60*(f[2]-cue[2])
    return q,v,t


def commands(action,f,reference,limits,lead,examples):
    if action==0:
        q,v,t = pan_drive.target(f,'pan',limits)
    else:
        q,v,t = retrieve(examples[(action-1)%2],f,action<=2)
    stride,lo,hi = limits[:,:5]
    ref = reference.copy()
    u = np.empty((lead+32,5))
    for j in range(len(u)):
        goal = np.clip(q+np.clip(j+3.-lead-t,-6.,3.)*v,lo,hi)
        u[j] = np.clip((goal-ref)/stride,-.8,.8)
        ref = np.clip(ref+stride*u[j],lo,hi)
    return u

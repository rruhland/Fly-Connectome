"""CL1814. A learned change to shared pitch rates after one completed experience."""
from dataclasses import dataclass

import numpy as np

from . import bounce_value as sight

STEP = 360./4096.
KNOTS = np.array([8.,5.,2.,-1.,-4.,-7.,-10.,-13.])
SHAPE = (len(KNOTS),4)


def summarize(trace,detections):
    """Read available optical and joint history at episode end. No motion scores."""
    frames = [t for t in trace if t.get('choice')]
    updates = [i for i,t in enumerate(frames) if t['effect']['n']>=1 and
               t['effect']['ratio'] is not None]
    x = np.zeros(4)
    if not updates:
        return x
    x[0] = (frames[updates[0]]['choice']['ratio']-.70)/.11
    for j,v in enumerate(sight.read(detections)):
        if v is not None:
            x[1+j] = (55.-v['rise_mm'])/38.
    for k in updates:
        if k>=3 and frames[k]['choice']['originalH']<=0:
            # Difference between requested and measured two-read pitch travel.
            sent = np.subtract(frames[k-1]['issued'][1:4],frames[k-3]['issued'][1:4])
            got = np.subtract(frames[k]['encoder'],frames[k-2]['encoder'])
            x[3] = np.mean((sent-got)/STEP)/8.
            break
    if not np.isfinite(x).all():
        raise ValueError('Invalid observations')
    return np.clip(x,-1.,1.)


def key(body,origin):
    b,u = np.asarray(body,float),np.asarray(origin,float)
    if b.shape!=(3,) or u.shape!=(3,) or not np.isfinite([b,u]).all():
        raise ValueError('Need the three pitch responses and starting positions')
    return np.r_[b/.22,u/7.]


@dataclass
class Experience:
    appearance: np.ndarray
    error: np.ndarray


class History:
    def __init__(self):
        self.trials = []

    def observe(self,body,origin,trace,detections):
        x = summarize(trace,detections)
        if np.any(x):
            self.trials.append(Experience(key(body,origin),x))

    def message(self,role,body,origin,mean):
        if not self.trials or role=='reset':
            return np.zeros(4)
        if role=='constant':
            return np.asarray(mean).copy()
        if role=='recent':
            return self.trials[-1].error.copy()
        if role=='retrieve':
            x = key(body,origin)
            return min(reversed(self.trials),key=lambda v:np.linalg.norm(x-v.appearance)).error.copy()
        raise ValueError(role)


def basis(frames):
    h = np.array([x['choice']['originalH'] for x in frames])
    b = np.exp(-.5*((h[:,None]-KNOTS)/1.65)**2)
    return b/np.maximum(1.,b.sum(1,keepdims=True))


def apply(x,b,rate):
    w = np.atleast_2d(rate)
    if w.shape[1]!=len(KNOTS) or not np.isfinite(w).all():
        raise ValueError('Invalid pitch correction')
    a = np.repeat(x[None],len(w),axis=0)
    a[:,:,2::11] += (w@b.T).clip(-7.,7.)[:,:,None]
    return a

"""CL181. Learn a camera correction from public wrist silhouettes and optical impacts."""
from dataclasses import dataclass
import numpy as np
from . import camera_recall_score as previous
from .camera_recall_score import drop

prior = drop.prior
ray = prior.h


def edges(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return
    y = rows[0]+np.arange(25,65)
    y = y[y<len(mask)]
    y = y[mask[y].any(axis=1)]
    if len(y)<20:
        return
    boundary = mask[y]
    left = boundary.argmax(axis=1)
    right = mask.shape[1]-1-boundary[:,::-1].argmax(axis=1)
    valid = (right-left>10)&(left>0)&(right<mask.shape[1]-1)
    if valid.sum()<20:
        return
    axes = []
    for x in (left,right):
        line = np.zeros_like(mask)
        line[y[valid],x[valid]] = True
        p,_ = ray.rays(line)
        n = np.linalg.eigh(p.T@p)[1][:,0]
        axes.append(n if n[0]>=0 else -n)
    return np.stack(axes)


def basis(planes):
    x,y = planes[0]+planes[1],planes[0]-planes[1]
    x = x/np.linalg.norm(x)
    y = y/np.linalg.norm(y)
    return np.stack([x,y,np.cross(x,y)],axis=1)


def realigned(rgb,planes,reference):
    p,w = ray.rays(prior.prior.vision.v.cap.red(rgb))
    p = p@basis(planes)@basis(reference).T
    center = w@p
    center /= np.linalg.norm(center)
    return ray.angle(np.array([1.,0.,0.]),ray.axis(p,w,center),center)


def clip(v):
    return float(np.clip(v,-.24,.24))


@dataclass
class Cue:
    key: np.ndarray
    delta: np.ndarray | None
    base: float
    geometry: float


class Reader:
    def __init__(self,anchor,model):
        self.mask = previous.mask(anchor)
        self.reference = edges(self.mask)
        self.model = model

    def decode(self,rgb):
        key = previous.mask(rgb)
        planes = edges(key)
        feat = prior.feature(rgb)
        if planes is None or feat is None:
            base = self.model.predict(feat)
            return Cue(key,None,base,base)
        m = self.model
        base = m.y+(feat-m.x)*m.xy/m.xx
        geo = m.predict(realigned(rgb,planes,self.reference))
        return Cue(key,(planes-self.reference).ravel(),float(base),geo)


class Memory:
    def __init__(self,role,anchor,seed=0):
        self.role = role
        self.anchor = anchor
        self.seed = seed
        self.local = previous.Memory('local_last',anchor)
        self.hist = []
        self.weights = np.zeros(6)

    def predict(self,cue):
        if cue.delta is None or self.role=='frozen':
            return clip(cue.base)
        if self.role=='geometry':
            return cue.geometry
        if self.role=='local':
            return self.local.predict(cue.key,clip(cue.base))
        if self.role=='last':
            return clip(cue.base+(self.hist[-1][1] if self.hist else 0.))
        return clip(cue.base+cue.delta@self.weights)

    def observe(self,cue,reading,legal):
        if (reading is None or cue.delta is None or self.role in ('geometry','frozen') or
            (self.role in ('wins','faults') and legal!=(self.role=='wins'))):
            return
        if self.role=='local':
            self.local.observe(cue.key,clip(cue.base),reading,legal)
            return
        self.hist.append((cue.delta,reading-cue.base))
        x,y = zip(*self.hist,strict=True)
        x = np.array(x)
        if self.role=='shuffle':
            y = np.random.default_rng(self.seed+len(x)*100).permutation(y)
        self.weights = np.linalg.solve(x.T@x+.0004*np.eye(6),x.T@y)

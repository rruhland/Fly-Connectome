"""Recall a visual model from early public measurements in a saved activation."""
from dataclasses import dataclass

import numpy as np

from . import camera_future as vision
from .arm_profile import Profile

KEYS = ('appearance','response','commands','motion')


@dataclass(frozen=True)
class Mark:
    frame: float
    read: float
    gap: float | None
    dx: float | None
    radius: float | None
    # Only reads and writes already made by this delivery.
    history: tuple


def signature(radii,history,scale=1.,quantum=None):
    features = dict.fromkeys(KEYS)
    if len(radii)>=3:
        features['appearance'] = max(abs(scale*v-1.) for v in radii[:3])
    if len(history)>=3:
        u = np.array([t[1] for t in history[:2]],dtype=float)
        q = np.array([t[2] for t in history[:3]],dtype=float)
        if quantum is not None:
            q = quantum*np.rint(q/quantum)
        w = Profile().model.w.reshape(3,8)
        expected = np.array([w[:,0]*u[0],w[:,1]*u[0]+w[:,0]*(u[1]-u[0])])
        delta = np.diff(q,axis=0)
        features.update(response=float(abs(delta-expected).mean()),commands=float(abs(u).mean()),
                        motion=float(abs(delta).mean()))
    return features


def select(x,threshold,key):
    names = ('response','appearance') if key=='either' else (key,)
    return any(x[k] is not None and x[k]>threshold[k] for k in names)


class Learner(vision.Learner):
    def __init__(self,weights,threshold,key,scale=1.,quantum=None):
        self.fits = [vision.Fit(weights),vision.Fit(weights)]
        self.threshold,self.key = threshold,key
        self.scale,self.quantum = scale,quantum
        super().__init__(weights)

    def start(self):
        self.selected = self.signature = None
        self.radii = []
        self.online = self.fits[0]
        super().start()

    def observe(self,m):
        if self.selected is None and m.read>=0:
            if m.radius is not None:
                if not np.isfinite(m.radius) or m.radius<=0:
                    raise ValueError('Invalid apparent radius')
                self.radii.append(m.radius)
            if len(self.trio)>=2 and m.gap is not None and m.dx is not None:
                trio = [*list(self.trio)[-2:],m]
                if vision.features(trio) is not None:
                    if any(t[0]>m.read+1.e-8 for t in m.history):
                        raise ValueError('Unavailable arm history')
                    self.signature = signature(self.radii,m.history,self.scale,self.quantum)
                    self.selected = select(self.signature,self.threshold,self.key)
                    self.online = self.fits[int(self.selected)]
        pred,label = super().observe(m)
        if pred is not None:
            assert self.selected is not None
            pred.update(signature=self.signature,novel=self.selected)
        return pred,label

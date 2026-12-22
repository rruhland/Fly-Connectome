"""Infer fixed-camera pan and tilt from observed and predicted blade bearings."""
from dataclasses import replace

import numpy as np


def align(a,b):
    """Minimal rotation taking unit direction a to b, without a roll estimate."""
    x,y,z = np.cross(a,b)
    cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)+cross+cross@cross/(1.+a@b)


class Pan:
    def __init__(self,base):
        self.base = self.current = base
        self.pending = None
        self.updates = []

    def observe(self,t,pose,mark):
        """Return a lens or abstain on a single unexpected observation."""
        if mark is None:
            self.pending = None
            return self.current
        point = pose[:3]+.006*pose[3:]
        expected = self.current.project(point)
        xy = np.asarray(mark,float)
        if xy.shape!=(2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a blade center")
        old,self.pending = self.pending,None
        if np.linalg.norm(xy-expected) <= 7.:
            return self.current
        lens = self.base
        ray = lens.rotation@(point-lens.origin)
        ray /= np.linalg.norm(ray)
        target = np.r_[xy-lens.center,lens.focal]
        target /= np.linalg.norm(target)
        if ray@target < .85:
            return None
        self.pending = t,align(ray,target)
        if old is None or not 0 < t-old[0] < .115:
            return None
        prior = old[1]@ray
        if np.linalg.norm(prior-target)*lens.focal > 6.:
            return None
        mean = prior+target
        turn = align(ray,mean/np.linalg.norm(mean))
        self.current = replace(lens,rotation=turn@lens.rotation)
        self.updates.append((float(t),float(np.linalg.norm(xy-expected))))
        self.pending = None
        return self.current

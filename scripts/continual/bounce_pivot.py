"""Learn residual table-camera roll from synchronized ball rays and the blade."""
from collections import deque
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .bounce_sweep import Sweep
from .bounce_wrist import centroid


def residual(table, wrist, axis, pair):
    """Rotate a table sighting about the blade ray into the wrist epipolar plane."""
    left, right = pair
    if left is None or right is None:
        return None
    ray = table.ray(centroid(table,left))
    eye = wrist.ray(centroid(wrist,right))
    normal = np.cross(wrist.origin-table.origin,eye)
    length = np.linalg.norm(normal)
    if length < .05:
        return None
    normal /= length
    # Near the paddle or a tangent intersection the angle is poorly observed.
    slope = normal @ np.cross(axis,ray)
    if abs(slope)<.055:
        return None
    angle = -(normal@ray)/slope
    if not np.isfinite(angle) or abs(angle)>.25:
        return None
    return float(angle)


class Pivot:
    """One local correction per exposure. Never integrate roll into the pan fit."""
    def __init__(self,base):
        self.follow = Sweep(base)
        self.current = base
        self.angles = deque(maxlen=5)
        self.angle = 0.
        self.fits = 0

    def observe(self,t,pose,mark,wrist,pair):
        lens = self.follow.observe(t,pose,mark)
        if lens is None:
            return None
        self.current = lens
        if not self.follow.updates:
            return lens
        axis = pose[:3]+.006*pose[3:]-lens.origin
        axis /= np.linalg.norm(axis)
        if mark is not None:
            value = residual(lens,wrist,axis,pair)
            if value is not None:
                self.angles.append((t,value))
                recent = [x for stamp,x in self.angles if 0<=t-stamp<.35]
                if len(recent)>=2:
                    middle = float(np.median(recent))
                    if sum(abs(x-middle)<.045 for x in recent)>=2:
                        self.angle = middle
                        self.fits += 1
        if self.angle:
            undo = Rotation.from_rotvec(-self.angle*axis).as_matrix()
            self.current = replace(lens,rotation=lens.rotation@undo)
        return self.current

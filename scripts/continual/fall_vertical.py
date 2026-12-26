"""Estimate camera roll from the curvature of a visible fall, even without motion."""
from dataclasses import dataclass
from math import atan,degrees
import numpy as np


def slope(history):
    visible = []
    for d in history:
        if d['ball'] is None or d['face'] is None:
            continue
        g = d['gate']
        if g['stamp']>g['read'] or (visible and g['stamp']<=visible[-1][0]):
            raise ValueError('Unavailable or unordered camera sample')
        visible.append((g['stamp'],*d['ball'],d['face'][1]))
    if len(visible)<6:
        return None
    held = np.array(visible[:5])
    y,r,face = np.median(held[:,2:],axis=0)
    if r<=0 or face-y<4*r or max(np.ptp(held[:,1:3],axis=0))>=.18*r:
        return None
    start = next((i for i,m in enumerate(visible) if m[2]>y+.14*r),None)
    if start is None or not start:
        return None
    points = [visible[start-1]]
    for m in visible[start:]:
        previous = points[-1]
        if m[0]-previous[0]>.085 or m[2]<=previous[2] or m[2]>y+.8*(face-y):
            break
        points.append(m)
    if len(points)<5 or points[-1][2]-points[0][2]<3*r:
        return None
    data = np.asarray(points)
    time = data[:,0]-data[0,0]
    design = np.stack([np.ones(len(time)),time,time*time],axis=1)
    ax,ay = np.linalg.lstsq(design,data[:,1:3],rcond=None)[0][-1]
    if ay<=0:
        return None
    return dict(angle=-degrees(atan(ax/ay)),n=len(points),span=float(time[-1]),at=float(data[-1,0]))


@dataclass
class Memory:
    once: bool = False
    roll: float = 0.
    n: int = 0

    def observe(self,history):
        cue = slope(history)
        if cue and not (self.once and self.n):
            self.n += 1
            # The new measurement is a residual in an already rotated image.
            self.roll = float(np.clip(self.roll+cue['angle']/self.n,-15,15))
        return cue

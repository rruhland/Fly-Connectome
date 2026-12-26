"""CL1626. Verify a previously learned hand appearance independently on two sides."""
import numpy as np
from . import swept_support as core


def residual(reference,current,origin,side):
    background = core.window(reference,origin,side,np.linspace(.84,1.74,10))
    if background is None:
        return []
    scores = []
    for h in (-1.65,-1.15):
        strip = np.linspace(h-.28,h+.28,8)
        old,new = (core.window(im,origin,side,strip) for im in (reference,current))
        if old is None or new is None:
            continue
        contrast = float(np.linalg.norm(old.mean((0,1))-background.mean((0,1))))
        error = float(np.linalg.norm(old-new,axis=2).mean())
        scores.append([error,contrast])
    return scores


class Bilateral(core.Support):
    def observe(self,stamp,image,mark,read):
        point = super().observe(stamp,image,mark,read)
        if point is None:
            return None
        _,origin,reference,_ = self.reference
        point['higher'] = [residual(reference,image,origin,side) for side in core.SIDES]
        return point


def verify(point):
    match = [any(error<=max(12.,.5*contrast) for error,contrast in side)
             for side in point['higher']]
    scalar = [a.get('local',[0.,0.,0.])[2]>.60 for a in point['flanks']]
    return dict(left=match[0],right=match[1],both=all(match),scalar=all(scalar))

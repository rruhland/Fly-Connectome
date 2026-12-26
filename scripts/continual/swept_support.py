"""CL1624. Passive evidence about motion outside a previously stationary object."""
from collections import deque

import numpy as np

SIDES = (-1.,1.)
GENERIC = (np.array([108.,126.,154.]),np.full(3,166.))


def window(image,origin,side,height):
    import cv2
    x,y,r = origin
    dx = x+side*r*np.linspace(1.12,1.62,8)
    dy = y+r*np.array(height)
    mx,my = np.meshgrid(dx,dy)
    if mx.min()<0 or my.min()<0 or mx.max()>image.shape[1]-1 or my.max()>image.shape[0]-1:
        return None
    return cv2.remap(image,mx.astype('f'),my.astype('f'),cv2.INTER_LINEAR).astype(float)


class Flank:
    def __init__(self,images,origin,side):
        self.origin,self.side = origin,side
        hands = [window(im,origin,side,np.linspace(-1.,-.19,10)) for im in images]
        below = [window(im,origin,side,np.linspace(.84,1.74,10)) for im in images]
        self.fit = {}
        if any(item is None for item in [*hands,*below]):
            return
        a,b = (np.vstack(block).reshape(-1,3) for block in (hands,below))
        h,g = a.mean(0),b.mean(0)
        cov = .5*(np.cov(a.T)+np.cov(b.T))+64.*np.eye(3)
        for mode,u,v,c in [('local',h,g,cov),('swap',g,h,cov),('fixed',*GENERIC,np.eye(3))]:
            d = u-v
            w = np.linalg.solve(c,d)
            if np.linalg.norm(d)>12. and d@w>1.:
                self.fit[mode] = (v,w/(d@w))

    def measure(self,reference,image,displacement):
        # Ignore the ball and compare material above the pause with the strip
        # where an attached object ought to have replaced background.
        z = np.linspace(.56,.46+min(1.8,displacement),11)
        old,now = [window(im,self.origin,self.side,z) for im in (reference,image)]
        top = window(image,self.origin,self.side,np.linspace(-1.24,-.49,10))
        if old is None or now is None or top is None:
            return {}
        out = {}
        for mode,(g,w) in self.fit.items():
            def occupancy(samples):
                return float(np.mean(np.clip((samples-g)@w,0.,1.)))
            a,b,c = map(occupancy,(old,now,top))
            out[mode] = [a,b,c]
        return out


def decisions(row):
    out = dict(gap=False)
    for m in ('local','fixed','swap'):
        out[m] = False
        out[m+'_veto'] = True
    if row is None or row['d']<.60:
        return out
    out['gap'] = True
    for m in ('local','fixed','swap'):
        samples = [a[m] for a in row['flanks'] if m in a]
        moving = any(b-a>.25 for a,b,c in samples)
        visible = any(c>.60 for a,b,c in samples)
        out[m+'_veto'] = not moving
        out[m] = bool(samples) and visible and not moving
    return out


class Support:
    def __init__(self):
        self.buffer = deque(maxlen=5)
        self.reference = None
        self.last = -float('inf')

    def observe(self,stamp,image,mark,read):
        if not self.last<stamp<=read:
            raise ValueError('Invalid receipt ordering')
        self.last = stamp
        if mark is None or not np.isfinite(mark).all() or mark[2]<8.:
            self.buffer.clear()
            return None
        self.buffer.append((stamp,tuple(mark),image))
        if len(self.buffer)==5 and stamp-self.buffer[0][0]<=.21:
            marks = np.array([t[1] for t in self.buffer])
            o = np.median(marks,0)
            if np.ptp(marks[:,:2],axis=0).max()<.18*o[2]:
                images = [t[2] for t in self.buffer]
                self.reference = stamp,o,image,[Flank(images,o,s) for s in SIDES]
        if self.reference is None:
            return None
        t,(x,y,r),base,estimators = self.reference
        down = (mark[1]-y)/r
        if stamp-t>.24 or abs(mark[0]-x)>1.25*r or not .60<=down<=7.:
            return None
        return dict(d=float(down),age=stamp-t,origin=[x,y,r],
                    flanks=[side.measure(base,image,down) for side in estimators])

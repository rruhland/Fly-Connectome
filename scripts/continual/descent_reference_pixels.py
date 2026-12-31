"""CL1998. Causal fractional silhouette in an ordinary side camera."""
from dataclasses import dataclass
from math import hypot, isfinite, pi, sqrt

import cv2
import numpy as np

from .support_arc import sample_color
from .ready_orientation import detect


@dataclass(frozen=True,slots=True)
class Sample:
    stamp: float
    read: float
    raw: tuple | None
    spot: tuple | None


def silhouette(empty, frame, location, radius, color, search=False):
    """Area and centroid after demixing a streak from its empty background."""
    x,y = location
    if color is None or radius < 8 or not np.isfinite([x,y,radius]).all():
        return None
    h,w = frame.shape[:2]
    a = 2.8 if search else 2.
    b = 6.8 if search else 3.6
    l,t = max(0,round(x-a*radius)),max(0,round(y-b*radius))
    r,u = min(w,round(x+a*radius)),min(h,round(y+b*radius))
    if min(r-l,u-t)<1.4*radius:
        return None
    crop = np.s_[t:u,l:r]
    bg = empty[crop].astype(np.float32)
    delta = frame[crop].astype(np.float32)-bg
    contrast = color-bg
    dot = lambda a,b: np.einsum('ijk,ijk->ij',a,b)
    coverage = np.clip(dot(delta,contrast)/np.maximum(42.**2,dot(contrast,contrast)),0.,1.)
    other = delta-coverage[...,None]*contrast
    residual = dot(other,other)
    mask = (coverage>.14)&(residual<28.**2)
    count,components,stats,centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    choices = []
    for j in range(1,count):
        left,top,width,height,area = stats[j]
        if not (.8*radius**2 < area < 10.*radius**2 and 1.05*radius<width<3.2*radius
                and 1.05*radius<height<6.*radius and left*top>0
                and left+width<r-l and top+height<u-t):
            continue
        a,b = centers[j]
        distance = hypot(2.*(a+l-x),b+t-y)/radius
        if distance < (6. if search else 2.2):
            choices.append((distance,j))
    if not choices:
        return None
    best = min(choices)[1]
    keep = cv2.dilate(np.uint8(components==best),np.ones((5,5),np.uint8))
    weight = keep*coverage*(residual<32.**2)
    mass = float(weight.sum())
    if not 1.7*radius**2 < mass < 4.8*radius**2:
        return None
    hsum = weight.sum(axis=0)
    vsum = weight.sum(axis=1)
    u0 = float(hsum @ np.arange(l,r)/mass)
    v0 = float(vsum @ np.arange(t,u)/mass)
    # Correct projected area of an off-axis sphere to first order in R/Z.
    factor = sqrt(1.+((u0-319.5)**2+(v0-239.5)**2)/560.**2)
    return u0,v0,sqrt(mass/(pi*factor))


class Clip:
    """Start a new clip for each new empty Ready image and initial held batch."""
    def __init__(self):
        self.first = True
        self.mark = self.reference = self.held = self.color = None
        self.rows = []
        self.last = None
        self.now = -np.inf

    def read(self, now, blade, frames, images):
        if not isfinite(now) or now<=self.now:
            raise ValueError("Unordered observation")
        self.now = now
        side = {im.stamp:im for im in images.side} if images else {}
        for f in frames:
            if (f.processed is None or not f.stamp<=f.processed<=now or
                    self.rows and self.rows[-1].stamp>=f.stamp):
                raise ValueError("Unavailable frame")
            im = side.get(f.stamp)
            if im and not im.stamp<=im.processed<=now:
                raise ValueError("Unavailable image")
            if self.first:
                self.first = False
                ready = images.empty_side if images else None
                if ready and ready.stamp<=ready.processed<f.stamp and blade:
                    mark = detect(ready.bgr)
                    if mark and abs(mark.radius-blade[2])<.15*blade[2]:
                        self.reference,self.mark = ready.bgr,mark
            raw = f.ball
            if raw and not (np.isfinite(raw).all() and 7.<raw[2]<65.):
                raw = None
            if self.held is None and raw and self.mark:
                self.held = tuple(raw)
            spot = None
            if im and self.held:
                if self.color is None and raw:
                    self.color = sample_color(im.bgr,raw)
                center = raw
                if not raw and self.last and f.stamp-self.last[0]<.10:
                    center = self.last[1]
                if center:
                    spot = silhouette(self.reference,im.bgr,center[:2],self.held[2],
                                      self.color,raw is None)
                    if spot:
                        self.last = f.stamp,spot
            self.rows.append(Sample(f.stamp,now,raw,spot))

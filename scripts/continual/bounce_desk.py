"""Local vertical coordinates from the visible paddle and a 40 mm ball.

No hand-eye file, pre-recorded motion, scene coordinates or ground truth.
The wrist corroborates acquisition. It never delays a table exposure.
"""
from collections import deque

import cv2
import numpy as np


# For integer red values, r > threshold equals r > floor(threshold).
# Saturation at 255 still rejects every value above the sensor's range.
_LEVELS = np.arange(256,dtype=np.int16)
_GREEN = np.clip(1.7*_LEVELS+4,33,255).astype(np.uint8)
_BLUE = np.clip(1.45*_LEVELS+4,33,255).astype(np.uint8)


def red_mask(smooth):
    """Exact red-blade thresholds without full-frame floating point arrays."""
    if smooth.dtype!=np.uint8:
        b,g,r = cv2.split(smooth.astype(np.int16))
        return ((r>33)&(r>1.7*g+4)&(r>1.45*b+4)).astype(np.uint8)
    b,g,r = cv2.split(smooth)
    threshold = cv2.max(cv2.LUT(g,_GREEN),cv2.LUT(b,_BLUE))
    return cv2.compare(r,threshold,cv2.CMP_GT) >> 7


def red_face(image):
    """Outer blade contour, including a dim or foreshortened red face."""
    return blade_contour(red_mask(cv2.GaussianBlur(image,(5,5),0)))


def blade_contour(mask):
    return next(blade_candidates(mask),(None,None))


def blade_candidates(mask):
    """Yield eligible whole contours in descending area order."""
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    for c in sorted(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],
                    key=cv2.contourArea,reverse=True):
        area = cv2.contourArea(c)
        if area<750:
            break
        x,y,w,h = cv2.boundingRect(c)
        if min(x,y,mask.shape[1]-x-w,mask.shape[0]-y-h)<2 or w<88 or h>w*.85:
            continue
        center,(a,b),theta = cv2.fitEllipse(c)
        if not (90<b<355 and .10<a/b<.84 and .58<4*area/(np.pi*a*b)<1.22):
            continue
        if not x< center[0]<x+w or not y<center[1]<y+h:
            continue
        t = np.deg2rad(theta)
        axes = np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        yield np.array(center),axes@np.diag([(a/2)**2,(b/2)**2])@axes.T


def blade_reference(rows):
    """Median of recent unobstructed marks. Reject motion during acquisition."""
    points = []
    for row in rows:
        if row.get("blade") is None or row.get("shape") is None:
            continue
        shape = np.asarray(row["shape"])
        if shape.shape!=(2,2) or not np.isfinite(shape).all():
            continue
        size = np.linalg.eigvalsh(shape)
        if 45**2<size[1]<178**2 and size[0]>0:
            points.append([*row["blade"],np.sqrt(size[1])])
    if len(points)>=3:
        ref = np.median(points,axis=0)
        if np.isfinite(ref).all() and np.sum(np.linalg.norm(points-ref,axis=1)<10)>=3:
            return ref
    raise ValueError("Keep the whole red paddle still in the table view.")


class Vertical:
    """Estimate local height and release. Do not fabricate horizontal depth."""
    def __init__(self,blade):
        self.blade = np.array(blade,float)
        if (self.blade.shape!=(3,) or not np.isfinite(self.blade).all()
                or not 45<self.blade[2]<178):
            raise ValueError("Invalid paddle reference")
        self.history = deque(maxlen=10)
        self.anchor = self.previous = self.last_wrist = self.radius = None
        self.released = False

    def observe(self,t,mark,wrist,blade):
        x,y,r = self.blade
        if not self.released and blade is not None and np.linalg.norm(np.subtract(blade,[x,y]))>.36*r:
            self.history.clear()
            self.anchor = self.previous = self.last_wrist = None
            return None
        if wrist is not None and 9<wrist[2]<55:
            self.last_wrist = t
        if mark is None:
            return None
        u,v,a = mark
        if not (.12*r<a<.50*r and abs(u-x)<1.12*r and -r<y-v<5*r):
            return None
        old,self.previous = self.previous,(t,u,v)
        if not self.released:
            self.history.append((t,u,v,a))
            while self.history and t-self.history[0][0]>.23:
                self.history.popleft()
            if len(self.history)>=2:
                # Retain a short pause at the top even if earlier samples
                # were the operator bringing the ball into the field.
                _,xs,ys,sizes = np.asarray(list(self.history)[-2:]).T
                radius = np.median(sizes)
                if (.015<=t-self.history[-2][0]<=.085 and
                        np.ptp(xs)<.34*radius and np.ptp(ys)<.20*radius
                        and abs(np.median(xs)-x)<.78*r and y-np.median(ys)>5.5*radius
                        and self.last_wrist is not None and t-self.last_wrist<=.09):
                    self.anchor = t,np.median(xs),np.median(ys)
                    # Blend the known 152 mm face span with the sphere size.
                    self.radius = float(np.clip(radius,.20*r,.31*r))
            if self.anchor is None:
                return None
            start,x0,y0 = self.anchor
            if t-start>.25:
                self.anchor = None
                return None
            if old is not None and .015<=t-old[0]<=.145:
                velocity = (v-old[2])*.020/self.radius/(t-old[0])
                threshold = .26 if y-y0>7*self.radius else .42
                if (threshold<velocity<3.5 and v-y0>.40*self.radius
                        and abs(u-x0)<.50*self.radius and y-v>2.2*self.radius):
                    self.released = True
            if not self.released:
                v = y0
        height = (y-v)*.020/self.radius-.026
        if -.065<height<.5:
            return float(height)
        return None


def advance_contact(player,ticks):
    """Shift the existing learned response in time, with no joint template."""
    update = player.update

    def timed(packet):
        deadline,xy,velocity = packet
        update((max(player.tick,deadline-ticks),xy,velocity))

    player.update = timed

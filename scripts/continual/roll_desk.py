"""CL2009. Public apparent curvature and independent image registration."""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin

import cv2
import numpy as np

from . import descent_reference as gravity, ready_orientation as face


@dataclass(frozen=True, slots=True)
class Mark:
    stamp: float
    read: float
    dx: float
    gap: float

    def __post_init__(self):
        if not all(map(isfinite,(self.stamp,self.read,self.dx,self.gap))) or self.stamp>self.read:
            raise ValueError("Unavailable observation")

    def rotated(self,angle):
        # Image of a camera rolled by angle. Only needed for sensitivity checks.
        c,s = cos(angle),sin(angle)
        return Mark(self.stamp,self.read,c*self.dx-s*self.gap,s*self.dx+c*self.gap)


@dataclass(frozen=True, slots=True)
class Curve:
    read: float
    origin: float
    constant: float
    speed: float
    quadratic: float

    def at(self,stamp):
        t = stamp-self.origin
        return self.constant+t*(self.speed+t*self.quadratic)


def forecast(points,slope):
    """At the third visible mark, emit a curve in held radii and host seconds."""
    if len(points)!=3:
        raise ValueError("Expected exactly three marks")
    t = np.asarray([p.stamp for p in points])-points[-1].stamp
    if np.min(np.diff(t))<=0 or not isfinite(slope):
        raise ValueError("Invalid time or curvature")
    x = np.asarray([p.dx for p in points])
    q = -.5*9.81/.020*slope
    speed,offset = np.polyfit(t,x-q*t*t,1)
    last = points[-1]
    return Curve(last.read,last.stamp,float(offset),float(speed),q)


class Descent:
    """Confirm one low only after seeing a rise. No physical contact inference."""

    def __init__(self):
        self.marks = []
        self.done = False

    def append(self,p):
        if self.done:
            raise ValueError("Already complete")
        if self.marks and (p.stamp<=self.marks[-1].stamp or p.read<self.marks[-1].read):
            raise ValueError("Unordered observation")
        self.marks.append(p)
        if len(self.marks)>=3:
            a,b,c = self.marks[-3:]
            self.done = a.gap>b.gap<min(3.8,c.gap)
        return self.done

    @property
    def flight(self):
        return self.marks[:-2] if self.done else []


class Apparent:
    """Common horizontal curvature in relative marks. Never a blade tilt."""

    def __init__(self):
        self.xy = self.yy = 0.
        self.slopes = []

    @property
    def slope(self):
        return self.xy/self.yy if self.yy else 0.

    def update(self,descent):
        points = descent.flight
        if len(points)<5:
            return False
        t = np.array([p.stamp for p in points])
        z = np.array([(p.dx,p.gap) for p in points])
        A = np.stack([np.ones_like(t),t-t.mean()],axis=1)
        x,y = (z-A@np.linalg.lstsq(A,z,rcond=None)[0]).T
        if y@y<.1:
            return False
        xy,yy = float(x@y),float(y@y)
        self.xy += xy
        self.yy += yy
        self.slopes.append(xy/yy)
        return True


@dataclass(frozen=True, slots=True)
class Features:
    points: np.ndarray
    descriptors: np.ndarray


def features(image):
    """Static texture above the blade. Discard the actual image after processing."""
    if image is None or image.shape!=(480,640,3) or image.dtype!=np.uint8:
        return None
    field = cv2.cvtColor(image[:224],cv2.COLOR_BGR2GRAY)
    if field.std()<5.:
        return None
    finder = cv2.ORB_create(nfeatures=900,edgeThreshold=14,fastThreshold=10,nlevels=6)
    keys,desc = finder.detectAndCompute(field,None)
    if len(keys)<12:
        return None
    return Features(np.array([p.pt for p in keys]),desc)


def registration(before,after):
    """Signed relative roll of a fixed background, conditional on its stability."""
    if before is None or after is None:
        return None
    match = cv2.BFMatcher(cv2.NORM_HAMMING)
    def links(a,b):
        return {(u.queryIdx,u.trainIdx) for u,v in
                match.knnMatch(a.descriptors,b.descriptors,k=2) if u.distance<.78*v.distance}
    pairs = sorted(links(before,after) & {(j,i) for i,j in links(after,before)})
    if len(pairs)<9:
        return None
    a,b = np.array(pairs).T
    x,y = before.points[a],after.points[b]
    model,inliers = cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=2.5)
    if model is None:
        return None
    support = inliers[:,0].astype(bool)
    scale = hypot(*model[:,0])
    if (not .75<scale<1.30 or support.sum()<9 or support.mean()<.35
            or np.ptp(x[support,0])<160.):
        return None
    return -atan2(model[1,0],model[0,0])


class Reference:
    """Carry a completed CL2001 axis across idle images. No action or trigger."""

    def __init__(self,empty,axis):
        self.view = features(empty)
        self.axis = axis

    def read(self,empty):
        if self.axis is None or self.view is None:
            return face.MISSING,None
        delta = registration(self.view,features(empty))
        if delta is None:
            return face.MISSING,None
        mark = face.detect(empty)
        if mark is None:
            return face.MISSING,None
        new = gravity.Axis(self.axis.roll+delta,hypot(self.axis.sigma,.015),self.axis.parts)
        return gravity.tilt(mark.normal,new),new


def observed_axis(samples,center):
    """Fallback for CL1998 clips with missing or unstable held history.

    Requires independent image-space ball marks and a fixed empty-image center.
    Use only an interior rebound arc, after the two visible lows. The mark from
    the moving blade must not replace the fixed center.
    """
    if center is None:
        return None
    marks = []
    stamp = read = -np.inf
    for p in samples:
        if not stamp<p.stamp<=p.read or p.read<read:
            raise ValueError("Unavailable exposure")
        stamp,read = p.stamp,p.read
        spot = p.spot or p.raw
        if spot is None:
            continue
        if not np.isfinite(spot).all() or not 7.<spot[2]<65.:
            return None
        marks.append([stamp,*spot])
    if len(marks)<8:
        return None
    data = np.array(marks)
    t,x,y,r = data.T
    radius = float(np.median(r))
    lows = [i for i in range(1,len(data)-1)
            if y[i-1]<y[i]>y[i+1] and abs(y[i]-center[1])<3.8*radius]
    if len(lows)<2:
        return None
    i,j = lows[:2]
    rows = data[i+1:j]
    if (len(rows)<4 or max(np.diff(t[i:j+1]))>.106 or
            min(y[i],y[j])-min(rows[:,2])<radius):
        return None
    t,x,y,_ = rows.T
    t = t-t.mean()
    basis = np.column_stack((np.ones_like(t),t))
    values = np.stack([x,y,t*t],axis=1)
    u,v,s = (values-basis@np.linalg.lstsq(basis,values,rcond=None)[0]).T
    accel = 2.*(s@v)/(s@s)*.020/radius
    if not 5.<accel<15. or v@v<(.22*radius)**2:
        return None
    slope = (v@u)/(v@v)
    residual = np.linalg.norm(u-slope*v)/np.sqrt(len(rows)-2)
    if abs(slope)>.30 or residual>.16*radius:
        return None
    sigma = hypot(max(.04*radius,residual)/np.linalg.norm(v),.005)
    return gravity.Axis(atan2(slope,1.),sigma)


def completed(samples,center,normal):
    """Compare the CL2001 lesson with an independent-center fallback."""
    data = gravity.observed(samples,center,normal)
    ordinary = gravity.lesson(*data[:3])
    return ordinary,ordinary or observed_axis(samples,center)

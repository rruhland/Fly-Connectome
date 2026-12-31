"""CL2041. Visible support descriptors from completed public exposures only."""
from dataclasses import dataclass
from math import sqrt
import numpy as np
from . import release_optics as legacy, support_arc as arc

SECTORS = 24


@dataclass(frozen=True)
class Shape:
    # Per-sector averages in three radial bands and motion blur statistics.
    sectors: np.ndarray
    mass: float
    spread: float


def sample(empty,current,mark,radius,color):
    """Remove the stationary background and its exposure mixture with ball color."""
    import cv2
    x,y = mark[:2]
    l,t,r,b = (round(z) for z in (x-2.4*radius,y-2.4*radius,x+2.4*radius,y+2.4*radius))
    if color is None or radius<5. or l<0 or t<0 or b>empty.shape[0] or r>empty.shape[1]:
        return None
    crop = np.s_[t:b,l:r]
    wall = empty[crop].astype(np.float32)
    difference = current[crop].astype(np.float32)-wall
    ball = color-wall
    def inner(a,b):
        return np.einsum("ijk,ijk->ij",a,b)
    alpha = np.clip(inner(difference,ball)/np.maximum(900.,inner(ball,ball)),0.,1.)
    residual = difference-ball*alpha[...,None]
    d,q = inner(difference,difference),inner(residual,residual)
    keep = (d>24.**2)&(q>16.**2)&(q>.12*d)
    seen = cv2.morphologyEx(keep.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    a = (np.arange(l,r,dtype=np.float32)[None,:]-x)/radius
    h = (np.arange(t,b,dtype=np.float32)[:,None]-y)/radius
    distance = a*a+h*h
    theta = np.arctan2(h,a)
    slot = np.floor((theta/(2.*np.pi)+.5)*SECTORS).astype(int)%SECTORS
    valid = (distance>=.84**2)&(distance<2.30**2)
    band = (distance>=1.22**2).astype(int)+(distance>=1.65**2)
    code = (slot+band*SECTORS)[valid]
    counts = np.bincount(code,minlength=3*SECTORS)
    votes = np.bincount(code,weights=seen[valid],minlength=3*SECTORS)
    bins = (votes/np.maximum(counts,1.)).reshape(3,SECTORS)
    signal = np.maximum(alpha-.10,0.)*(q<25.**2)*(distance<2.1**2)
    mass = signal.sum()
    if mass<.36*radius**2:
        return None
    density = signal/mass
    def variance(z):
        return np.sum(density*z*z)-np.sum(density*z)**2
    return Shape(bins,float(mass/radius**2),float(variance(h)-variance(a)))


def describe(held,now):
    def pooled(rings):
        local,near,far = rings
        bridge = np.minimum(near,np.maximum(local,far))
        smooth = .5*near+.25*(np.roll(near,1)+np.roll(near,-1))
        return np.array([local.mean(),near.mean(),far.mean(),smooth.max(),
                         bridge.max(),bridge.mean(),np.sort(smooth)[-5:].mean(),
                         np.mean(near>.25),np.max(near+np.roll(near,SECTORS//2))])
    before,after = pooled(held.sectors),pooled(now.sectors)
    residual = np.minimum(held.sectors,now.sectors).sum()/max(.5,held.sectors.sum())
    # Indifferent to a common circular permutation or reflection of all sectors.
    return np.r_[after,after-before,after/(before+.1),residual]


class Observer:
    """Retain a supported stationary reference. No raw images leave the call."""
    def __init__(self):
        self.watch = legacy.Observer()
        self.initial = None
        self.last = None

    def read(self,now,blade,frames,images):
        earlier = self.watch.tracker._wrist
        evidence = self.watch.read(now,blade,frames,images)
        out = dict(paired=evidence.paired,point=None,pair=None)
        tracker = self.watch.tracker
        rest = tracker._rest
        if images is None or rest is None:
            self.initial = self.last = None
            return out
        side = {f.stamp:f.bgr for f in images.side}
        wrist = {f.stamp:f.bgr for f in images.wrist}
        empty = (images.empty_side.bgr,images.empty_wrist.bgr)
        if rest.t in side and rest.wrist_stamp in wrist:
            marks = ((rest.x,rest.y,rest.radius),rest.wrist)
            observed = (side[rest.t],wrist[rest.wrist_stamp])
            colors = [arc.sample_color(img,m) for img,m in zip(observed,marks,strict=True)]
            lock = [sample(e,img,m,m[2],color) for e,img,m,color in zip(empty,observed,marks,colors,strict=True)]
            if all(lock):
                self.initial = rest.t,colors,lock
        if self.initial is None or not frames:
            return out
        lock,colors,old = self.initial
        f = frames[-1]
        if (f.ball is None or f.face is None or f.stamp not in side or f.stamp!=evidence.strict.stamp
                or not 0.<f.stamp-lock<=.30 or not 0.<=now-f.stamp<=.065):
            return out
        scale = .020/rest.radius
        down = (f.ball[1]-rest.y)*scale
        offset = abs(f.ball[0]-rest.x)*scale
        if not (.005<=down<=.21 and offset<=.044):
            return out
        prior = self.last
        self.last = f.stamp,down
        speed = None
        if prior is not None:
            dt = f.stamp-prior[0]
            if .012<=dt<=.099:
                speed = (down-prior[1])/dt+4.905*dt
        out["point"] = [f.stamp,down,speed]
        earlier = max([earlier,*(q.wrist_stamp for q in frames[:-1] if q.wrist is not None)])
        if (f.wrist is None or f.wrist_stamp not in wrist or f.wrist_repeated
                or f.wrist_stamp<=max(earlier,rest.wrist_stamp) or abs(f.stamp-f.wrist_stamp)>.045
                or not 0.<=now-f.wrist_stamp<=.085):
            return out
        dx,dy,r = rest.wrist
        w = f.wrist
        drop = (w[1]-dy)*.020/r
        if not (.0015<drop<.30 and abs(w[0]-dx)<1.5*r and .60<w[2]/r<1.9):
            return out
        radii = (rest.radius,float(np.clip(w[2],.9*r,1.25*r)))
        current = [sample(e,img,m,radius,color) for e,img,m,radius,color in zip(
            empty,(side[f.stamp],wrist[f.wrist_stamp]),(f.ball,w),radii,colors,strict=True)]
        if all(current):
            x = np.array([describe(h,y) for h,y in zip(old,current,strict=True)])
            out["pair"] = dict(x=x.tolist(),smear=[z.spread for z in current],wrist=drop,
                               available=evidence.strict.projected is not None,
                               count=len(tracker._track.points))
        return out

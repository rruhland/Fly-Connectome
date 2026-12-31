"""CL1998. A visible gravity reference across descents and rebound arcs."""
from dataclasses import dataclass
from math import asin, atan, cos, hypot, sin, sqrt

import numpy as np

from .ready_orientation import MISSING, Reading

F = 560.
RADIUS = .020
G = 9.81


@dataclass(frozen=True,slots=True)
class Axis:
    roll: float
    sigma: float
    parts: int = 1


@dataclass(frozen=True,slots=True)
class Arc:
    axis: Axis
    dx: float
    dy: float
    depth: float | None
    n: int
    span: float

    def lateral(self,axis):
        return self.dx*cos(axis.roll)-self.dy*sin(axis.roll)


def combine(items):
    """Precision weighting with an extra variance term for divergent estimates."""
    seen = [i for i in items if i]
    if not seen:
        return None
    r = np.array([v.roll for v in seen])
    w = np.array([1./v.sigma**2 for v in seen])
    if len(r)>2:
        # Limit the leverage of deviations from the median across drops.
        w = w*np.minimum(1.,.041/np.maximum(.0001,abs(r-np.median(r))))
    mean = float(w@r/w.sum())
    extra = max(1.,w@((r-mean)**2)/max(1,len(w)-1))
    return Axis(mean,sqrt(extra/w.sum()),sum(v.parts for v in seen))


def tilt(normal,axis):
    if normal is None or axis is None:
        return MISSING
    value = normal[0]*cos(axis.roll)-normal[1]*sin(axis.roll)
    if not np.isfinite(value) or abs(value)>.40:
        return MISSING
    return Reading(asin(value),hypot(axis.sigma,.004),True)


def points(samples,center,raw=False):
    """A held reference, visible descent and optional interior of the first rebound."""
    if center is None:
        return None
    rows = []
    stamp = read = -np.inf
    for p in samples:
        if not (stamp<p.stamp<=p.read and p.read>=read):
            raise ValueError("Unavailable camera history")
        stamp,read = p.stamp,p.read
        if not (p.raw or p.spot):
            continue
        mark = p.raw if raw or not p.spot else p.spot
        if mark:
            rows.append([stamp,*mark,0. if raw or not p.spot else 1.])
    if len(rows)<7:
        return None
    data = np.asarray(rows)
    held = [p.raw for p in samples if p.raw][:5]
    if len(held)<5 or not np.isfinite(held).all():
        return None
    x,y,r = np.median(held,axis=0)
    gap = center[1]-y
    if not (7.<r<65. and 4.*r<gap<18.*r and max(np.ptp(np.array(held)[:,:2],axis=0))<.18*r):
        return None
    moving = np.flatnonzero(data[:,2]>y+.16*r)
    if not len(moving) or moving[0]<5:
        return None
    start = int(moving[0])
    # Stop at a measured low. A rebound must climb a full held radius.
    lows = [i for i in range(start,len(data)-1)
            if data[i,2]>max(data[i-1,2],data[i+1,2],y+.55*gap)]
    first = lows[0] if lows else len(data)
    fall = data[start:first]
    if not lows and len(fall) and fall[-1,2]>y+.85*gap:
        fall = fall[:-1]
    confirmed = bool(lows and data[first,2]-np.min(data[first+1:,2])>r)
    arc = data[first+1:lows[1]] if len(lows)>1 else data[:0]
    return (x,y,r),fall,arc,confirmed


def depth_scale(times,segment,r,dip,measure):
    """Infer Z/f in metres per pixel from the projected sphere's color mass."""
    bend = (.5*G*dip/F)*times**2
    base = RADIUS/r
    take = segment[:,4]>0
    drift = None
    if measure and take.sum()>=3 and np.ptp(times[take])>.056:
        t = times[take]
        # Small rasterized rim, visible in pilot frames even without movement.
        sizes = RADIUS/(segment[take,3]-.55)
        adjusted = sizes-bend[take]
        shift = t-np.mean(t)
        b = float((shift@adjusted)/(shift@shift))
        a = float(np.mean(adjusted)-b*t.mean())
        if .75*base<a<1.25*base and abs(b)*F<.40:
            drift,base = b,a
    linear = drift or 0.
    return base+linear*times+bend,base,drift


def measure(held,segment,normal,mode="area",descent=True):
    """Remove unknown horizontal and vertical intercepts and speeds in one arc."""
    if normal is None or len(segment)<(2 if descent else 4):
        return None
    x,y,r = held
    t,u,v,_,spot = segment.T
    if max(np.diff(t))>.106 or np.ptp(v)<.65*r:
        return None
    if descent:
        # Time of intercept is an estimate, uncertain under nonzero release speed.
        dt = np.sqrt(np.maximum(0.,(v-y)*2.*RADIUS/(r*G)))
        time = t-np.median(t-dt)
        if time[0]<-.005 or time[-1]>.29 or np.ptp(t-dt)>.027:
            return None
    else:
        time = t-np.mean(t)
    dip = float(-normal[2]) if mode in ("project","area") else 0.
    scale,base,drift = depth_scale(time,segment,r,dip,mode=="area")
    U,V = (u-319.5)*scale,(v-239.5)*scale
    sigma = np.where(spot>0,.24,.44)*scale
    if descent:
        # Weak held-center anchor. The unknown initial vertical velocity and
        # a possible finger bias make this less precise than a moving center.
        U,V = np.r_[(x-319.5)*base,U],np.r_[(y-239.5)*base,V]
        time = np.r_[0.,time]
        sigma = np.r_[.00060,sigma]
    w = 1./sigma**2
    weights = w/w.sum()
    s = time-weights@time
    gradient = (s*w)/((s*w)@s)
    ux,vy = gradient@U,gradient@V
    def residual(a):
        return a-weights@a-s*(gradient@a)
    du,dv,ds = map(residual,(U,V,time**2))
    den = (dv*w)@dv
    if den<8. or (ds*w)@ds<=0:
        return None
    acceleration = 2.*(ds*w)@dv/((ds*w)@ds)
    slope = (dv*w)@du/den
    noise = np.sum(w*(du-slope*dv)**2)/max(1,len(s)-3)
    if not (5.<acceleration<15. and abs(slope)<.30 and noise<19.):
        return None
    se = hypot(sqrt(max(1.,noise)/den),.003)
    axis = Axis(atan(slope),se)
    # Depth speed near the gravity-free tangent, positive toward the camera.
    depth = None
    if drift is not None:
        along = vy*cos(axis.roll)+ux*sin(axis.roll)
        correction = (gradient@(time**2))*.5*G*sqrt(1.-dip**2)
        depth = float((along-correction)*dip-drift*F*sqrt(1.-dip**2))
    return Arc(axis,float(ux),float(vy),depth,len(t),float(np.ptp(t)))


def displacement(held,segment):
    x,y,r = held
    if not len(segment) or segment[-1,2]-y<.65*r:
        return None
    _,u,v,*_ = segment[-1]
    return Axis(atan((u-x)/(v-y)),.025)


def observed(samples,center,normal,mode="area"):
    """Read the latest prefix, never a later delivery. Raw mode uses ordinary marks."""
    data = points(samples,center,mode=="raw")
    if not data:
        return None,None,False,None
    held,fall,arc,confirmed = data
    descent = measure(held,fall,normal,mode)
    rebound = measure(held,arc,normal,mode,False)
    return descent,rebound,confirmed,displacement(held,fall)


def lesson(fall,rebound,confirmed,include_rebound=True):
    if not confirmed:
        return None
    return combine((fall and fall.axis,include_rebound and rebound and rebound.axis))


def shifted(old,new):
    """Conservative appearance check. A pure roll can escape a center check."""
    return (old is None or new is None or hypot(old[0]-new[0],old[1]-new[1])>18.)


class Memory:
    """One lens, changing grips. Discard history on known camera changes."""
    def __init__(self):
        self.axes = []
        self.center = None
        self.current = None
        self.last = None

    def begin(self,clip):
        """Once after the first public read of each new clip."""
        if self.current is not None or self.last is clip:
            raise ValueError("Expected a new clip")
        self.current = clip
        center = clip.mark.center if clip.mark else None
        if shifted(self.center,center):
            self.axes.clear()
        self.center = center
        return self.read()

    def read(self,live=False):
        """Include an unconfirmed partial descent only on explicit request."""
        clip = self.current
        if clip is None or not clip.mark:
            return MISSING
        axes = list(self.axes)
        if live:
            fall = observed(clip.rows,clip.mark.center,clip.mark.normal)[0]
            if fall:
                axes.append(fall.axis)
        return tilt(clip.mark.normal,combine(axes))

    def finish(self):
        """A lesson applies from the next clip onward."""
        clip = self.current
        if clip is None:
            raise ValueError("No open clip")
        self.last,self.current = clip,None
        if clip.mark:
            data = observed(clip.rows,clip.mark.center,clip.mark.normal)
            axis = lesson(*data[:3])
            if axis:
                self.axes.append(axis)
                return axis
        return None

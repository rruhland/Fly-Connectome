"""One observable component of face tilt from ordinary drops and joint feedback."""
from collections import deque

import numpy as np

from .bounce_outline import normal


def descent(rows,active):
    """Image line through the falling ball, from time and center marks only."""
    if active is None:
        return None
    seen = np.array([(t,x[0],x[1]) for t,x in rows if x is not None
                     and active-.32<=t<=active+.105 and 8.<x[2]<55.])
    if len(seen)<3 or not np.isfinite(seen).all():
        return None
    t,x,y = seen.T
    if np.any(np.diff(t)<=0):
        return None
    # Cut at the first upward reversal after a rapid descent. A long held
    # period supplies a stationary center without repeated leverage on the fit.
    fast = np.flatnonzero((np.diff(y)/np.diff(t)>640.) & (np.diff(y)>15.))
    if not len(fast):
        return None
    i = fast[0]
    j = i+1
    while j+1<len(t) and y[j+1]>y[j]+4. and t[j+1]-t[j]<.10:
        j += 1
    while i>0 and t[j]-t[i-1]<=.24 and y[i-1]<y[i]+3. and t[i]-t[i-1]<.105:
        i -= 1
    if j-i<2 or not 56.<y[j]-y[i]<355. or not .05<t[j]-t[i]<.245:
        return None
    x,y = x[i:j+1],y[i:j+1]
    # Orthogonal image axis is (1,-slope). Use long pairs so located-center
    # jitter in two consecutive exposures cannot set the direction.
    dy = y[:,None]-y
    use = dy>.45*np.ptp(y)
    slope = np.median((x[:,None]-x)[use]/dy[use])
    intercept = np.median(x-slope*y)
    if abs(slope)>.55 or np.max(abs(x-slope*y-intercept))>7.:
        return None
    return float(slope),float(intercept)


def transverse(line,focal=600.):
    """Unit normal of the camera plane through the fitted descent line."""
    slope,x = line
    axis = np.array([1.,-slope,(320.-240.*slope-x)/focal])
    return axis/np.linalg.norm(axis)


def drift(rows,line,active):
    """Estimate the cross-view launch error after a fall and visible reversal.

    Compare a low point and later marks during the rise. Center differences
    remove the held offset. Subtract the apparent vertical component using
    the same drop's fitted line. This also includes release drift and spin.
    """
    seen = [(t,x) for t,x,_,_ in rows if active-.035<=t<=active+.39 and x is not None
            and 8.<x[2]<55.]
    if len(seen)<3:
        return None
    radii = [np.sqrt(np.linalg.eigvalsh(m)[-1]) for t,_,_,m in rows
             if active-.32<=t<=active and m is not None]
    if not radii or not 45.<np.median(radii)<150.:
        return None
    scale = np.median(radii)/.076
    for i,(t,x) in enumerate(seen[:-1]):
        if t-active>.22:
            break
        if i==0 or x[1]-seen[i-1][1][1]<4. or seen[i+1][1][1]>x[1]-5.:
            continue
        rates = []
        for s,y in seen[i+1:]:
            if s-t>.18:
                break
            if s-t<.048 or x[1]-y[1]<.018*scale:
                continue
            rates.append((y[0]-x[0]-line[0]*(y[1]-x[1]))/(scale*(s-t)))
        if rates:
            # A 20 cm drop at ordinary gravity gives a normal impulse
            # near 3 m/s. This converts lateral speed into a small angle.
            v = float(np.median(rates))
            if abs(v)<.8:
                return v/3.
        return None
    return None


def direction(n,changed,h,dq):
    """Resolve the horizontal camera axis in the two pitch/roll directions.

    Only their relative rotation is needed. Infer it from movement of the
    visible disk and pitch and roll actually measured in the same interval.
    """
    p,r = dq
    size = np.hypot(p,r)
    if not .014<size<.36:
        return None
    side = np.cross(n,h)
    if np.linalg.norm(side)<1.e-6:
        return None
    side /= np.linalg.norm(side)
    x = np.cross(side,n)@changed
    y = side@changed
    length = np.hypot(x,y)
    if not .42*size<length<1.8*size:
        return None
    return np.array([p*x+r*y,r*x-p*y])/(size*length)


def observe(rows,active,encoders,*,weighted=False):
    """Estimate signed tilt and the camera direction after one completed drop.

    Rows contain host timestamp, ball mark, blade center and squared axes.
    Encoder rows contain host timestamp and five observed joints in radians.
    Only observations available before issuing the next pose are used.
    """
    line = descent([(t,x) for t,x,_,_ in rows],active)
    if line is None or len(encoders)<3:
        return None
    h = transverse(line)
    views = [(t,normal(c,m)) for t,_,c,m in rows]
    initial = [n for t,n in views if active-.45<=t<active-.06 and n is not None]
    if len(initial)<3:
        return None
    n = np.median(initial,axis=0)
    n /= np.linalg.norm(n)
    error = float(np.arcsin(np.clip(n@h,-1.,1.)))
    if abs(error)>.22:
        return None
    clock = np.array([t for t,_ in encoders])
    joints = np.stack([q[:5] for _,q in encoders])
    rest = joints[(clock>=active-.2)&(clock<=active+.001)]
    if not len(rest) or not np.isfinite(joints).all():
        return None
    q0 = np.median(rest,axis=0)
    directions,weights = [],[]
    for t,changed in views:
        if changed is None or t<active+.08:
            continue
        # Approximate exposure midpoint from host delivery and frame period.
        index = np.argmin(abs(clock-(t-.05)))
        if abs(clock[index]-(t-.05))>.024:
            continue
        dq = joints[index]-q0
        movement = (dq[1:4].sum(),dq[4])
        u = direction(n,changed,h,movement)
        if u is not None:
            directions.append(u)
            weights.append(np.hypot(*movement)**2)
    axis = None
    if directions:
        # With nearly constant pixel noise the angular variance is largest
        # for small movements. Require multiple frames of visible motion.
        v = np.average(directions,axis=0,weights=weights if weighted else None)
        supported = len(weights)>=3 and max(weights)>=np.deg2rad(2.)**2
        if (not weighted or supported) and np.linalg.norm(v)>(.90 if weighted else .68):
            axis = v/np.linalg.norm(v)
    first = np.argmin(abs(clock-active-.080))
    launch = np.zeros(2)
    if abs(clock[first]-active-.080)<.021:
        dq = joints[first]-q0
        launch = np.clip([dq[1:4].sum(),dq[4]],-.07,.07)
    return dict(error=error,axis=axis,slope=line[0],views=len(directions),launch=launch,
                drift=drift(rows,line,active))


class Plumb:
    """Learn a local pitch and roll offset from a short history of actual drops."""
    def __init__(self,mode="relative"):
        self.mode = mode
        self.errors = deque(maxlen=6)
        self.axes = deque(maxlen=6)
        self.lines = deque(maxlen=6)
        self.launch = deque(maxlen=6)

    def axis(self):
        if not self.axes:
            return None
        v = np.mean(self.axes,axis=0)
        return v/np.linalg.norm(v) if np.linalg.norm(v)>.60 else None

    def update(self,observation,offset):
        if observation is None:
            return
        slope = observation["slope"]
        if self.lines and abs(slope-np.median(self.lines))>.12:
            self.lines.clear()
            self.errors.clear()
            self.axes.clear()
            self.launch.clear()
        self.lines.append(slope)
        if observation["axis"] is not None:
            self.axes.append(observation["axis"])
        error = observation["error"]
        if self.mode in ("drift","blend","rebound","opposite"):
            response = observation["drift"]
            if response is None:
                if self.mode in ("rebound","opposite"):
                    return
            elif self.mode=="blend":
                error = (error+response)/2
            else:
                error = -response if self.mode=="opposite" else response
        self.errors.append((error,np.array(offset,float)))
        self.launch.append(observation["launch"])

    def request(self):
        u = self.axis()
        if u is None or len(self.errors)<2:
            return np.zeros(2)
        if self.mode=="reverse":
            u = -u
        if self.mode=="rotated":
            u = np.array([-u[1],u[0]])
        estimates = [e-u@x for e,x in self.errors]
        target = -np.median(estimates)
        if self.mode=="last":
            target = -estimates[-1]
        if self.mode in ("shrink","balance"):
            target *= len(estimates)/(len(estimates)+2.)
        correction = u*target
        if self.mode in ("balance","opening","direct"):
            if self.mode=="direct":
                correction = np.zeros(2)
            correction -= .65*np.median(self.launch,axis=0)
        return correction*min(1.,np.deg2rad(3.)/max(np.linalg.norm(correction),1.e-8))

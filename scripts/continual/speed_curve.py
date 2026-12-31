"""CL1981. Public side arc and body observations, no scorer or device."""
from dataclasses import dataclass
import numpy as np
from . import rebound_error as original

READS = 28
TURN_COUNT = 3


def line(t,x):
    """Fit on one side of a shutter-spanning sample in a local time chart."""
    tm = t.mean(axis=-1)
    ym = x.mean(axis=-1)
    tc = t-tm[...,None]
    v = (tc*x).sum(axis=-1)/np.maximum(1.e-7,(tc*tc).sum(axis=-1))
    intercept = ym-v*tm
    error = x-ym[...,None]-v[...,None]*tc
    return v,intercept,np.mean(error**2,axis=-1)


def turns(time,ball,face,seen=None):
    """Rows of public marks in metres, positive up. No ordinal from the court.

    Return closing speed, speed ratio relative to the face, precision weight,
    turn time, vertical face speed and ball speed after the visual event.
    """
    n,h = time.shape
    if min(h,READS)<7 or time.shape!=ball.shape or time.shape!=face.shape:
        raise ValueError("Expected a batch of complete optical rows")
    at = np.arange(3,h-3)
    window = at[:,None]+np.arange(-3,4)
    t = time[:,window]-time[:,at,None]
    # Subtract modeled acceleration to estimate velocity at the center time.
    y = ball[:,window]+4.905*t*t
    u,p,res1 = line(t[:,:,:3],y[:,:,:3])
    v,q,res2 = line(t[:,:,4:],y[:,:,4:])
    delta = (p-q)/np.maximum(v-u,.15)
    tau = delta.clip(-.045,.045)
    lower,upper = u-9.81*tau,v-9.81*tau
    # Interpolate face movement in observed image coordinates. The derivative
    # of a local quadratic follows the left and right secants.
    face0 = face[:,at]
    a,b = t[:,:,2],t[:,:,4]
    left = (face0-face[:,at-1])/np.maximum(-a,.005)
    right = (face[:,at+1]-face0)/np.maximum(b,.005)
    curve = (right-left)/np.maximum(.01,b-a)
    slope = left-curve*a
    lift = slope+2.*curve*tau
    level = face0+tau*(slope+tau*curve)
    gap = p+u*tau-4.905*tau**2-level
    incoming = lift-lower
    departure = upper-lift
    raw = departure/np.maximum(incoming,.1)
    center = np.where(tau>0,b,-a)
    residual = (res1+res2)/.0035**2
    mismatch = ((gap-.022)/.010)**2
    uncertainty = ((left-right)/.38)**2+(tau/.022)**2
    reliability = 1./(1.+.35*residual+.6*mismatch+.25*uncertainty)
    dt = np.diff(t,axis=-1)
    use = ((.010<=dt.min(axis=2))&(dt.max(axis=2)<=.079)&
           (np.abs(delta)<=.85*center)&(lower<-.30)&(upper>.18)&
           (incoming>.48)&(incoming<3.2)&(raw>.12)&(raw<1.5)&
           (gap>-.006)&(gap<.055)&(reliability>.08))
    if seen is not None:
        use &= np.all(seen[:,window],axis=2)
    # One local maximum of reliability per turn, then chronological order.
    weight = np.where(use,reliability,0.)
    around = np.pad(weight,((0,0),(1,1)))
    keep = (weight>around[:,:-2]) & (weight>=around[:,2:])
    weight = np.where(keep,weight,0.)
    when = time[:,at]+tau
    candidates = np.stack((incoming,raw,weight,when,lift,upper),axis=-1)
    entries = []
    index = np.arange(n)
    for _ in range(TURN_COUNT):
        pick = (weight>0.).argmax(axis=1)
        valid = weight[index,pick]>0.
        entries.append(np.where(valid[:,None],candidates[index,pick],0.))
        weight = np.where(when>when[index,pick,None]+.090,weight,0.)
    return np.stack(entries,axis=1)


def encode(time,ball,face,observed):
    a = turns(time,ball,face,observed)
    return a


@dataclass(frozen=True)
class Reading:
    arcs: tuple
    old: tuple | None
    lag: tuple | None
    observations: int


class Trace(original.Trace):
    def __init__(self):
        super().__init__(normalized=True)
        self.points = []
        self.started = None
        self.active = 0

    def observe(self,obs,proposal,receipt):
        super().observe(obs,proposal,receipt)
        if not self.valid or proposal.ended or self.active>=21 or obs.blade is None:
            return
        if proposal.enabled:
            self.active += 1
            if self.started is None:
                self.started = obs.time
        scale = .076/obs.blade[2]
        for frame in obs.frames:
            if frame.ball is None or frame.face is None:
                continue
            if frame.stamp>obs.time or (frame.processed is not None and frame.processed>obs.time):
                self.valid = False
                return
            y = (obs.blade[1]-frame.ball[1])*scale
            z = (obs.blade[1]-frame.face[1])*scale
            if (not np.isfinite((frame.stamp,y,z)).all() or
                    (self.points and frame.stamp<=self.points[-1][0])):
                continue
            if -.03<y-z<.33:
                self.points.append((frame.stamp,y,z))
        if self.started is None:
            self.points = self.points[-7:]

    def reading(self):
        if not self.valid or self.started is None:
            return None
        data = np.zeros((READS,3))
        k = min(len(self.points),READS)
        data[:k] = self.points[:k]
        seen = np.arange(READS)<k
        arcs = encode(*(x[None] for x in data.T),seen[None])[0]
        prior = super().finish()
        old = None if prior is None else prior.error
        lag = None
        if len(self.q)>=9:
            impulse = original.response(np.array([self.ref[:15]]),np.array([self.q[:15]]))[0]
            lag = tuple((impulse@np.array([2.,1.,-1.,-.5])).tolist())
        if lag is None and not np.any(arcs[:,2]):
            return None
        return Reading(tuple(map(tuple,arcs.tolist())),old,lag,k)

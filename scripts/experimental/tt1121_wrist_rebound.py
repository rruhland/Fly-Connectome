"""Monocular flights anchored by a bounce learned from the earlier stereo course."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .tt29_fast_camera import native_ball_pixels
from .tt29_vision import BALL_RADIUS, VERTICAL, IDENTITY, flight_terms
from .tt1050_wrist import center
from .tt1052_wrist_live import WristOnly, course


@dataclass(frozen=True)
class Rebound:
    height: float
    ratio: np.ndarray
    uncertainty: np.ndarray


@lru_cache
def practice():
    """Robust impulse prior from TT37 optical secants, no native bounce labels."""
    with np.load(course.OPTIC) as archive:
        before = archive['rebound_states']
        after = before * [1.,1.,-1.] + archive['rebound_delta']
        take = (before[:,1] < -1.) & (before[:,2] < -.9)
        a, b = before[take], after[take]
        tangential = np.median((a[:,:2]*b[:,:2]).sum(axis=1)/(a[:,:2]**2).sum(axis=1))
        normal = np.median(b[:,2]/a[:,2])
        ratio = np.array([tangential, tangential, normal])
        scale = np.maximum(.055, 1.5*np.median(abs(b-a*ratio),axis=0))
        return Rebound(float(np.median(archive['rebound_z'][take])), ratio, scale)


def sighting(t, camera, sight):
    if sight is None or sight.clipped or sight.area < 5:
        return None
    direction = camera.ray(center(camera,sight))
    slant = np.linalg.norm(direction)
    direction /= slant
    distance = BALL_RADIUS*camera.focal*slant**1.5 / sight.radius
    # Express both the two transverse errors and the size error in pixels.
    angular = camera.focal / distance
    size = 1.5*sight.radius / distance
    proj = angular*(IDENTITY - np.outer(direction,direction))
    proj = np.vstack([proj,size*direction])
    y = proj @ camera.eye
    y[-1] += size * distance
    return t, proj, y, distance, camera.eye


def damp(v):
    return .133*np.clip(np.linalg.norm(v),2.5,10.)


def advance(origin,v,dt):
    damping = damp(v)
    travel,fall = flight_terms(dt,damping)
    return np.r_[origin + travel*v + fall*VERTICAL, v*np.exp(-damping*dt)+travel*VERTICAL]


def free(times, proj, y):
    """Free arc ending at the last ray. Weight apparent radius in pixel units."""
    d = .60
    dt = times - times[-1]
    for _ in range(2):
        travel,fall = flight_terms(dt,d)
        h = np.concatenate([proj,proj*travel[:,None,None]],axis=2).reshape(-1,6)
        b = (y - fall[:,None]*(proj@VERTICAL)).ravel()
        x = np.linalg.lstsq(h,b,rcond=None)[0]
        d = damp(x[3:])
    return x, np.sqrt(np.mean((h@x-b)**2))


def impact(x,now,prior):
    """Contact is the intersection of extrapolated arcs learned from stereo."""
    eta = 0.
    for _ in range(4):
        state = advance(x[:3],x[3:],eta)
        if state[5] >= -.30:
            return None
        eta -= (state[2]-prior.height)/state[5]
        if eta < -.02 or eta > .25:
            return None
    state = advance(x[:3],x[3:],eta)
    if not (-1.4 < state[1] < -.05 and abs(state[0]) < .80):
        return None
    return np.r_[state, state[3:]*prior.ratio, now+eta]


def joint_fit(initial, times, proj, y, prior):
    """Refit the common 3D impact, both velocities and the continuous impact time.

    Reprojection and apparent-size residuals on each side of the bounce plus
    measured uncertainty in table height and velocity change. The time column
    is the negative velocity. Recompute damping after each update.
    """
    x = initial.copy()
    priors = np.zeros((4,10))
    priors[0,2] = .11/.002
    priors[1:,3:6] = np.diag(-.11*prior.ratio/prior.uncertainty)
    priors[1:,6:9] = np.diag(.11/prior.uncertainty)
    labels = np.array([priors[0,2]*prior.height,0.,0.,0.])
    for _ in range(4):
        dt = times - x[9]
        pre = dt <= 0.
        pos, vel = np.empty((2,len(dt),3))
        h = np.zeros((*proj.shape[:2],10))
        h[:,:,:3] = proj
        for subset,idx in ((pre,3),(~pre,6)):
            v = x[idx:idx+3]
            damping = damp(v)
            t = dt[subset,None]
            travel,fall = flight_terms(t,damping)
            pos[subset] = x[:3]+travel*v+fall*VERTICAL
            vel[subset] = np.exp(-damping*t)*v+travel*VERTICAL
            h[subset,:,idx:idx+3] = proj[subset]*travel[:,:,None]
        h[:,:,-1] = -np.einsum('nji,ni->nj',proj,vel)
        err = y - np.einsum('nji,ni->nj',proj,pos)
        A = np.vstack([h.reshape(-1,10), priors])
        b = np.r_[err.ravel(),labels-priors@x]
        dx = np.linalg.lstsq(A,b,rcond=None)[0]
        if abs(dx[9])>.015 or np.linalg.norm(dx[:3])>.10:
            return None
        x += dx
        if np.linalg.norm(dx) < 1.e-5:
            break
    if np.sqrt(np.mean((b-A@dx)**2))>.28 or not (-1.4<x[1]<-.05 and x[4]<-1. and x[7]<-1.):
        return None
    return x


class Arc:
    """Carry the last reliable descent and update it jointly with the rising arc."""
    def __init__(self,prior=None):
        self.rays = deque(maxlen=16)
        self.prior = practice() if prior is None else prior
        self.crossing = None

    def update(self,t,camera,sight):
        r = sighting(t,camera,sight)
        if r is None:
            return
        if not self.rays or t-self.rays[-1][0]>.08:
            self.rays.clear()
        self.rays.append(r)
        if len(self.rays)<4:
            return
        times,proj,y = (np.array(a) for a in list(zip(*self.rays))[:3])
        if self.crossing is not None and -.010<t-self.crossing[9]<.225:
            start = np.searchsorted(times,self.crossing[9]-.21)
            estimate = joint_fit(self.crossing,times[start:],proj[start:],y[start:],self.prior)
            if estimate is not None:
                self.crossing = estimate
            return
        if r[3]>2.1:
            return
        for start in range(max(0,len(times)-7),len(times)-3):
            x,err = free(times[start:],proj[start:],y[start:])
            if err > .20:
                continue
            if not (-1.35<x[1]<.35 and .76<x[2]<1.25 and -8.<x[4]<-1.3 and x[5]<-.45):
                return
            cross = impact(x,t,self.prior)
            if cross is not None:
                self.crossing = cross
            return

    def read(self,t,stock):
        c = self.crossing
        if c is not None and -.20 < t-c[9] < .19 and t-self.rays[-1][0] < .20:
            x = advance(c[:3],c[3:6] if t<c[9] else c[6:9],t-c[9])
            if -1.61 < x[1] < -.15 and (stock is None or stock[4]<0. or x[1]>-1.30):
                return x
        if stock is not None and stock[4]<-.90 and -.49>stock[1]>-1.62 and self.rays:
            # A premature far-racket reversal fit can falsely cue the motor.
            # Reject when it contradicts the latest apparent ball diameter.
            when,_,_,depth,origin = self.rays[-1]
            if t-when < .025:
                expected = np.linalg.norm(stock[:3]-(t-when)*stock[3:]-origin)
                if abs(expected/depth-1.)>.14:
                    return None
        return stock


class WristRebound(WristOnly):
    def __init__(self,nominal,memory):
        super().__init__(nominal,memory)
        self.arc = Arc()

    def step(self,tick,image,q):
        stock = super().step(tick,image,q)
        if image is not None:
            self.arc.update(tick/60,self.at(q),native_ball_pixels(image))
        return self.arc.read(tick/60,stock)

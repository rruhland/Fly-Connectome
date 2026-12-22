"""Local flight learning in image coordinates. No encoder or camera calibration."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Arc:
    time: float
    xy: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    def at(self, t):
        dt = t - self.time
        return self.xy + dt*(self.velocity + .5*dt*self.acceleration)


def fit(samples, acceleration=None):
    t, xy = zip(*samples)
    x = np.asarray(t)-t[-1]
    a = np.column_stack((np.ones(len(t)), x))
    y = np.asarray(xy)
    if acceleration is None:
        a = np.column_stack((a, .5*x*x))
    else:
        y = y-.5*x[:, None]**2*acceleration
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    return Arc(t[-1], coef[0], coef[1], coef[2] if acceleration is None else acceleration)


class View:
    """Learn a local gravity vector and contact level from unregistered tracks.

    An impulse is a discontinuity in velocity. Extrapolate both sides of it
    with common acceleration, then intersect the two paths in time. Reversal
    evidence alone cannot distinguish a hand, desk or paddle impact.
    """
    def __init__(self):
        self.gravity = self.contact = None
        self.last_hit = None
        self.contacts = 0
        self.mass = 0.
        self.trajectory = deque(maxlen=6)
        self.break_track()

    def break_track(self):
        self.trajectory.clear()
        self.arc = self.impulse = self.radius = None

    def predict(self, timestamp):
        if self.arc is None or not 0 < timestamp-self.arc.time <= .11 or self.impulse:
            return None
        return self.arc.at(timestamp)

    def estimate(self):
        """Local height above learned contact (m), vertical speed (m/s), time to contact (s)."""
        if self.arc is None or self.contact is None or self.gravity is None or self.impulse:
            return None
        conversion = -9.81*self.gravity/(self.gravity@self.gravity)
        h = float((self.arc.xy-self.contact)@conversion)
        v = float(self.arc.velocity@conversion)
        dt = (v+math.sqrt(max(0., v*v+19.62*h)))/9.81
        return h, v, dt

    def learn_gravity(self):
        if len(self.trajectory) < 4:
            return
        arc = fit(self.trajectory)
        scale = np.linalg.norm(arc.acceleration)/self.radius
        # A nominal 40 mm sphere viewed side-on yields roughly 490 radii/s².
        # Foreshortening, segmentation and perspective change the image scale.
        if not 55 < scale < 820:
            return
        residual = max(np.linalg.norm(arc.at(t)-p) for t,p in self.trajectory)
        if residual > .22*self.radius:
            return
        weight = ((arc.time-self.trajectory[0][0])/.1)**4
        if self.gravity is None:
            self.gravity = arc.acceleration
        else:
            innovation = arc.acceleration-self.gravity
            weight /= 1 + (np.linalg.norm(innovation)/(.6*np.linalg.norm(self.gravity)))**2
            self.gravity += weight/(weight+self.mass)*innovation
        self.mass = min(60., self.mass+weight)

    def reversal(self, t, p):
        """Confirm only with the next real sample. A missing sample is never a bounce."""
        before = self.impulse
        self.impulse = None
        t1, p1 = self.trajectory[-1]
        jump = ((p-before.at(t))-(p1-before.at(t1)))/(t-t1)
        norm = jump@jump
        g = self.gravity
        if norm < 1 or jump@g >= 0:
            return False
        hit = t1-float((p1-before.at(t1))@jump/norm)
        if not before.time-.017 <= hit <= t1+.017:
            return False
        incoming = before.velocity + (hit-before.time)*g
        if incoming@g <= 0 or (incoming+jump)@g >= 0:
            return False
        observed = before.at(hit)
        if self.contact is None or np.linalg.norm(observed-self.contact) > 3*self.radius:
            self.contact = observed
        else:
            self.contact += .35*(observed-self.contact)
        self.contacts += 1
        self.last_hit = hit
        self.on_contact(incoming, jump)
        return True

    def on_contact(self, incoming, jump):
        """Optional learner update from a confirmed reversal."""

    def observe(self, t, detection):
        if not math.isfinite(t):
            raise ValueError("Invalid sample time")
        if self.trajectory:
            gap = t-self.trajectory[-1][0]
            if gap <= 0:
                raise ValueError("Timestamps must increase")
            if gap > .11:
                self.break_track()
        if detection is None:
            return None
        x, y, r = detection
        if not np.isfinite([x,y,r]).all() or r <= 0:
            raise ValueError("Invalid detection")
        point = np.array([x,y], dtype=float)
        if self.radius and (r/self.radius > 1.8 or r/self.radius < .55):
            self.break_track()
        self.radius = float(r if self.radius is None else .8*self.radius+.2*r)
        if self.impulse:
            self.reversal(t, point)
        elif self.arc and self.gravity is not None:
            residual = point-self.arc.at(t)
            down = self.gravity/np.linalg.norm(self.gravity)
            if (self.arc.velocity@down > 0 and residual@down < -.55*self.radius):
                self.impulse = self.arc
                self.trajectory.clear()
        self.trajectory.append((float(t), point))
        self.learn_gravity()
        if len(self.trajectory) >= 2:
            a = self.gravity if self.gravity is not None else np.zeros(2)
            self.arc = fit(self.trajectory, a)
        else:
            self.arc = None
        return self.estimate()


class Rebound(View):
    """Predict one local reversal using previous measured changes of velocity."""
    def __init__(self, learn=True):
        super().__init__()
        self.response = None
        self.learn = learn

    def on_contact(self, incoming, jump):
        if self.learn:
            down = self.gravity / np.linalg.norm(self.gravity)
            response = jump / (incoming @ down)
            if 1 < -response @ down < 4:
                self.response = (response if self.response is None else
                                 .5 * (self.response + response))

    def predict(self, timestamp):
        free = super().predict(timestamp)
        state = self.estimate()
        if free is None or state is None:
            return free
        h, v, dt = state
        remaining = timestamp-self.arc.time-dt
        if remaining <= 0 or h < -.015 or v >= 0:
            return free
        down = self.gravity / np.linalg.norm(self.gravity)
        speed = (self.arc.velocity + dt*self.gravity) @ down
        response = -1.8*down if self.response is None else self.response
        return free + remaining * speed * response

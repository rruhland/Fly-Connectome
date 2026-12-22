"""Timestamped optical front end for the table-trained joint inverse."""
from collections import deque

import numpy as np


class Exchange:
    """60 Hz motor clock, 30 Hz exchanges and asynchronous real exposures."""
    def __init__(self, motor):
        self.motor = motor
        self.tick = 0
        self.stop = None
        self.exposure = None
        self.reading = self.previous = None

    def step(self, x, q, stamp):
        t = self.tick
        self.tick += 1
        if x is not None:
            if t%2 or not t or stamp is None or not np.isfinite(stamp) or stamp > t/60:
                raise ValueError("Unexpected optical delivery")
            if self.exposure is not None and stamp <= self.exposure:
                raise ValueError("Exposure already consumed")
            self.exposure = stamp
        # At 20 Hz, an 83 ms exposure can reach age 133 ms before replacement.
        if self.exposure is not None and t/60-self.exposure > .15:
            if self.stop is None:
                self.stop = t
        if self.stop is not None:
            return np.zeros(5)
        if t%2:
            self.reading = q.copy()
            return np.zeros(5)
        if t and self.motor(x, self.previous).any():
            raise ValueError("Unexpected intermediate action")
        self.previous = self.reading if t else q.copy()
        return self.motor(None,self.previous)


class Timed:
    """Update once per observed position. All stamps use seconds since tick zero."""
    def __init__(self):
        self.samples = deque(maxlen=6)
        self.received = None
        self.stamp = None
        self.gravity = -9.81
        self.precision = 1.
        self.count = 0

    def update(self, tick, x, plane):
        if x is None:
            return None
        # The wrapper delivers optics on the intermediate internal step.
        if self.stamp is None or self.stamp > (tick+1)/60+1.e-9:
            raise ValueError("Missing or future exposure time")
        t = self.stamp
        if self.received is not None and t <= self.received:
            return None
        self.received = t
        self.count += 1
        p = np.asarray(x[:3],float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Invalid ball position")
        if self.samples:
            t1,p1 = self.samples[-1]
            if t-t1 > .11:
                self.samples.clear()
            elif len(self.samples)>=2:
                t0,p0 = self.samples[-2]
                v = (p[2]-p1[2])/(t-t1)
                old = (p1[2]-p0[2])/(t1-t0)
                if v-old > .5:
                    self.samples.clear()
        self.samples.append((t,p.copy()))
        if len(self.samples)<3:
            return None
        times,points = zip(*self.samples)
        dt = np.asarray(times)-t
        design = np.column_stack((np.ones(len(dt)),dt))
        y = np.array(points)
        if len(dt)>=4:
            # Partial out the unknown position and velocity before fitting
            # vertical acceleration, following the CL667 curvature contrast.
            a = .5*dt**2
            w = a-design@np.linalg.lstsq(design,a,rcond=None)[0]
            amount = w@w
            measured = w@y[:,2]/amount
            if -15 < measured < -5:
                weight = amount/.004**2
                self.gravity += (measured-self.gravity)*weight/(self.precision+weight)
                self.precision = min(20.,self.precision+weight)
        a = np.array([0.,0.,self.gravity])
        pos,vel = np.linalg.lstsq(design,y-.5*dt[:,None]**2*a,rcond=None)[0]
        disc = vel[2]**2-2*self.gravity*(pos[2]-plane)
        if disc <= 0:
            return None
        remaining = (-vel[2]-np.sqrt(disc))/self.gravity
        deadline = 60*(t+remaining)
        if not 0 < remaining <= .8 or deadline<tick-2:
            return None
        return deadline,(pos+remaining*vel)[:2],vel+remaining*a

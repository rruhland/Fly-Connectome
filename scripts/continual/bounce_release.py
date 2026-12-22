"""Test for a near-vertical descent in the fixed camera using a surveyed lens."""
import numpy as np

from .bounce_wrist import centroid


class Descent:
    def __init__(self,lens,center):
        self.lens = lens
        self.center = np.array(center)
        self.last = None

    def observe(self,t,mark):
        old = self.last
        self.last = None
        if mark is None:
            return False
        lens = self.lens
        ray = lens.ray(centroid(lens,mark))
        # Closest approach to the vertical above the initial blade center.
        lateral = ray[:2]
        if lateral@lateral < .20:
            return False
        r = (self.center-lens.origin)[:2] @ lateral/(lateral@lateral)
        offset = lens.origin + r*ray-self.center
        z = r*(lens.rotation[2]@ray)
        if z <= .04 or np.linalg.norm(offset[:2]) > .05 or not .045 < offset[2] < .45:
            return False
        radius = .020*lens.focal*np.sqrt(r/z)/np.sqrt(z*z-.020**2)
        if not .68 < mark[2]/radius < 1.32:
            return False
        self.last = t,np.array(mark),offset
        if old is None or not .02 <= t-old[0] <= .075:
            return False
        motion = np.linalg.norm(np.subtract(old[1][:2],mark[:2]))
        velocity = (offset-old[2])/(t-old[0])
        return bool(motion >= .30*old[1][2] and -3.5 < velocity[2] < -.22
                    and np.linalg.norm(velocity[:2]) < .65)

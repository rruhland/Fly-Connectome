"""Schedule an acknowledged wrist lift on a measured outbound flight."""
from math import sqrt

import numpy as np


class ReturnCue:
    """Allow one bounded reuse per observed fall and rise, never a timed loop."""
    def __init__(self):
        self.falling = None
        self.last = None
        self.used = []

    def apply(self,action,samples,marks,center,blade,now,active,stride,lift):
        if active is None or len(samples)<2 or len(samples)!=len(marks):
            return action
        a,b = samples[-2:]
        if b["stamp"]==self.last:
            return action
        self.last = b["stamp"]
        dt = b["stamp"]-a["stamp"]
        age = now-b["stamp"]
        if (not .015<=dt<=.075 or not 0<=age<=.065 or a["sampled"]<active
                or b["sampled"]>now or a["point"] is None or b["point"] is None):
            return action
        left,right = (m[1] for m in marks[-2:])
        if left is None or right is None or not (.55*left[2]<right[2]<1.8*left[2]):
            return action
        dz = b["point"][2]-a["point"][2]
        if dz<-.012:
            self.falling = self.last
            return action
        if (self.falling is None or self.last-self.falling>.18 or dz<.009 or
                now-active<.083 or lift>=0.):
            return action
        # Velocity at the later sighting, then time to the starting plane.
        v = dz/dt-4.905*dt
        h = b["point"][2]-center[2]
        if not (.015<h<.30 and -.1<v<2.6):
            return action
        flight = (sqrt(v*v+19.62*h)+v)/9.81
        lead = flight-age-1.25*min(dt,.05)
        u = right[0]+(right[0]-left[0])*flight/dt
        if (not .005<lead<=.155 or abs(right[0]-blade[0])>.80*blade[2]
                or abs(u-blade[0])>.95*blade[2]):
            return action
        self.falling = None
        # Retain stronger learner commands. Only the previously issued wrist
        # increment is eligible, within the ordinary subsequent-step limit.
        step = max(lift,-.8,-np.deg2rad(1.75)/stride[3])
        if action[3]<=step:
            return action
        out = action.copy()
        out[3] = step
        self.used.append([round(1000*(now-active)),round(1000*lead)])
        return out

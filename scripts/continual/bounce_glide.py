"""Smooth direct pitch increments from actual goals and observed descent."""
import numpy as np

from .bounce_damping import Damping


def falling(samples,marks,now,width):
    """Require measured approach to the moving blade in adjacent exposures."""
    if len(samples)<2 or len(samples)!=len(marks):
        return False
    a,b = samples[-2:]
    if (a["point"] is None or b["point"] is None or not .015<b["stamp"]-a["stamp"]<.085
            or not b["stamp"]<=b["sampled"]<=now or now-b["stamp"]>.060):
        return False
    (start,p,_),(end,q,_) = marks[-2:]
    if any(x is None for x in (start,end,p,q)):
        return False
    r = p[2]
    return (9<r<55 and .66*r<q[2]<1.42*r and abs(q[0]-end[0])<.7*width and
            abs(q[0]-p[0])<r and q[1]-p[1]>.35*r and
            (start[1]-p[1])-(end[1]-q[1])>.35*r and end[1]-q[1]>2.35*r)


class Glide(Damping):
    """One small continuation per sighting. Limit the first opposing step.

    Never store an unissued increment. Use actual offsets from the owner so
    a stop, an optical hold or a clipped target cannot queue a later strike.
    """
    profile = "glide1"

    def __init__(self,*,carry=True,brake=True):
        super().__init__()
        self.carry = carry
        self.brake = brake
        self.used = None
        self.extensions = []
        self.reversals = []

    def shape(self,step,offset,vertical,samples,marks,width,now,active):
        if self.previous is None:
            return step
        previous = offset-self.previous
        out = step.copy()
        if self.brake:
            opposing = (previous*step<0.) & (abs(previous)>=np.deg2rad(.26))
            limit = np.deg2rad(.34)
            if np.any(opposing & (abs(step)>limit)):
                out[opposing] = np.clip(step[opposing],-limit,limit)
                self.reversals.append(now)
        if (not self.carry or not 0.<now-active<.100 or not samples
                or self.used==samples[-1]["stamp"] or samples[-1]["sampled"]<active
                or not falling(samples,marks,now,width)):
            return out
        self.used = samples[-1]["stamp"]
        # Only an already lifting axis, never against a requested brake.
        up = (previous<0.) & (step<=0.) & (vertical<0.)
        tail = np.maximum(.5*previous,-np.deg2rad(.68))
        if np.any(up & (tail<out)):
            out[up] = np.minimum(out[up],tail[up])
            self.extensions.append(now)
        return out

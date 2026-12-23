"""Condition CL694's axial effect on a visible separation and return."""
import math

import numpy as np


class RiseDrive:
    """Close the loop on the observed rise above the moving paddle.

    A flight needs a near-face trough, simultaneous upward image motion
    and separation, and then an observed descent. Do not infer a contact,
    use the hidden flight model, or count an occlusion as a short bounce.
    """

    def __init__(self,target):
        self.target = target
        self.events = []
        self.clear()

    def clear(self):
        self.low = self.high = self.last = None
        self.falling = False
        self.gain = 1.

    def observe(self,t,marks,radius,width):
        face,ball,_ = marks
        if (face is None or ball is None or radius is None or not .66*radius<ball[2]<1.36*radius
                or abs(ball[0]-face[0])>.72*width):
            self.clear()
            return
        gap = (face[1]-ball[1])*.020/radius
        previous = self.last
        if previous is None or not .015<t-previous[0]<.085:
            self.clear()
            self.last = t,gap,ball[1]
            return
        self.last = t,gap,ball[1]
        rise = (previous[2]-ball[1])*.020/radius
        change = gap-previous[1]
        if rise<-.004 and change<-.004:
            if self.high is not None and self.high-self.low>=.010:
                height = self.high-self.low
                # Compare square roots because launch speed scales with
                # sqrt(rise). Adapt around the acquired effect, never compound.
                self.gain = max(.75,min(1.5,1.+.8*(1.-math.sqrt(height/self.target))))
                self.events.append([t,round(height*1000,2),round(self.gain,5)])
            self.high = None
            self.low = gap if .008<gap<.060 else None
            self.falling = bool(self.events)
        elif rise>.004 and change>.004:
            self.falling = False
            if self.low is not None:
                self.high = max(gap,self.high or gap)
        else:
            self.falling = False
            if self.high is not None:
                self.high = max(self.high,gap)

    def apply(self,now,action):
        """Change only a current upward proposal on an observed return."""
        recent = self.last is not None and 0<=now-self.last[0]<=.065
        if not recent or not self.falling or self.gain==1.:
            return action
        out = action.copy()
        out[1:4] += (self.gain-1.)*np.minimum(action[1:4],0.)
        return out


class Unload:
    """Relax a raised reference when the ball travels with the paddle.

    Use two actual paired observations, each on a different exposure.
    An ordinary free-flight descent and a single near miss are insufficient.
    Keep the optical hold in charge if both views lose the ball.
    """
    def __init__(self):
        self.near = None
        self.engaged = False
        self.changes = []

    def observe(self,t,marks,radius,width):
        face,ball,_ = marks
        if (face is None or ball is None or radius is None
                or abs(ball[0]-face[0])>.75*width or not .66*radius<ball[2]<1.42*radius):
            self.near = None
            return
        gap = (face[1]-ball[1])*.020/radius-.026
        if gap>.023:
            self.engaged = False
        previous = self.near
        self.near = None
        if -.012<=gap<=.015:
            count = 1
            if previous and .015<t-previous[0]<.085 and abs(previous[1]-gap)<.011:
                count = previous[2]+1
            self.near = t,gap,count

    def apply(self,now,active,offset,measured,vertical):
        if (not self.engaged and self.near and self.near[2]>=2 and
                0<=now-self.near[0]<.065 and now-active>.14 and
                measured@vertical>.008 and offset[1:4]@vertical>.010):
            self.engaged = True
            self.changes.append(now)
        if not self.engaged:
            return None
        # Unwind pitch and any accumulated pan/roll drift together. Each
        # correction is toward the starting target, with no timed backswing.
        correction = np.where(abs(offset)<np.deg2rad(.16),-offset,-.32*offset)
        return np.clip(correction,-np.deg2rad(.68),np.deg2rad(.68))

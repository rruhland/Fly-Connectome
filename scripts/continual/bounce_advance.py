"""Estimate a first lift increment from the learner's pitch response models."""
import numpy as np

from .bounce_pitch import PITCH


def allowance(window,mode="carry"):
    """Dead travel plus one interval of motion from rest, in radians.

    A stopped hypothesis contributes zero. Approximate acceleration with
    a linear ramp until the speed limit. Only completed feedback can
    influence the distribution on the first decision.
    """
    speed = window.speed
    ramp = np.minimum(1/30,speed/window.accel)
    distance = window.accel*ramp**2/2+speed*(1/30-ramp)
    step = np.where(speed>0,window.slack+distance,0.)
    if mode=="brake":
        # Reserve the stopping distance at the end of the interval.
        step += window.accel*ramp**2/2
        mode = "carry"
    return np.radians((window.response_weights(mode)*step).sum(axis=0))


def opening_ticks(models,interval=1/30):
    """Smallest whole-count target covering one response interval in each fit.

    For a ramp to speed v, distance travelled plus braking distance at
    time t is t*min(v,a*t). Add dead travel separately for each model.
    The columns are deg/s, deg/s², extra ms and degrees of dead travel.
    """
    models = np.asarray(models,float)
    if (models.ndim!=2 or models.shape[1]!=4 or not len(models) or
            not np.isfinite(models).all() or np.any(models<0) or
            not np.isfinite(interval) or interval<=0):
        raise ValueError("Expected fitted wrist models and a positive interval")
    speed,accel,_,gap = models.T
    reachable = np.minimum(speed,accel*interval)
    needed = np.where(reachable>0,gap+reachable*interval,0.)
    return int(np.ceil(needed.max()*4095/360))


class Advance:
    """Move some lift into the first stroke and discount it on the next write."""
    def __init__(self,project,window,mode="relative",*,ticks=None,previous=None):
        self.previous = previous
        self.following = None
        self.ticks = ticks
        self.project = project
        self.window = window
        self.mode = mode
        self.before = self.extra = self.paid = None
        self.steps = 0

    def __call__(self,action,offset,stride,weight):
        proposed = self.project(action,offset,stride,weight)
        self.steps += 1
        graded = self.mode=="graded"
        if self.steps==1 and (weight==0. or graded and weight<1.) and np.any(action):
            self.before = offset[PITCH]+stride[PITCH]*proposed[PITCH]
            source = self.mode if self.mode in ("local","rotated","brake") else "carry"
            lift = allowance(self.window,source)
            if self.mode=="fixed":
                lift[:] = np.deg2rad(.8)
            if self.mode=="maximum" or graded:
                lift[:] = np.minimum(np.deg2rad(1.75),.8*stride[PITCH])
                if graded:
                    lift *= 1.-weight
            if self.ticks is not None:
                lift[:] = np.minimum(self.ticks*2*np.pi/4095,
                                     np.minimum(np.deg2rad(1.75),.8*stride[PITCH]))
            if self.mode!="all":
                lift[:2] = 0.
            # Apply only on axes that increase height with a negative step.
            use = (lift>0.) & (self.window.vertical<0.)
            if self.mode=="upward":
                use &= proposed[PITCH]<0.
            if self.mode=="predict" and proposed[3]>=0.:
                # Without a current lift require an earlier second-step
                # request large enough to cancel the proposed downswing.
                available = 0. if self.previous is None else self.previous
                lift[2] = min(lift[2],max(0.,available-proposed[3]*stride[3]))
                use[2] &= lift[2]>0.
            desired = -lift/stride[PITCH]
            out = proposed.copy()
            out[PITCH] = np.where(use,np.minimum(desired,proposed[PITCH]),proposed[PITCH])
            self.extra = (proposed[PITCH]-out[PITCH])*stride[PITCH]
            return out
        if self.steps==2 and self.mode=="predict":
            self.following = max(0.,-proposed[3]*stride[3])
        if self.steps==2 and self.extra is not None and self.mode!="keep":
            # The readback is the actual rounded goal. Never pay for a clipped
            # or rejected increment, or reverse a subsequent upward command.
            issued = np.clip(self.before-offset[PITCH],0.,self.extra)
            self.paid = np.minimum(issued,np.maximum(0.,-proposed[PITCH]*stride[PITCH]))
            out = proposed.copy()
            out[PITCH] += self.paid/stride[PITCH]
            return out
        return proposed

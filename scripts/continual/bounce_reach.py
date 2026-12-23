"""Offline comparison of shifting the pitch origin during a drop."""
import numpy as np

from .bounce_pitch import PITCH
from .bounce_sideways import Sideways


def shift(angle,variant):
    """Distribute the proposed pitch across parallel axes, in radians."""
    amount = np.clip(angle/3.,-np.deg2rad(1.),np.deg2rad(1.))
    if variant=="fixed":
        amount = np.deg2rad(1.)
    elif variant=="inverted":
        amount = -amount
    elif variant=="slide":
        # Opposing shoulder and wrist rotations preserve the face angle.
        # Their vertical lever arms are nearly equal in the desk pose.
        return amount*np.array([-1.,0.,1.])
    elif variant=="positive":
        amount = max(amount,0.)
    elif variant!="relative":
        raise ValueError("Unknown pitch experiment")
    return np.full(3,amount)


def opening(travel,variant):
    """Pitch origin in radians from observed early lift in degrees."""
    if variant=="fixed":
        return np.full(3,np.deg2rad(1.))
    value = np.clip(-np.sum(travel)/3.,0.,1.)
    if variant=="inverted":
        value *= -1
    elif variant=="half":
        value *= .5
    elif variant=="local":
        return np.deg2rad(np.clip(-np.asarray(travel),0.,1.))
    elif variant!="relative":
        raise ValueError("Unknown opening experiment")
    return np.full(3,np.deg2rad(value))


def in_window(dt):
    return .115<=dt<=.160


def replay(record):
    """Inspect the encoder cue only. Do not synthesize unobserved motor feedback."""
    active = record["active"]
    if active is None:
        return None
    start = None
    for row in record["exchanges"]:
        now = row["sampled"]
        if now<active:
            continue
        q = np.asarray(row["q"][PITCH],float)
        if start is None:
            start,origin = now,q
        if in_window(now-start):
            return dict(time=now,travel=np.degrees(q-origin).tolist())
    return None


class Origin:
    """Translate once, leaving later lift increments to the original projection.

    The bias is a local coordinate change, never an acknowledgement. The
    outer controller still applies step limits, equilibrium trim and bounds.
    Only the issued, rounded references are used as learner labels.
    """
    def __init__(self,projection,clock,room,variant):
        self.original,self.clock = projection,clock
        self.room,self.variant = room,variant
        self.start = self.reading = None
        self.bias = np.zeros(3)

    def observe(self,q):
        return self.room.observe(q)+np.maximum(self.bias,0.)

    def __call__(self,action,offset,stride,weight):
        now = self.clock()
        if self.start is None:
            self.start = now
        origin = offset.copy()
        origin[PITCH] -= self.bias
        out = self.original(action,origin,stride,weight)
        if self.reading is not None:
            return out
        change = self.proposal(now)
        if change is None:
            return out
        self.bias = change
        result = out.copy()
        result[PITCH] += change/stride[PITCH]
        return result


class Reach(Origin):
    """Use the transverse camera signal resolved along the pitch axis."""
    def __init__(self,projection,samples,marks,outlines,log,clock,room,variant):
        super().__init__(projection,clock,room,variant)
        self.camera = Sideways(None,samples,marks,outlines,log,clock,"pitch")

    def proposal(self,now):
        if .145<now-self.start<.43:
            self.camera.start = self.start
            self.camera.update(now)
            self.reading = self.camera.reading
            if self.reading is not None:
                return shift(self.camera.correction[1],self.variant)
        return None


class Opening(Origin):
    """Use one early encoder measurement during first-stroke recovery."""
    def __init__(self,projection,clock,window,room,variant):
        super().__init__(projection,clock,room,variant)
        self.window = window

    def proposal(self,now):
        if not in_window(now-self.start):
            return None
        travel = self.window.measured
        self.reading = dict(time=now,travel=travel.tolist())
        return opening(travel,self.variant)

"""CL2001. Public Ready retrieval and latched direction for a learned motor."""
from dataclasses import replace
from math import cos, sin

import cv2
import numpy as np

from . import descent_reference as gravity, descent_reference_pixels as color
from . import ready_orientation, edge_return_session as motor, support_arc_feedback

MODES = ("zero","level","prior","live","rotated")


def background(image):
    """Low-resolution upper image, well outside the stationary blade."""
    if image is None or image.shape!=(480,640,3) or image.dtype!=np.uint8:
        return None
    gray = cv2.cvtColor(image[:224],cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray,(80,28),interpolation=cv2.INTER_AREA).astype(float)
    contrast = small.std()
    if contrast<5.:
        return None
    return (small-small.mean())/contrast


class Visits:
    """Separate gravity histories for visually distinct stationary views."""
    def __init__(self):
        self.scenes = []

    def find(self,clip):
        descriptor = background(clip.reference)
        if descriptor is not None:
            gaps = [(float(np.mean((old-descriptor)**2)),i)
                    for i,(old,_) in enumerate(self.scenes)]
            if gaps:
                error,i = min(gaps)
                if error<.065:
                    return self.scenes[i][1],i
        memory = gravity.Memory()
        if descriptor is not None:
            self.scenes.append((descriptor,memory))
            return memory,len(self.scenes)-1
        return memory,None


class Screen(motor.Screen):
    """Measure vertical speed in the same fixed camera as lateral speed."""
    def __init__(self):
        super().__init__()
        self.down = 0.
        self.last = None

    def read(self,frames,blade,accepted,now):
        cue,fresh = super().read(frames,blade,accepted,now)
        if blade is not None and self.previous is not None and self.previous[0]==accepted:
            sample = next((f for f in reversed(frames) if f.stamp==accepted and
                           f.ball is not None and f.face is not None),None)
            if sample:
                y = sample.ball[1]*.076/blade[2]
                if self.fresh and self.last and .010<=accepted-self.last[0]<=.10:
                    self.down = (y-self.last[1])/(accepted-self.last[0])
                self.last = accepted,y
        return cue,fresh


class Session(motor.Session):
    """Receive a new batch via vision.images, then predict and accept as in CL1992."""
    def __init__(self,weights,parameters,state,visits,mode):
        if mode not in MODES:
            raise ValueError("Unknown observation")
        super().__init__(weights,parameters,state)
        self.vision = support_arc_feedback.Vision("arc")
        self.screen = Screen()
        self.visits,self.mode = visits,mode
        self.clip = color.Clip()
        self.gravity = None
        self.slot = None
        self.decision = None
        self.prior = None
        self.roll = None
        self.signal = "missing"
        self.learned = 0

    def initial(self,obs):
        self.gravity,self.slot = self.visits.find(self.clip)
        self.prior = self.gravity.begin(self.clip)
        self.learned = len(self.gravity.axes)
        candidate = ready_orientation.MISSING
        if self.mode=="level":
            batch = self.vision.images
            if batch:
                candidate = ready_orientation.from_empty(batch.empty_side,obs.blade,obs.time)
                if candidate.present:
                    self.signal = "level"
        elif self.mode!="zero" and self.prior.present:
            self.roll = gravity.combine(self.gravity.axes)
            self.signal = "prior"
            candidate = self.prior
        return candidate

    def predict(self,obs):
        self.clip.read(obs.time,obs.blade,obs.frames,self.vision.images)
        return super().predict(obs)

    def latch(self):
        if self.mode in ("live","rotated") and not self.orientation.present and self.clip.mark:
            m = self.clip.mark
            fall = gravity.observed(self.clip.rows,m.center,m.normal)[0]
            if fall:
                self.roll = fall.axis
                v = gravity.tilt(m.normal,self.roll)
                if v.present:
                    scale = np.deg2rad(3.)
                    shrink = scale**2/(scale**2+v.sigma**2)
                    self.orientation = replace(v,tilt=float(v.tilt*shrink))
                    self.signal = "provisional"
        self.decision = self.when

    def infer(self,ref,rate,q,dq,cue):
        if self.decision is None:
            self.latch()
        if self.mode!="rotated" or not self.roll:
            return super().infer(ref,rate,q,dq,cue)
        alpha = self.roll.roll
        x = cos(alpha)*cue.lateral+sin(alpha)*cue.height
        raw = self.screen.speed
        self.screen.speed = cos(alpha)*raw-sin(alpha)*self.screen.down
        try:
            return super().infer(ref,rate,q,dq,replace(cue,lateral=x))
        finally:
            self.screen.speed = raw

    def finish(self):
        return self.gravity.finish()

"""CL2012. Transfer gravity between idle images and reread after the visible low."""
from dataclasses import replace
from math import hypot, radians

from . import roll_desk as optical, roll_return as previous

gravity = previous.gravity
MISSING = previous.ready_orientation.MISSING
MODES = ("live","carry","latest","current","frozen","short")


class Library:
    """Keep individual completed lessons. Reuse the latest compatible one."""

    def __init__(self, mode):
        if mode not in MODES[1:]:
            raise ValueError(mode)
        self.mode = mode
        self.lessons = []

    def recall(self, view):
        if view is not None:
            for j,(old,axis) in enumerate(reversed(self.lessons)):
                delta = optical.registration(old,view)
                if delta is not None:
                    return gravity.Axis(axis.roll+delta,hypot(axis.sigma,.015),axis.parts),j
        return None,None

    def remember(self, view, axis):
        if axis is None or view is None or self.mode in ("current","frozen"):
            return
        if self.mode=="latest":
            self.lessons.clear()
        self.lessons.append((view,axis))


def revise(normal, axis, prior):
    """Use the newly confirmed reading. Keep the prior when evidence is weak."""
    if prior is not None and abs(prior.roll-axis.roll)<2.5*hypot(prior.sigma,axis.sigma):
        axis = gravity.combine((prior,axis))
    value = gravity.tilt(normal,axis)
    if value.present and prior is None:
        variance = radians(3.)**2
        value = replace(value,tilt=value.tilt*variance/(variance+value.sigma**2))
    return axis,value


class Session(previous.Session):
    """Only the gravity channel can change. No change to cue or motor bounds."""

    def __init__(self, weights, parameters, state, library):
        super().__init__(weights,parameters,state,library,"live")
        self.view = self.registered = None
        self.first = self.initial_signal = None
        self.refined = None
        self.drop = None
        self.last_n = 0
        self.source = None
        self.short = library.mode=="short"

    def initial(self,obs):
        self.view = optical.features(self.clip.reference)
        self.registered,self.slot = self.visits.recall(self.view)
        self.learned = len(self.visits.lessons)
        self.roll = self.registered
        self.prior = gravity.tilt(self.clip.mark.normal,self.roll) if self.clip.mark else MISSING
        if self.prior.present:
            self.signal = "registered"
        return self.prior

    def latch(self):
        if self.short:
            self.decision = self.when
        else:
            super().latch()
        self.first,self.initial_signal = self.orientation,self.signal

    def lesson(self):
        mark = self.clip.mark
        if not mark:
            return None,None
        if self.short:
            if self.decision is None:
                return None,None
            rows = [p for p in self.clip.rows if p.read>=self.decision-.100]
        else:
            rows = self.clip.rows
            ordinary = gravity.lesson(*gravity.observed(rows,mark.center,mark.normal)[:3])
            if ordinary:
                return ordinary,"ordinary"
        value = optical.observed_axis(rows,mark.center)
        return value,"interior" if value else None

    def infer(self,ref,rate,q,dq,cue):
        if self.decision is None:
            self.latch()
        elif self.refined is None and len(self.clip.rows)>self.last_n:
            update,source = self.lesson()
            if update is not None:
                axis,value = revise(self.clip.mark.normal,update,self.registered)
                if value.present:
                    self.roll,self.orientation = axis,value
                    self.refined,self.signal = self.when,source
        self.last_n = len(self.clip.rows)
        return super().infer(ref,rate,q,dq,cue)

    def finish(self):
        update,self.source = self.lesson()
        self.visits.remember(self.view,update)
        return update

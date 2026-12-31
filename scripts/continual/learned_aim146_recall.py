"""A public test for a change in the inferred effect of the blade."""
from collections import deque
from math import isfinite

from .learned_aim146 import Memory, triple


class Slot(Memory):
    """A newly selected slot learns from the last confirmed external request."""
    previous = None

    def propose(self):
        return super().propose() if self.previous is None else self.previous

    def accept(self,flow,measured,reference):
        self.previous = reference
        try:
            return self.receive(flow,measured,reference)
        finally:
            self.previous = None


class Archive:
    def __init__(self,slope,aim,rms,clear=False):
        self.args = slope,aim
        self.band = 4.*rms
        if not (isfinite(self.band) and .0 < self.band <= .5):
            raise ValueError("invalid optical uncertainty")
        self.clear = clear
        self.records = deque(maxlen=4)
        self._new()
        self.event = ""

    def _new(self):
        self.records.append((Slot(*self.args),deque(maxlen=3)))

    def propose(self):
        return self.records[-1][0].propose()

    def receive(self,flow,measured,reference):
        reference = triple(reference,16)
        measured = triple(measured,34)
        if reference != self.propose():
            raise ValueError("required reference not observed")
        self.event = ""
        if flow is None:
            return False
        if not (abs(flow.after) <= .5 and flow.count >= 2):
            raise ValueError("bad optical estimate")
        residual = flow.after-self.args[0]*sum(measured)/3.
        def distance(slot):
            q = slot[1]
            return abs(residual-sum(q)/len(q)) if q else 0.
        if distance(self.records[-1]) > self.band:
            nearest = min(self.records,key=distance)
            if self.clear or distance(nearest)>self.band:
                if self.clear:
                    self.records.clear()
                self._new()
                self.event = "new"
            else:
                self.records.remove(nearest)
                self.records.append(nearest)
                self.event = "recalled"
        slot,observed = self.records[-1]
        learned = slot.accept(flow,measured,reference)
        observed.append(residual)
        return learned

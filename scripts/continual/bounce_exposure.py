"""Causal desk timing from measured inter-frame intervals."""
from .bounce_time import Clock


class ExposureClock(Clock):
    """Include a fraction of the shutter period in the existing projection.

    Keep the actual observation, availability timestamp and expiry. Never
    advance a held, isolated or post-reversal sample. Do not cross a frame
    gap and never project beyond the existing 90 ms clock horizon.
    """
    def __init__(self,fraction=.45):
        super().__init__()
        if not 0.<=fraction<=1.:
            raise ValueError("Expected a fraction of a camera period")
        self.fraction = fraction

    def read(self,t,project):
        if project and len(self.samples)>=2:
            (before,start),(stamp,end) = list(self.samples)[-2:]
            dt = stamp-before
            if .015<=dt<=.065 and 0<=t-stamp<.089 and end[2]<start[2]-.004:
                t = min(stamp+.089,t+self.fraction*dt)
        return super().read(t,project)

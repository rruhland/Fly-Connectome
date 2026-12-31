"""Optical observations for a new simulated skill. No simulator or device."""
from math import isfinite


class Turn:
    """A falling observation and an upturn, independent of time since release.

    Does not certify contact, identity or clearance. Reversing a held ball
    by hand can also satisfy this condition.
    """
    def __init__(self):
        self.down=None
        self.latest=None

    def read(self,t,h,v,dt):
        if not all(map(isfinite,(t,h,v,dt))) or (self.latest is not None and t<=self.latest):
            return False
        self.latest=t
        if not .010<=dt<=.100:
            self.down=None
            return False
        if v<-.52:
            self.down=t
        return (self.down is not None and 0.<t-self.down<=.14 and
                v>.18 and v*dt>.005 and -.005<h-v*dt<.095 and .018<h<.195)

"""CL2117. Transfer the acquired two-sided drive to supported low approaches."""
import numpy as np

from . import rally_action91_live as wide

K = wide.motor.K
TABLE = .76


class Low:
    """Use the first K old commands. Decide once on the next public observation."""

    def __init__(self, skill, limits, forecast, previous, last):
        self.reader = wide.Wide(skill, limits, forecast, previous, last)
        self.use = None
        self.height = None

    def step(self, x, q, ref, original):
        if self.use is False or len(self.reader.stroke.frames) >= 46:
            return original
        u = self.reader.step(x, q, ref, original)
        if self.use is None and self.reader.use is not None:
            # No extrapolation through the table at the public reference plane.
            self.height = float(self.reader.stroke.reads[0][1][1])
            self.use = bool(self.reader.use and self.height >= TABLE)
        return u if self.use else original


def extend(base):
    """Wrap CL2095 or a compatible controller. Reuse its frozen wide skill."""

    class Controller(base):
        def point(self):
            super().point()
            self.active_low = None

        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            self.active_low = None
            if self.branch == "low":
                self.active_low = Low(self.wide_skill, self.limits, f, self.previous_q, self.previous)

        def step(self, receipt, x, q, ref, view):
            u = super().step(receipt, x, q, ref, view)
            if self.ordinary.recovering:
                self.active_low = None
            if self.active_low is None:
                return u
            u = self.active_low.step(x, q, ref, u)
            self.previous = np.array(u[:5])
            return u

    return Controller

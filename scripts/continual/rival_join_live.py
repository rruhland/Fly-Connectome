"""CL2021. Continuous joint response to approach timing and a second public estimate."""
import numpy as np

from . import rival_cushion_sustain as support, rival_window_player as inner, rival_share as optics


class Controller(support.Controller):
    def __init__(self, ordinary, models, optical, strike):
        super().__init__(ordinary, models, optical)
        self.strike = strike
        self.pending = None

    def point(self):
        super().point()
        self.pending = None

    def cue(self, t, ref, f):
        super().cue(t, ref, f)
        self.pending = None
        if not optics.motor.candidate(self.branch, self.move.trigger):
            return
        if inner.live.active(f):
            if f[0] != 0.:
                inner.change(self, f, self.strike)
        else:
            self.pending = (np.array(f), np.array(self.packet))

    def command(self, t, u):
        if self.pending is not None and t-self.finish == optics.K:
            f, packet = self.pending
            self.pending = None
            fresh = optics.update(f, packet, self.packet, 1., "unit")
            models = self.models, (self.practice, self.mode)
            tape = self.move.drive
            self.move.drive = optics.answer(f, fresh, models, self.limits, self.current, tape)
            self.current["fourth"] = bool(not np.array_equal(tape, self.move.drive))
        return super().command(t, u)

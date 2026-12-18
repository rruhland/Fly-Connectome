"""CL454. Update the body schema once, preserving all other learner state."""
from .effect_mount import Monitor
from .mount_view import Survey


class Apply(Monitor):
    direction = 1.

    def update(self,observed):
        first = self.signal is None
        super().update(observed)
        if first and self.signal and self.signal['degrees'] is not None:
            previous = self.ref
            self.arm = Survey(self.arm,self.direction*self.signal['degrees'])
            self.begin(self.rest)
            self.ref = previous


class Reverse(Apply):
    direction = -1.

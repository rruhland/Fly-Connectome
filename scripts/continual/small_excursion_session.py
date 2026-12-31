"""CL2002. One optional update from six completed active movements."""
import numpy as np

from . import edge_return_session as earlier
from . import small_excursion_motor as motor


class Session(earlier.Session):
    """Keep CL1992 lateral feedback and all receipt and expiry checks.

    Supply either fixed weights or the unconditional weights and the learned
    moving predictor. Never infer a response from unacknowledged requests.
    """
    def __init__(self, weights, steering, *, empty=None, updating=None):
        super().__init__(weights, steering, [.65, 0., 0., 0.], empty=empty)
        self.updating = updating
        self.active_reads = 0
        self.history = []
        self.changed = False

    def infer(self, ref, rate, q, dq, cue):
        if self.updating is not None and 0 < self.active_reads <= motor.EARLY:
            self.history.append((q.copy(), ref.copy()))
            if self.active_reads == motor.EARLY:
                observed, issued = np.asarray(self.history).transpose(1, 0, 2)
                self.weights = self.updating.during(observed[None], issued[None])[0]
                self.changed = True
        self.active_reads += 1
        return super().infer(ref, rate, q, dq, cue)

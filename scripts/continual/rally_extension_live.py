"""CL1974. Live high replies from the forecast, public packets and measured joint motion."""
from pathlib import Path

import numpy as np

from . import rally_canopy_live as prior, rally_extension as motion

use = prior.use


def load(files=None):
    if files is not None:
        files.update({Path(__file__), Path(motion.__file__)})
    return prior.load(files)


class High(prior.High):
    def __init__(self, models, ready, ref, previous, limits, hint, *, style='reset', wide=False):
        super().__init__(models, ready, ref, previous, limits, hint)
        if wide:
            forecast, bank = models
            self.arm = prior.fit.Shared(ready[:5], ref[:5], previous[:5], np.asarray(limits)[:, :5],
                                        forecast, (*bank, 'wide'), hint, True)
        self.style = style
        self.forehand = None
        self.k = 0

    def cue(self, f):
        branch = super().cue(f)
        if branch == 'high_front' and self.style != 'matched':
            a = self.arm
            self.forehand = motion.Drive(a.fore, f, a.ref, a.last, a.ref, a.limits, self.style)
        return branch

    def command(self, packet, ordinary, q, ref):
        if self.forehand is None:
            return super().command(packet, ordinary)
        u = self.forehand.write(self.k, np.asarray(q[:5]), np.asarray(ref[:5]), packet)
        self.revision = self.forehand.revision
        self.k += 1
        return u

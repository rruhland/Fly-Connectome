"""CL2066. Attach a retained four-read residual to the existing ordinary player."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import rival_retarget66_stream as actor
from .rival_retarget66_stream import primary, rise


class Memory:
    """A fresh readout per chronological history. No practice prior or court state."""
    def __init__(self, writes=True):
        self.map = rise.transit.Readout()
        self.writes = bool(writes)

    def signature(self):
        m = self.map
        return dict(updates=m.n, digest=sha256(m.w.tobytes()+m.cov.tobytes()).hexdigest())


def sources():
    return {Path(__file__), Path(primary.handover.__code__.co_filename),
            Path(primary.motor.ramp.__code__.co_filename),
            *(Path(m.__file__) for m in (actor, primary, primary.motor, rise, rise.transit,
                 rise.transit.cam, actor.withdrawal, actor.correction, actor.correction.flight))}


def extend(base):
    """Wrap the CL2063 player, optionally with the high-front extension already installed.

    Attach a Memory to ordinary.retarget before constructing the controller. Its
    lifetime is the ordinary player, independent of point and match resets.
    """
    class Controller(base):
        def point(self):
            super().point()
            self.retargeting = None

        def step(self, receipt, x, q, ref, view):
            a = self.ordinary
            count = len(a.requests)
            follow = self.start is not None
            original = super().step(receipt, x, q, ref, view)
            if a.recovering:
                self.retargeting = None
                return original
            if len(a.requests) > count:
                self.retargeting = None
                if not follow:
                    return original
                branch = self.branch if self.sign else "wait"
                if branch not in ("wait", "rejoin") or self.move.trigger is not None:
                    return original
                revision = a.requests[-1]["revision"]
                self.retargeting = actor.Stream("early", a.player.acquired, self.home, self.limits,
                    branch, a.player.f, revision["length"], revision["gain"],
                    a.retarget.map, update=a.retarget.writes)
            if self.retargeting is None:
                return original
            requested = self.retargeting.step(x, ref, a.player.commands)
            self.previous = np.array(requested[:5])
            return requested
    return Controller

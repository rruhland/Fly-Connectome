"""CL2066. Public +4 revision. Preserve the first +5 adapter as pinned evidence."""
from pathlib import Path
import numpy as np

from . import rival_retarget66_live as prior
from .rival_retarget66_live import Memory


def sources():
    return prior.sources() | {Path(__file__)}


class Stream(prior.actor.Stream):
    """At start use the current command index, restoring the next-read count on exit."""

    def start(self, packet, ordinary):
        assert self.k == prior.rise.K + 1
        self.k -= 1
        try:
            super().start(packet, ordinary)
        finally:
            self.k += 1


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
                self.retargeting = Stream("early", a.player.acquired, self.home, self.limits,
                    branch, a.player.f, revision["length"], revision["gain"],
                    a.retarget.map, update=a.retarget.writes)
            if self.retargeting is None:
                return original
            requested = self.retargeting.step(x, ref, a.player.commands)
            self.previous = np.array(requested[:5])
            return requested
    return Controller

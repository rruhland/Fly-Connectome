"""CL2066 ordinary movement adapter. Receives one incoming packet and one reference per tick."""
import numpy as np

from . import rival_retarget66 as primary, rival_retarget66_rise as rise
from . import packet_revision as correction, rival_restore55_return as withdrawal


class Stream:
    """Initialize per wait or rejoin. Supply the owned optical readouts across approaches.

    Use the underlying ordinary player's acquired bank, public cue, inward-reading
    count and pre-cue gain. Continue feeding the original ordinary commands until
    recovery. Readouts are updated here, so pass separate objects for each actor.
    """
    def __init__(self, mode, bank, home, limits, branch, forecast, length, gain, early, after=None,
                 update=True):
        if branch not in ("wait", "rejoin") or mode not in ("primary", "early", "late"):
            raise ValueError("Use an ordinary wait or rejoin")
        if mode == "late" and after is None:
            raise ValueError("Missing post-bounce readout")
        self.mode, self.bank, self.update = mode, bank, update
        self.length, self.gain = length, gain
        self.home, self.limits = np.asarray(home)[:5], np.asarray(limits)[:,:5]
        self.f = np.asarray(forecast)
        self.early, self.after = early, after
        self.repay = withdrawal.begin(branch, None, limits, home)
        self.track = primary.Observation(self.f)
        self.k = 0
        self.active = self.tape = self.turn = None
        self.done = False
        self.updated = False

    def start(self, packet, ordinary):
        delta, reliability = correction.change(self.track.packets[0], packet)
        shift = self.gain*(reliability*delta)
        self.active = self.f
        if self.length <= 4 and np.any(shift) and self.f[2]+shift[2] > 0.:
            self.active = self.f+shift
        key = self.track.key
        g = self.early.predict(key) if key is not None else None
        args = self.bank, self.home, self.limits, ordinary, self.active, g
        if self.mode == "primary":
            self.tape, _ = primary.revise(*args)
            self.done = True
            return
        w = rise.urgent(self.active, g)
        if self.mode == "early" or w:
            self.tape, _ = rise.change(*args, self.k, urgent_weight=w)
            self.done = True
        if self.mode == "late":
            self.turn = rise.Turn(self.active)
            for x in self.track.packets[:-1]:
                self.turn.read(x)

    def step(self, packet, ref, ordinary):
        """Pass the current CL908 *ordinary* command tape, with any +4 revision applied."""
        k = self.k
        self.k += 1
        if k >= len(ordinary):
            return np.zeros(5)
        self.track.read(packet)
        if k == rise.K:
            self.start(packet, ordinary)
        if self.turn is not None:
            key = self.turn.read(packet)
            if key is not None and not self.done:
                g = self.after.predict(key)
                self.tape, _ = rise.change(self.bank, self.home, self.limits, ordinary,
                                           self.active, g, k)
                self.done = True
        if self.update and not self.updated and self.track.target is not None:
            self.track.teach(self.early)
            if self.turn is not None and self.turn.key is not None and self.turn.k < k:
                self.track.teach(self.after)
            self.updated = True
        u = ordinary[k] if self.tape is None else self.tape[k]
        return u if self.repay is None else self.repay.step(u, ref, u)

"""CL2129. Wait for a change near the held fingers or for a later upturn.

This is an offline diagnostic. Both kinds of evidence can be fooled. The
observer runs during a stationary wait only and cannot authorize movement.
"""
from dataclasses import asdict, replace

import numpy as np

from . import field_proof129 as footprint, field_session, field_vision
from . import isolation119, isolation119_contrast as contrast, reversal111
from . import ready_clock92 as earlier

_Y, _X = np.mgrid[-18:1, -39:40].astype(np.float32)/12.


def retreat(track, reference, old):
    """Look for change beside the old mark. Never use an empty reference."""
    import cv2
    if old is None:
        return None
    current, _ = track.samples[-1]
    then = next(x for x, _ in track.samples if x.stamp==old["before"])
    x, y, r = reference
    u, v = x+_X*r, y+_Y*r
    h, w = then.bgr.shape[:2]
    valid = (u>=1) & (u<=w-2) & (v>=1) & (v<=h-2)
    background = valid & (abs(_X)>2.75)
    if background.sum()<24:
        return None
    def sample(image):
        return cv2.remap(image.bgr, u, v, cv2.INTER_LINEAR).astype(np.float32)
    a, b = sample(then), sample(current)
    gain = np.median((b[background]+8.)/(a[background]+8.), axis=0)
    delta = cv2.GaussianBlur(b+8.-(a+8.)*gain, (5, 5), .9)
    c, d, e = cv2.split(cv2.convertScaleAbs(delta))
    change = valid & (cv2.max(c, cv2.max(d, e)) > 20)
    return [np.count_nonzero(change & (sign*_X>=1.33) & (sign*_X<=2.25))/144.
            for sign in (-1., 1.)]


def early(check):
    return (all(check[k] and footprint.Footprint(**check[k]).passes() for k in ("side","wrist"))
            and any(a and min(a) >= .12 for a in check["flanks"]))


def late(check):
    return all(check[k] and isolation119.Patch(**check[k]).isolated for k in ("side","wrist"))


class Tracker(footprint.Tracker):
    """Return an ordinary paired observation only on accepted early evidence."""
    def __init__(self, mode):
        if mode not in ("paired", "both", "late", "watch"):
            raise ValueError("Unknown observation")
        super().__init__(False)
        self.mode = mode
        self.motion = reversal111.Detector()
        self.screen = field_session.Screen()
        self.turn = None
        self.new_turn = False
        self.event = "wait"

    def observe_frames(self, time, blade, frames):
        self.new_turn = False
        self.event = "active" if self.started else "wait"
        n = len(self.checks)
        v = super().observe_frames(time, blade, frames)
        if self.started:
            return v
        cue, fresh = self.screen.read(frames, blade, v.stamp, time)
        self.motion.push(frames, blade, time)
        if n != len(self.checks):
            self.event = "early"
            check = self.checks[-1]
            rest = self._rest
            check["flanks"] = [retreat(self.side, (rest.x, rest.y, rest.radius), check["side"]),
                                retreat(self.wrist, rest.wrist, check["wrist"])]
            if self.mode!="paired" and not (self.mode=="both" and early(check)):
                v = replace(v, projected=None)
        if self.turn is None and fresh and self.motion.read(cue):
            assert self.event=="wait"
            self.event = "late"
            low = cue.stamp-cue.dt
            side = self.side.low(low, blade, contrast.measure)
            wrist = self.wrist.low(low, blade, contrast.measure)
            self.turn = dict(time=time, low=low, side=asdict(side) if side else None,
                             wrist=asdict(wrist) if wrist else None)
            self.new_turn = self.mode in ("both","late") and late(self.turn)
        return v


class Actor(earlier.Actor):
    """One CL2092 acquired motor and one history for both onset criteria."""
    def __init__(self, model, curve, mode):
        super().__init__(model, curve)
        self.tracker = Tracker(mode)

    def predict(self, obs, *, idle_gap=False):
        self.tracker.started = self.active
        last_q = self.last_q
        p = super().predict(obs, idle_gap=idle_gap)
        if p.ended or p.enabled or not self.tracker.new_turn:
            return p
        q = earlier.base.counts(obs.q,self.zero)[1:4]
        step = self._infer((0,0,0), q, earlier.base._subtract(q, last_q), p.cue)
        self.active = True
        return replace(p, change=step, enabled=True, reason="new exposure")

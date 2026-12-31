"""CL2119. Public pixel and mark history while stationary. Offline use only.

The cue is an appearance test. Unresolved supports, people and moving objects
can defeat it. No commands, hardware, simulator, trial labels or clearance.
"""
from collections import deque
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from . import field_session, field_vision, reversal111


@dataclass(frozen=True, slots=True)
class Patch:
    stamp: float
    reference: float
    radius: float
    center: float
    outside: float
    offset: int

    @property
    def isolated(self):
        return self.center >= .60 and self.outside < .16 and self.offset <= 30


@dataclass(frozen=True, slots=True)
class Evidence:
    turn: tuple
    side: Patch | None
    wrist: Patch | None

    @property
    def isolated(self):
        return all(p is not None and p.isolated for p in (self.side, self.wrist))


# A fixed sampling density keeps cost independent of apparent diameter.
_DENSITY = 16
_Y, _X = np.mgrid[-56:17, -56:57].astype(np.float32) / _DENSITY
_BORDER = (np.abs(_X) > 2.75) & (_Y > -3.)
_CORE = (_X**2 + _Y**2 < .55**2)
_OUTSIDE = (((np.abs(_X) >= 1.375) | (_Y <= -2.625))
            & (np.abs(_X) <= 2.5) & (_Y >= -3.25) & (_Y <= .625))


def measure(before, after, x, y, radius):
    """Compare the same locations. Allow a long streak through the center.

    A robust additive correction per channel uses the outer background.
    The amount of extra structure is in units of apparent radius squared.
    No known background appearance, hand colors or skin detector.
    """
    import cv2
    h, w = before.bgr.shape[:2]
    if (not 7. <= radius <= 80. or min(x, w-1-x, y) < 3.5*radius
            or y+radius > h-1):
        return None
    u, v = x+_X*radius, y+_Y*radius
    def crop(image):
        return cv2.remap(image.bgr, u, v, cv2.INTER_LINEAR)
    diff = cv2.subtract(crop(after), crop(before), dtype=cv2.CV_16S)
    offset = np.rint(np.median(diff[_BORDER], axis=0)).astype(np.int16)
    a, b, c = cv2.split(cv2.convertScaleAbs(diff-offset))
    change = cv2.medianBlur(cv2.max(a, cv2.max(b, c)), 5)
    center = float(np.mean(change[_CORE] > 30))
    outside = float(np.count_nonzero(change[_OUTSIDE] > 16) / _DENSITY**2)
    return Patch(after.stamp, before.stamp, radius, center, outside, int(max(abs(offset))))


class History:
    """Cache only images paired to this read. Inputs must be immutable."""

    def __init__(self, wrist):
        self.wrist = wrist
        self.samples = deque(maxlen=32)
        self.last = -float("inf")

    def add(self, now, frames, images):
        expected = (640, 480, 3) if self.wrist else (480, 640, 3)
        marks = ({f.wrist_stamp: (f.wrist_processed, f.wrist) for f in frames
                  if f.wrist is not None and not f.wrist_repeated} if self.wrist else
                 {f.stamp: (f.processed, f.ball) for f in frames})
        for image in images:
            t = image.stamp
            if (not isfinite(t) or not self.last < t <= image.processed <= now or
                    t not in marks or marks[t][0] != image.processed or
                    image.bgr.dtype != np.uint8 or image.bgr.shape != expected):
                raise ValueError("Invalid or unavailable image")
            mark = marks[t][1]
            if mark is not None and (len(mark) != 3 or not all(map(isfinite, mark))
                                     or mark[2] <= 0):
                raise ValueError("Invalid mark")
            self.last = t
            self.samples.append((image, mark))
        while self.samples and now-self.samples[0][0].stamp > .60:
            self.samples.popleft()

    def low(self, stamp, blade, test):
        # The two streams have different phases. Use the lowest measured
        # center near the lower end of the accepted rising secant.
        near = [(im, m) for im, m in self.samples if m and abs(im.stamp-stamp) <= .055]
        if not near:
            return None
        current, (x, y, r) = max(near, key=lambda row: row[1][1])
        refs = [(im, m) for im, m in self.samples if .215 <= current.stamp-im.stamp <= .410]
        if not refs:
            return None
        early, mark = min(refs, key=lambda row: abs(current.stamp-row[0].stamp-.300))
        if self.wrist:
            # A rapidly moving wrist mark can shrink or stretch during blur.
            # Bound it relative to the earlier observation when available.
            if mark:
                r = max(1.15*mark[2], min(1.8*mark[2], r))
        else:
            r = blade[2]*.020/.076
        return test(early, current, float(x), float(y), float(r))


class Observer:
    """One per waiting period. Test only the first CL2111 candidate.

    images is an optional pair of tuples of newly delivered Image records
    (stamp, processed, bgr), with wrist pixels already rotated to portrait.
    The base tracker continues unchanged after a decision, including expiry.
    """

    test = staticmethod(measure)

    def __init__(self):
        self.tracker = field_vision.Observer()
        self.screen = field_session.Screen()
        self.detector = reversal111.Detector()
        self.side, self.wrist = History(False), History(True)
        self.images = None
        self.evidence = self.first = None

    def observe(self, obs):
        images, self.images = self.images or ((), ()), None
        v = self.tracker.observe_frames(obs.time, obs.blade, obs.frames)
        cue, fresh = self.screen.read(obs.frames, obs.blade, v.stamp, obs.time)
        if self.evidence is not None:
            return replace(v, engage=False)
        self.detector.push(obs.frames, obs.blade, obs.time)
        if obs.blade is None or obs.hold or obs.resumed or not obs.valid:
            self.side, self.wrist = History(False), History(True)
            return replace(v, engage=False)
        self.side.add(obs.time, obs.frames, images[0])
        self.wrist.add(obs.time, obs.frames, images[1])
        impulse = self.detector.read(cue) if fresh else None
        if impulse:
            low = cue.stamp-cue.dt
            turn = (obs.time, cue.stamp, cue.height, cue.speed, cue.dt, *impulse)
            self.evidence = Evidence(turn, self.side.low(low, obs.blade, self.test),
                                     self.wrist.low(low, obs.blade, self.test))
            self.side.samples.clear()
            self.wrist.samples.clear()
            if self.evidence.isolated:
                self.first = list(turn)
        return replace(v, engage=self.first is not None)

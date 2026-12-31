"""CL2129. A paired descent image diagnostic for offline analysis.

The history contains earlier observations of the *held* ball. Neither an
empty image nor an image from after the current read is used. A cue cannot
establish clearance or authorize movement.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np

from . import field_vision, isolation119, release_optics


# All areas are in squared apparent radii. Sample a local grid at constant
# density so varying lens scales need not increase the processing budget.
_Y, _X = np.mgrid[-10:33, -36:37].astype(np.float32)/12.
_BORDER = ((abs(_X) >= 2.65) | (_Y > 2.45)) & (_Y > .35)
_CORE = _X**2 + _Y**2 < .45**2
_SKIRT = ((abs(_X) >= 1.33) & (abs(_X) <= 2.4) & (_Y < 1.5)) | (
    (abs(_X) <= 2.) & (_Y > 1.83) & (_Y < 2.4))


@dataclass(frozen=True, slots=True)
class Footprint:
    stamp: float
    before: float
    step: float
    radius: float
    outside: float
    center: float
    offset: float

    def passes(self):
        return self.outside < .16 and self.center > 40. and self.offset < .25


def measure(early, current, rest, mark):
    """Estimate newly arrived non-ball structure below the earlier fingers."""
    import cv2
    x0, y0, r0 = rest
    x, y, radius = mark
    # A shutter can stretch a falling mark. Preserve its earlier width.
    r = max(r0, min(radius, 1.20*r0))
    h, w = current.bgr.shape[:2]
    if not (7. < r < 80. and 3*r <= x <= w-1-3*r and r <= y <= h-1-2.7*r):
        return None
    u, v = x+_X*r, y+_Y*r
    def extract(image):
        return cv2.remap(image.bgr, u, v, cv2.INTER_LINEAR).astype(np.float32)
    a, b = extract(early), extract(current)
    gain = np.median((b[_BORDER]+8.)/(a[_BORDER]+8.), axis=0)
    change = cv2.GaussianBlur(b+8.-(a+8.)*gain, (5, 5), .9)
    # Ignore change well aligned to the measured ball streak near the axis.
    # The existing ball detector is for orange. Check its central chroma too.
    red = b[:, :, 2]-b[:, :, 0]
    streak = (red > 35.) & (abs(_X) < 1.25)
    occupied = (v > y0+.52*r0) & ((u-x0)**2+(v-y0)**2 > (1.22*r0)**2)
    check = _SKIRT & occupied & ~streak
    a, b, c = cv2.split(cv2.convertScaleAbs(change))
    value = cv2.max(a, cv2.max(b, c))
    area = max(np.count_nonzero(check & (value > 19)),
               .25*np.count_nonzero(check & (value > 10)))/144.
    center = np.median(red[_CORE])
    return Footprint(current.stamp, early.stamp, (y-y0)/r0, r, float(area), float(center),
                     float(np.max(abs(gain-1.))))


def compare(track, stamp, rest):
    """Use the latest delivered mark and an old frame from the same view."""
    if not track.samples or track.samples[-1][0].stamp != stamp:
        return None
    im, mark = track.samples[-1]
    earlier = [(abs(im.stamp-x.stamp-.20), x) for x, m in track.samples
               if m and .145 <= im.stamp-x.stamp <= .36]
    if not earlier or not mark:
        return None
    return measure(min(earlier, key=lambda p: p[0])[1], im, rest, mark)


class Tracker(field_vision.Observer):
    """Apply an optional optical veto before the motor sees a paired descent.

    The CL2092 paired gate itself uses the same observer and runs again in
    the actor. Rejecting an image leaves tracking, freshness and expiry intact.
    """
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.side, self.wrist = isolation119.History(False), isolation119.History(True)
        self.images = None
        self.checks = []
        self.started = False

    def observe_frames(self, time, blade, frames):
        last = max([self._wrist, *(f.wrist_stamp for f in frames[:-1] if f.wrist is not None)])
        result = super().observe_frames(time, blade, frames)
        pair, self.images = self.images or ((), ()), None
        if self.started:
            return result
        self.side.add(time, frames, pair[0])
        self.wrist.add(time, frames, pair[1])
        f = frames[-1] if frames else None
        rest = self._rest
        if release_optics._paired(result, rest, list(self._track.points)[-3:], f, last) != "paired":
            return result
        left = compare(self.side, f.stamp, (rest.x, rest.y, rest.radius))
        right = compare(self.wrist, f.wrist_stamp, rest.wrist)
        passed = all(x and x.passes() for x in (left, right))
        self.checks.append(dict(time=time, side=asdict(left) if left else None,
                                wrist=asdict(right) if right else None, passed=passed))
        if self.enabled and not passed:
            return replace(result, projected=None)
        return result

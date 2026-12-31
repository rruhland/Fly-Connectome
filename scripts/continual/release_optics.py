"""CL1965. Offline observation of descent and pinch opening in public images.

No controller, command, supervisor, scene labels, device or simulation imports.
A detached projected silhouette does not establish that a ball is unsupported.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import median

import numpy as np

from . import field_vision as fv


@dataclass(frozen=True, slots=True)
class Image:
    """A decoded BGR image in detector orientation. Host times in seconds."""
    stamp: float
    processed: float
    bgr: np.ndarray


@dataclass(frozen=True, slots=True)
class Evidence:
    """One diagnostic sample. The CL1955 observation is left as delivered."""
    strict: fv.Estimate
    reason: str
    paired: bool = False
    outward: tuple[float, float] | None = None
    side_clear: bool | None = None
    wrist_clear: bool | None = None
    equator_clear: bool | None = None

    @property
    def cross(self):
        return self.opening and self.equator_clear is True

    @property
    def opening(self):
        return (self.paired and self.side_clear is True and self.outward is not None
                and min(self.outward) > .18 and max(self.outward) < 1.8)


@dataclass(frozen=True, slots=True)
class Images:
    """Only completed images associated with this observation's marks."""
    empty_side: Image
    empty_wrist: Image
    side: tuple[Image, ...]
    wrist: tuple[Image, ...]


def _images(ready, frames, times, now, shape):
    for image in (ready, *frames):
        if (not isfinite(image.stamp) or not image.stamp <= image.processed <= now
                or image.bgr.shape != (*shape, 3) or image.bgr.dtype != np.uint8):
            raise ValueError("Unavailable or invalid image")
    if len({im.stamp for im in frames}) != len(frames):
        raise ValueError("Duplicate image")
    if any(im.stamp not in times or im.stamp <= ready.processed for im in frames):
        raise ValueError("Unmatched frame or missing earlier Ready image")
    return {im.stamp: im.bgr for im in frames}


def _mask(empty, frame, bounds):
    """Limit subtraction to a local region in the unchanged Ready view."""
    import cv2
    x0, y0, x1, y1 = bounds
    if x0 < 0 or y0 < 0 or x1 > empty.shape[1] or y1 > empty.shape[0]:
        return
    crop = np.s_[y0:y1, x0:x1]
    difference = cv2.absdiff(empty[crop], frame[crop])
    return cv2.morphologyEx((difference.max(axis=2) > 24).astype(np.uint8),
                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _pinch(empty, frame, rest):
    """Centers of two continuous foreground strips above a held sphere.

    Keep each side separate. Units are held radii away from the held axis.
    """
    x, y, r = rest.x, rest.y, rest.radius
    x0, y0, x1, y1 = map(round, (x-3.5*r, y-1.85*r, x+3.5*r, y-.60*r))
    mask = _mask(empty, frame, (x0, y0, x1, y1))
    if mask is None:
        return
    strong = mask.mean(axis=0) >= .45
    centers = []
    for sign in (-1, 1):
        u = sign*(np.arange(x0, x1)-x)/r
        live = strong & (u > .90)
        edges = np.diff(np.r_[0, live, 0])
        bands = [(a, b) for a, b in zip(*[np.flatnonzero(edges == v) for v in (1, -1)])
                 if b-a > .28*r]
        if len(bands) != 1:
            return
        a, b = bands[0]
        if b-a > 1.5*r or a == 0 or b == len(u):
            return
        centers.append(float((u[a]+u[b-1])/2))
    return tuple(centers)


def _detached(empty, frame, circle, held_radius):
    """Look for connected support extending beyond a motion-blurred ball."""
    import cv2
    x, y, radius = circle
    r = max(held_radius, min(1.25*held_radius, radius))
    x0, y0, x1, y1 = map(round, (x-2*r, y-2.3*r, x+2*r, y+2.3*r))
    mask = _mask(empty, frame, (x0, y0, x1, y1))
    if mask is None:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    label = labels[round(y)-y0, round(x)-x0]
    if label == 0:
        return False
    i, j, w, h, area = stats[label].tolist()
    return (area >= 1.6*r*r and max(x-x0-i, i+w+x0-x) <= 1.38*r
            and max(y-y0-j, j+h+y0-y) <= 1.78*r)


def _equator(empty, frame, circle, held_radius):
    """Test lateral background on both sides of the visible wrist ball."""
    x, y, radius = circle
    r = max(held_radius, min(1.25*held_radius, radius))
    for sign in (-1., 1.):
        left, right = sorted((x+sign*1.34*r, x+sign*1.9*r))
        mask = _mask(empty, frame, tuple(map(round, (left, y-.42*r, right, y+.42*r))))
        if mask is None:
            return
        if mask.mean() > .15:
            return False
    return True


def _paired(estimate, rest, points, f, last_wrist):
    """Fit a release time from absolute displacement, check earlier samples.

    This is an alternative diagnostic to the longer three-secant test.
    Release time is unknown and reconstructed anew from the latest point.
    """
    if rest is None or len(points) < 3:
        return "lock"
    if f is None or f.ball is None or f.face is None or f.stamp != estimate.stamp:
        return "missing side"
    if estimate.projected is None or estimate.reason != "measured":
        return "stale or near face"
    a, b, c = points
    dt = c.t-b.t
    if c.t-rest.t > .24 or not .012 <= dt <= .080 or b.t-a.t > .085:
        return "spacing"
    speed = (b.y-c.y)/dt
    scale = fv.RADIUS/rest.radius
    down = (c.ball_y-rest.y)*scale
    if not (.018 <= down <= .14 and speed > .39 and .075 < c.y < .37
            and abs(c.x) < .055 and abs(f.ball[0]-rest.x)*scale < .023+.18*down
            and (b.up-c.up)/dt >= .7*speed):
        return "trajectory"
    onset = c.t-sqrt(2*down/fv.G)
    for m in (a, b):
        expected = .5*fv.G*max(0., m.t-onset)**2
        if abs((m.ball_y-rest.y)*scale-expected) > .004+.06*expected:
            return "poor gravity fit"
    if (f.wrist is None or f.wrist_repeated
            or f.wrist_stamp <= max(rest.wrist_stamp, last_wrist)
            or abs(c.t-f.wrist_stamp) > .045):
        return "missing wrist"
    wx, wy, wr = f.wrist
    x, y, r = rest.wrist
    predicted = .5*fv.G*max(0., f.wrist_stamp-onset)**2
    change = (wy-y)*fv.RADIUS/r
    if not (.63*r < wr < 1.58*r and abs(wx-x) < 1.15*r and predicted > .002
            and max(.004, .16*predicted) < change < .015+2.1*predicted):
        return "wrist displacement"
    return "paired"


class Observer:
    """One fresh observer per stationary scene. No image means no opening."""

    def __init__(self):
        self.tracker = fv.Observer()
        self.fingers = deque(maxlen=5)

    def read(self, now, blade, frames, images=None):
        """Take the same clock and marks as field_vision.observe_frames."""
        prior = self.tracker._wrist
        out = self.tracker.observe_frames(now, blade, frames)
        last = frames[-1] if frames else None
        prior = max([prior, *(f.wrist_stamp for f in frames[:-1] if f.wrist is not None)])
        rest = self.tracker._rest
        points = list(self.tracker._track.points)[-3:]
        reason = _paired(out, rest, points, last, prior)
        paired = reason == "paired"
        if rest is None or images is None:
            self.fingers.clear()
            return Evidence(out, reason, paired)
        side = _images(images.empty_side, images.side, {f.stamp for f in frames}, now, (480, 640))
        wrist = _images(images.empty_wrist, images.wrist,
                        {f.wrist_stamp for f in frames if f.wrist is not None}, now, (640, 480))
        empty = images.empty_side.bgr
        if rest.t in side:
            if self.fingers and rest.t-self.fingers[-1][0] > .105:
                self.fingers.clear()
            support = _pinch(empty, side[rest.t], rest)
            if support and min(support) > 1. and max(support) < 1.95:
                self.fingers.append((rest.t, support))
        if not paired or last.stamp not in side:
            return Evidence(out, reason, paired)
        scene = side[last.stamp]
        current = _pinch(empty, scene, rest)
        delta = None
        if current and self.fingers and last.stamp-self.fingers[-1][0] <= .24:
            old = tuple(map(median, zip(*(p for _, p in self.fingers))))
            delta = tuple(x-y for x, y in zip(current, old))
        clear = _detached(empty, scene, last.ball, rest.radius)
        other = lateral = None
        if last.wrist_stamp in wrist:
            other = _detached(images.empty_wrist.bgr, wrist[last.wrist_stamp],
                              last.wrist, rest.wrist[2])
            lateral = _equator(images.empty_wrist.bgr, wrist[last.wrist_stamp],
                               last.wrist, rest.wrist[2])
        return Evidence(out, reason, paired, delta, clear, other, lateral)

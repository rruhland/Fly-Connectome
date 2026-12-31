"""CL1965 image generator. Private scene assumptions for offline grading only.

The observer receives decoded images with their host and completion times.
Neither the finger model nor the trajectory is an observer input.
"""
from dataclasses import replace
from math import cos, sin

import numpy as np

from . import desk_cameras as dc
from . import field_cameras as cam
from .release_optics import Images, Image

NEGATIVES = ("still", "carry", "copy", "shelf", "rear", "line")
COLORS = ((108, 126, 154), (76, 99, 136), (108, 108, 108), (144, 167, 215))


def _travel(t, acceleration, brake, peak, constant=0.):
    """Distance with bounded acceleration, cruise and braking to rest."""
    ramp = peak/acceleration
    up = min(max(t, 0.), ramp)
    coast = min(max(0., t-ramp), constant)
    decel = min(max(0., t-ramp-constant), peak/brake)
    return .5*acceleration*up**2 + peak*(coast+decel) - .5*brake*decel**2


class Hand:
    """Capsule approximation. Hide the hand state from public observations."""
    def __init__(self, center, seed, case):
        if case not in (*NEGATIVES, "drop", "oblique"):
            raise ValueError("Unknown challenge")
        self.case = case
        self.center = np.array(center)
        rng = np.random.default_rng(seed)
        yaw = rng.uniform(-.36, .36) if case != "oblique" else rng.choice((-1., 1.))*1.14
        self.axis = np.array([sin(yaw), cos(yaw), 0.])
        self.color = COLORS[seed % len(COLORS)]
        self.radius = rng.uniform(.008, .010)
        self.open_speed = rng.uniform(.26, .44)
        self.lift = rng.uniform(.92, 1.14)
        self.anchor = None

    def scene(self, t, frame):
        t = max(0., t)
        closed = self.case in ("still", "carry", "copy")
        attached = self.case in ("copy", "shelf", "rear")
        ball = frame.ball
        if self.case == "still":
            ball = self.center
        if self.case == "carry":
            ball = self.center-dc.UP*_travel(t, 8., 10., .60, .095)
        if attached:
            ball = self.center-dc.UP*_travel(t, 9.50, 13., 1.12)
        if self.case == "line" and t > .11:
            # Matched initial free fall, then braking by a suspension too
            # thin to resolve. Compare prefixes separately from visible holds.
            origin, velocity = self.anchor
            duration = min(t-.11, .085)
            ball = origin+velocity*(duration-.5*duration**2/.085)
        half = .020+self.radius
        palm = ball if closed else self.center
        if not closed:
            half += _travel(t, 15., 10., self.open_speed, .012)
            palm = palm+dc.UP*_travel(max(0., t-.025), 9., 9., self.lift, .16)
        shapes = []
        for sign in (-1., 1.):
            a = palm+sign*half*self.axis
            b = palm+sign*.034*self.axis+.082*dc.UP
            shapes.append((a, b, self.radius))
        if self.case == "shelf":
            # A third fingertip carries the ball from below.
            tip = ball-.029*dc.UP
            shapes.append((tip, tip+[-.085, 0., 0.], .009))
        if self.case == "rear":
            # A tacky pad pressed to the far hemisphere, mostly behind
            # the ball as seen by the side camera, exposed to the wrist.
            shapes.append((ball+[-.029, 0., 0.], ball+[-.090, 0., 0.], .009))
        return ball, shapes

    def paint(self, image, lens, rig, frame, t):
        import cv2
        ball, tips = self.scene(t, frame)
        dc.paint(image, lens, rig, replace(frame, ball=None))
        # Order occluders by tip depth at the contact end. Approximate
        # silhouettes of straight digits, no internal shading or palm.
        depth = lambda p: float((p-lens.eye) @ lens.axes[2])
        surfaces = [(depth(ball), lens.sphere(ball), (15, 126, 248))]
        for a, b, r in tips:
            u, v = lens.sphere(a, r), lens.sphere(b, r)
            if u is not None and v is not None:
                hull = cv2.convexHull(np.rint(np.vstack((u, v))).astype(np.int32))
                surfaces.append((depth(a), hull, self.color))
        for _, shape, color in sorted(surfaces, key=lambda p: -p[0]):
            dc.polygon(image, shape, color)


class _Exposure(dc.Stream):
    """CL1954 integration and MJPG transport with the extra occluders."""
    def __init__(self, stream, cfg, hand, initial):
        self.__dict__.update(stream.__dict__)
        self.hand = hand
        self.cfg = cfg
        self.recent = {}
        self.index = -1
        empty = self._expose(-.50, lambda _: replace(initial, ball=None), True)
        self.ready = Image(-.50, -.50+cfg.process_s, empty)
        self.index = 0

    def image(self, stamp, sample):
        bgr = self._expose(stamp, sample, False)
        self.recent[stamp] = Image(stamp, stamp+self.cfg.process_s, bgr)
        self.recent = {s: im for s, im in self.recent.items() if stamp-s < .20}
        return bgr

    def _expose(self, stamp, sample, empty):
        import cv2
        total = np.zeros(self.background.shape, np.float32)
        for t in self.sensor.exposure(stamp):
            frame = sample(float(t))
            lens = self.rig.wrist(frame) if self.wrist else self.rig.table()
            im = self.background.copy()
            if empty:
                dc.paint(im, lens, self.rig, frame)
            else:
                self.hand.paint(im, lens, self.rig, frame, float(t))
            cv2.accumulate(im, total)
        total *= self.sensor.gain/self.sensor.samples
        frame = cv2.convertScaleAbs(total)
        noise = np.roll(self.noise, 23*self.index, axis=0)
        frame = cv2.add(frame, cv2.merge([noise]*3), dtype=cv2.CV_8U)
        frame = cv2.GaussianBlur(frame, (5, 5), 1.15)
        raw = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if self.wrist else frame
        assert raw.shape == (480, 640, 3)
        ok, packet = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, self.sensor.quality])
        if not ok:
            raise ValueError("MJPG encode failed")
        sensed = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        return cv2.rotate(sensed, cv2.ROTATE_90_COUNTERCLOCKWISE) if self.wrist else sensed


class Render:
    """Add a hand to a CL1958 pair. Only return frames and public images."""
    def __init__(self, pair, seed, case):
        self.pair, self.seed, self.case = pair, seed, case
        self.images = None
        self.blade = None

    def step(self, samples):
        side, wrist = self.pair._streams
        if self.images is None:
            initial = cam.geometry(np.atleast_2d(samples)[0])
            for sensor in (side, wrist):
                hand = Hand(initial.ball, self.seed, self.case)
                sensor.full = _Exposure(sensor.full, sensor.cfg, hand, initial)
        if self.case == "line":
            for row in np.atleast_2d(samples):
                if abs(row[0]-.11) < 1e-8:
                    anchor = row[12:15].copy(), row[15:18].copy()
                    side.full.hand.anchor = wrist.full.hand.anchor = anchor
        frames = self.pair.step(samples)
        self.blade = self.pair.blade
        a, b = side.full, wrist.full
        stamps = dict.fromkeys(f.wrist_stamp for f in frames if f.wrist is not None)
        self.images = Images(a.ready, b.ready,
                             tuple(a.recent[f.stamp] for f in frames if f.stamp in a.recent),
                             tuple(b.recent[t] for t in stamps if t in b.recent))
        return frames

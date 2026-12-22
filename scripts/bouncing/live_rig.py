"""Session-local camera survey for the read-only monitor. No actuator transport."""
from collections import deque

import numpy as np

from scripts.continual.bounce_body import vector
from scripts.continual.bounce_mount import infer
from scripts.continual.bounce_rig import Survey
from scripts.continual.bounce_wrist import attach, mono


def table_blade(camera, stamp, key):
    """Use the closest detected blade in the current camera mode."""
    with camera.lock:
        choices = [r for r in camera.track_log if abs(r["stamp"]-stamp) <= .035
                   and (r["mode"],r["fast"]) == key and r.get("blade") is not None]
    if not choices:
        return None, None
    row = min(choices,key=lambda r: abs(r["stamp"]-stamp))
    return row["blade"], row.get("shape")


class LiveRig:
    def __init__(self, arm, start, *, shape=(480,640,3)):
        self.arm = arm
        self.start = start
        self.key = None
        self.encoders = deque(maxlen=16)
        self.survey = Survey(shape)
        self.fit = None
        self.quality = {}
        self.outlines = deque(maxlen=400)
        self.roll = 0.
        self.bad_marks = 0
        self.moved = False

    def observe(self, t, q):
        if not np.isfinite(t):
            raise ValueError("Missing encoder time")
        if self.encoders and t <= self.encoders[-1][0]:
            return
        self.encoders.append((t, vector(q)))

    def position(self, t):
        for (s,q), (u,r) in zip(self.encoders, list(self.encoders)[1:]):
            if s <= t <= u and 0 < u-s <= .12:
                return q + (r-q)*((t-s)/(u-s))
        return None

    def add(self, t, key, blade, pair, shape=None):
        if self.moved or t < self.start:
            return
        if self.key is not None and key != self.key:
            self.moved = True
            return
        self.key = key
        q = self.position(t)
        if q is None or self.fit is not None:
            return
        prior = self.survey.blade
        if blade is not None and prior:
            # A stationary pose should not dominate the geometric fit.
            if np.max(np.abs(q-prior[-1][0])) < .008:
                blade = None
        if pair is not None and self.survey.pairs:
            old = self.survey.pairs[-1]
            if np.max(np.abs(pair-np.stack(old[1:]))) < 3:
                pair = None
        self.survey.observe(q, blade, *(pair if pair is not None else (None,None)))
        if blade is not None and shape is not None:
            self.outlines.append((q,shape))
        for records in (self.survey.blade,self.survey.pairs):
            del records[:-400]

    def solve(self):
        if self.moved:
            raise ValueError("Start a new survey after changing cameras or settings")
        if min(len(self.survey.blade), len(self.survey.pairs)) < 16:
            raise ValueError("Collect at least 16 blade poses and 16 ball pairs")
        # Keep every fifth observation out of the fit, including all error checks.
        data = Survey(self.survey.shape)
        data.blade = [r for i,r in enumerate(self.survey.blade) if i%5]
        data.pairs = [r for i,r in enumerate(self.survey.pairs) if i%5]
        try:
            rig = data.refine(self.arm, data.fit(self.arm))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            raise ValueError("Need more motion sideways, vertically and in depth") from exc
        blade_errors, distances = [], []
        for q, mark in self.survey.blade[::5]:
            p = self.arm.pose(q)[0]
            blade_errors.append(np.linalg.norm(rig.fixed.project(p[:3]+.006*p[3:])-mark))
        for q,a,b in self.survey.pairs[::5]:
            x = mono(rig.fixed, a)
            y = mono(attach(rig.wrist,self.arm,q),b)
            distances.append(1000*np.linalg.norm(x-y))
        blade_px, ball_mm = float(np.median(blade_errors)), float(np.median(distances))
        if not np.isfinite([blade_px,ball_mm]).all():
            raise ValueError("Ill-conditioned survey. Vary both the pose and ball distance.")
        self.quality = dict(blade_px=round(blade_px,1), disagreement_mm=round(ball_mm,1))
        if blade_px > 12 or ball_mm > 60:
            raise ValueError("Views disagree. Check markers and add more varied poses.")
        try:
            grip = infer(rig.fixed,self.arm,list(self.outlines))
        except (ValueError,np.linalg.LinAlgError):
            self.quality["grip_status"] = "Insufficient outline variation"
        else:
            self.quality["estimated_roll"] = round(grip.degrees,2)
            self.quality["outline_residual"] = round(grip.relative_error,4)
            if grip.relative_error > .1:
                self.quality["grip_status"] = "Inconsistent outlines"
            elif abs(grip.degrees) <= 10:
                self.quality["grip_status"] = "Within coarse uncertainty"
            else:
                self.roll = grip.degrees
                self.quality["grip_status"] = "Applied to Goal shadow only"
        self.fit = rig

    def locate(self, t, blade, pair, *, fixed=None):
        if self.fit is None or self.moved:
            raise ValueError("Start a fresh camera survey")
        q = self.position(t)
        if q is None:
            raise ValueError("Waiting for synchronized encoders")
        pose = self.arm.pose(q)[0]
        rig = self.fit
        if fixed is not None:
            from scripts.continual.bounce_rig import Rig
            rig = Rig(fixed,self.fit.wrist)
        if blade is not None:
            expected = rig.fixed.project(pose[:3]+.006*pose[3:])
            self.bad_marks = self.bad_marks+1 if np.linalg.norm(expected-blade) > 24 else 0
            if self.bad_marks >= 3:
                self.moved = True
                raise ValueError("Blade changed position relative to the fitted view")
        point = rig.locate(self.arm,q,*pair)
        if point is None or not np.isfinite(point).all():
            raise ValueError("No stereo intersection")
        return point, q, point - pose[:3] - [0.,0.,.026]

    def status(self):
        return dict(blades=len(self.survey.blade), pairs=len(self.survey.pairs),
                    ready=self.fit is not None and not self.moved, moved=self.moved,
                    outlines=len(self.outlines), **self.quality)

"""Estimate lateral motion from public marks on the two desk cameras."""
from collections import deque
from statistics import median

import numpy as np


class _View:
    def __init__(self):
        self.held = []
        self.points = deque(maxlen=32)
        self.last = None

    def add(self, stamp, ball, read, verified):
        if read is not None and stamp > read:
            raise ValueError('Unavailable image')
        if self.last is not None and stamp < self.last:
            raise ValueError('Images out of order')
        if stamp == self.last:
            return  # The same wrist observation may accompany several side images.
        self.last = stamp
        if ball is None or not np.isfinite(ball).all() or ball[2] <= 0:
            return
        if not verified and len(self.held) < 5:
            self.held.append(ball[2])
        self.points.append((stamp, ball[0], ball[1]))

    def incoming(self, departure):
        if not departure or departure['broken'] or departure['began'] is None or len(self.held) < 5:
            return None
        rows = [p for p in self.points if p[0] >= departure['began']]
        if len(rows) < 5:
            return None
        t, u, v = np.asarray(rows).T
        t, u, v = t-t.mean(), u-u.mean(), v-v.mean()
        if v@v < 1.e-8:
            return None
        # u = constant + b*t + h*v. Remove the part of time explained by
        # height before estimating drift. A nearly straight descent is ambiguous.
        residual = t - v*((v@t)/(v@v))
        if residual@residual < len(rows)/30**2:
            return None
        b = (residual@u)/(residual@residual)
        h = (v@(u-b*t))/(v@v)
        return float(b*.020/median(self.held)), float(h)


class OpticalDrift:
    """One offer. Feed observe() in delivery order, then read() after each action.

    vx (wrist, across) and vy (side, along) latch independently in m/s.
    early_y uses two post-preview marks. out_y needs three and optical
    confirmation. tilt estimates the normal ratio n_y/n_z from the velocity
    jump, assuming a frictionless impulse. All are None until available.
    The absolute center in the moving wrist view remains unknown.
    """
    def __init__(self):
        self.vx = self.vy = self.early_y = self.out_y = self.tilt = None
        self._side, self._wrist = _View(), _View()
        self._start = self._fit = self._cut = None
        self._confirmed = self._finished = False

    def observe(self, detection):
        if self._finished:
            return
        gate, wrist = detection['gate'], detection['wrist']
        verified, now = gate['verified'], gate.get('read')
        self._side.add(gate['stamp'], detection['ball'], now, verified)
        if wrist:
            self._wrist.add(wrist['stamp'], wrist['ball'], now, verified)
        if not verified or not gate.get('continuity'):
            return
        side, hand = gate['continuity']
        if not self._confirmed:
            self._start = side.copy() if side else None
            if self.vy is None and (fit := self._side.incoming(side)):
                self.vy = fit[0]
            if self.vx is None and (fit := self._wrist.incoming(hand)):
                self.vx = fit[0]
        elif self.early_y is None:
            self.early_y = self._outgoing(early=True)

    def _outgoing(self, early):
        if self._fit is None or self._cut is None:
            return None
        rows = [p for p in self._side.points if p[0] >= self._cut]
        if early:
            rows = rows[:2]
        if len(rows) < (2 if early else 3):
            return None
        t, u, v = np.asarray(rows).T
        if np.max(np.diff(t)) > .085:
            return None
        t = t-t.mean()
        corrected = u-self._fit[1]*v
        return float((t@(corrected-corrected.mean()))/(t@t)*.020/median(self._side.held))

    def read(self, trace_entry):
        if self._finished:
            return
        effect = trace_entry['effect']
        label, cue = effect['label'], effect['cue']
        if effect['n'] == 1:
            if label:
                # Refit the image-height coefficient on the full first
                # confirmed prefix. Do not rewrite an earlier motor input.
                self._confirmed = True
                self._fit = self._side.incoming(self._start)
            if cue and self._cut is None:
                # Request is in the actor's clock, which starts 0.5 s before
                # the camera time origin. Allow one nominal frame of delay.
                self._cut = effect['request']['time']-.5+1/30
                self.early_y = self._outgoing(early=True)
        elif effect['n'] >= 2:
            self._finished = True
            if effect['n'] == 2 and label:
                self.out_y = self._outgoing(early=False)
                jump = label['outgoing']-label['incoming']
                if self.out_y is not None and jump > .25:
                    self.tilt = (self.out_y-self._fit[0])/jump
